"""Correctness of train-only domain-label objectives and their training plumbing."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import DEFAULT, patch

import torch
from configs.config import validate_config
from src import train
from src.artifacts import read_json, write_json_atomic
from src.contracts import PipelineConfig, Record
from src.dataset import TextDetectionDataset, make_loader
from src.model import build_detector
from src.pipeline import run_prepare, load_prepared, run_train, freeze_model_bundle, verify_training_completion, run_calibrate
from src.weighting import loss_weight_ledger
from tests.fixtures import offline_model, tiny_backbone_config
from tests.test_training import _data, _tokenizer, _last


def _cells():
    rows = []
    for domain, (human, machine) in enumerate(((2, 6), (3, 1), (4, 2), (2, 5), (3, 4))):
        for label, count in enumerate((human, machine)):
            rows.extend(Record(f'{domain}:{label}:{i}', f'text {domain} {label} {i}', label, f'g:{domain}:{label}:{i}', str(domain)) for i in range(count))
    return tuple(rows)


class WeightLedgerTests(unittest.TestCase):
    def test_marginals_and_explicit_formula(self):
        rows = _cells()
        self.assertEqual(len(rows), 32)
        for policy in ('natural', 'domain_label_independent', 'domain_label_balanced'):
            weights, ledger = loss_weight_ledger(rows, policy)
            again = loss_weight_ledger(rows, policy)
            self.assertEqual((weights, ledger), again)
            self.assertEqual([item['id'] for item in ledger['rows']], [row.id for row in rows])
            self.assertAlmostEqual(sum(weights), 32, places=5)
            by_domain = Counter()
            by_label = Counter()
            for row, weight in zip(rows, weights):
                by_domain[row.source] += weight
                by_label[row.label] += weight
            for domain, count in Counter(row.source for row in rows).items():
                self.assertAlmostEqual(by_domain[domain], count, places=5)
            if policy == 'domain_label_independent':
                self.assertAlmostEqual(weights[0], 1.75)
                self.assertAlmostEqual(weights[2], .75)
                self.assertAlmostEqual(by_label[0], 14, places=5)
                self.assertAlmostEqual(by_label[1], 18, places=5)
            elif policy == 'domain_label_balanced':
                self.assertAlmostEqual(weights[0], 2)
                self.assertAlmostEqual(weights[2], 2/3, places=6)
                self.assertAlmostEqual(by_label[0], 16, places=5)
                self.assertAlmostEqual(by_label[1], 16, places=5)
            else:
                self.assertEqual(weights, (1.,) * 32)

    def test_bad_rows_and_config_are_rejected(self):
        rows = _cells()
        bad = ((), rows + (rows[0],), (replace(rows[0], source=None), rows[2]),
               (replace(rows[0], label=None),), tuple(row for row in rows if row.source != '0' or row.label == 0))
        for records in bad:
            with self.subTest(records=len(records)), self.assertRaises(ValueError):
                loss_weight_ledger(records, 'domain_label_balanced')
        for cfg in (PipelineConfig(loss_weighting='typo'), PipelineConfig(grad_scaler_init_scale=0),
                    PipelineConfig(grad_scaler_init_scale=float('nan')),
                    PipelineConfig(baseline_kind='tfidf_word', loss_weighting='domain_label_balanced')):
            with self.assertRaises(ValueError):
                validate_config(cfg)


class WeightedTrainingTests(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        self.enterContext(offline_model())
        self.enterContext(patch('torch.cuda.is_available', return_value=False))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.tokenizer = _tokenizer()
        self.cfg = PipelineConfig(training_mode='frozen', batch_size=2, accum_steps=2,
            epochs=1, head_dropout=0, learning_rate=.016, max_grad_norm=5, max_len=16,
            loss_weighting='domain_label_independent')
        data = _data()
        self.data = replace(data, records=tuple(replace(row, source='a' if i<6 else 'b') if i<9 else replace(row, source='validation-only') for i,row in enumerate(data.records)))
        torch.manual_seed(101)

    def model(self, cfg=None):
        return build_detector(cfg or self.cfg, tiny_backbone_config().to_dict(), None)

    def test_collator_keeps_weights_and_ids_out_of_tokenizer(self):
        rows = self.data.records[:9]
        weights, _ = loss_weight_ledger(rows, self.cfg.loss_weighting)
        dataset = TextDetectionDataset(rows, self.tokenizer, 16, loss_weights=weights, include_record_ids=True)
        original = type(self.tokenizer).pad
        def strict(obj, features, **options):
            self.assertTrue(all(set(row) <= {'input_ids','attention_mask'} for row in features))
            return original(obj, features, **options)
        with patch.object(type(self.tokenizer), 'pad', strict):
            batch = next(iter(make_loader(dataset, self.tokenizer, batch_size=4)))
        self.assertEqual(batch['loss_weight'].dtype, torch.float32)
        self.assertEqual(batch['record_id'], [row.id for row in rows[:4]])
        self.assertEqual(batch['loss_weight'].tolist(), list(weights[:4]))
        for bad in ((1.,), (1.,)*8 + (float('nan'),), (1.,)*8 + (0.,)):
            with self.assertRaises(ValueError):
                TextDetectionDataset(rows, self.tokenizer, 16, loss_weights=bad)

    def test_ones_loss_and_gradients_match_original_and_validation_ignores_weights(self):
        batch = next(iter(make_loader(TextDetectionDataset(self.data.records[:4], self.tokenizer, 16, loss_weights=(1.,)*4), self.tokenizer, batch_size=4)))
        model = self.model().eval()
        reference = deepcopy(model)
        loss, _, _ = train._classification_batch(model, batch, torch.device('cpu'), weighted=True)
        old, _, _ = train._classification_batch(reference, batch, torch.device('cpu'))
        loss.backward(); old.backward()
        torch.testing.assert_close(loss, old)
        for a,b in zip(model.parameters(), reference.parameters()):
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad)
        changed = batch | {'loss_weight': torch.full((4,), 1000.)}
        measured = train._validation_epoch(model, [changed], torch.device('cpu'))
        self.assertEqual(measured, train._validation_epoch(model, [batch], torch.device('cpu')))

    def test_weighted_accumulation_and_remainder_match_direct_objective(self):
        model = self.model()
        reference = deepcopy(model)
        result = train.fit(model, self.data, self.cfg, self.root, tokenizer=self.tokenizer)
        saved = _last(result.last_checkpoint)
        rows = self.data.records[:9]
        weights, _ = loss_weight_ledger(rows, self.cfg.loss_weighting)
        loader = make_loader(TextDetectionDataset(rows, self.tokenizer, 16, loss_weights=weights), self.tokenizer,
                             batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(self.cfg.seed))
        params = [p for p in reference.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=self.cfg.learning_rate, weight_decay=self.cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step:(3-step)/3)
        total = 0.
        reference.train()
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            logits,_ = reference(batch['input_ids'], batch['attention_mask'])
            values = torch.nn.functional.cross_entropy(logits.float(), batch['labels_class'], reduction='none')
            summed = (values * batch['loss_weight']).sum()
            total += summed.item()
            (summed/len(values)).backward()
            torch.nn.utils.clip_grad_norm_(params, self.cfg.max_grad_norm)
            opt.step(); scheduler.step()
        torch.testing.assert_close(saved['model_state'], reference.state_dict(), atol=1e-6, rtol=1e-5)
        self.assertAlmostEqual(saved['metrics']['train_loss'], total/9, places=6)
        self.assertEqual(saved['training_traces'][0]['attempted_updates'], 3)
        self.assertEqual(saved['training_traces'][0]['samples'], 9)
        self.assertEqual(saved['training_traces'][0]['skipped_updates'], 0)
        ledger = read_json(self.root/'loss_weighting.json')
        self.assertNotIn('validation-only', {row['source'] for row in ledger['cells']})

    def test_same_batch_order_and_initialization_across_all_arms(self):
        prototype = self.model()
        saved = []
        for policy in ('natural','domain_label_independent','domain_label_balanced'):
            cfg = replace(self.cfg, loss_weighting=policy)
            out = train.fit(deepcopy(prototype), self.data, cfg, self.root/policy, tokenizer=self.tokenizer)
            saved.append(_last(out.last_checkpoint))
        self.assertEqual(len({state['initial_model_sha256'] for state in saved}), 1)
        self.assertEqual(len({state['training_traces'][0]['batch_sequence_sha256'] for state in saved}), 1)
        self.assertEqual(len({state['identity']['loss_weighting_sha256'] for state in saved}), 3)

    def test_weighted_training_rejects_unweighted_custom_loader(self):
        model = self.model()
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(parameters, lr=.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _:1.)
        loader = make_loader(TextDetectionDataset(self.data.records[:4],self.tokenizer,16),self.tokenizer,batch_size=2)
        with self.assertRaisesRegex(ValueError,'requires loss_weight'):
            train._train_epoch(model,loader,optimizer,scheduler,None,parameters,self.cfg,torch.device('cpu'),'fp32')

    def test_weighted_epoch_resume_and_policy_mismatch(self):
        cfg = replace(self.cfg, training_mode='lora', epochs=3, patience=3, head_dropout=.35)
        prototype = self.model(cfg)
        full = train.fit(deepcopy(prototype), self.data, cfg, self.root/'full', tokenizer=self.tokenizer)
        original = train._train_epoch
        with patch('src.train._train_epoch', side_effect=[DEFAULT, RuntimeError('interrupted')], wraps=original):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                train.fit(deepcopy(prototype), self.data, cfg, self.root/'partial', tokenizer=self.tokenizer)
        with self.assertRaisesRegex(ValueError, 'ledger mismatch'):
            train.fit(self.model(cfg), self.data, replace(cfg, loss_weighting='domain_label_balanced'), self.root/'partial', self.root/'partial/last.pt', tokenizer=self.tokenizer)
        resumed = train.fit(self.model(cfg), self.data, cfg, self.root/'partial', self.root/'partial/last.pt', tokenizer=self.tokenizer)
        a,b = _last(full.last_checkpoint),_last(resumed.last_checkpoint)
        torch.testing.assert_close(a['model_state'], b['model_state'], atol=1e-6, rtol=1e-5)
        self.assertEqual(a['training_traces'], b['training_traces'])
        self.assertEqual(a['initial_model_sha256'], b['initial_model_sha256'])

    def test_managed_weighted_export_and_ledger_tampering(self):
        paths, ids = {}, {}
        for role, rows in [('train',self.data.records[:9]),('validation',self.data.records[9:11]),('calibration',self.data.records[9:11])]:
            records = [replace(row, id=f'{role}-{i}', group_id=f'{role}-{i}', text=f'{role} {i} token {i+4}') for i,row in enumerate(rows)]
            path = self.root/f'{role}.jsonl'
            path.write_text(''.join(json.dumps({'id':r.id,'text':r.text,'label':r.label,'group_id':r.group_id,'source':r.source})+'\n' for r in records),encoding='utf-8')
            paths[role]=path; ids[role]=tuple(r.id for r in records)
        cfg = replace(self.cfg, paths=paths, split_ids=ids, calibration_fpr_budget=.25, output_root=self.root/'owned', run_id='weighted')
        prepared = run_prepare(cfg,self.root/'prepared')
        data = load_prepared(prepared,('train','validation'))
        result = run_train(cfg,data,None,tokenizer=self.tokenizer,backbone_config=tiny_backbone_config().to_dict(),allow_random_init=True)
        frozen = freeze_model_bundle(cfg,data,result,tokenizer=self.tokenizer)
        verify_training_completion(result.run_dir)
        with patch('src.train.fit',side_effect=AssertionError('calibration trained')):
            run_calibrate(frozen.root,prepared,self.root/'calibrated')
        ledger=read_json(result.run_dir/'loss_weighting.json')
        ledger['policy']='changed'
        write_json_atomic(result.run_dir/'loss_weighting.json',ledger)
        with self.assertRaisesRegex(ValueError,'ledger hash mismatch'):
            verify_training_completion(result.run_dir)
