"""Small offline checks before using real RAID scores; never fits a model or rule."""
import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('raid_preparation',ROOT/'prepare_raid.py')
preparation=importlib.util.module_from_spec(spec)
spec.loader.exec_module(preparation)
from src.contracts import Record, ScoredRecord, ThresholdArtifact
from src.evaluate import evaluate_scores


class EvaluationChecks(unittest.TestCase):
    def test_balanced_allocator_caps_and_determinism(self):
        self.assertEqual(preparation.allocate(8,{'c':10,'b':1,'a':10}),{'a':4,'b':1,'c':3})
        self.assertEqual(preparation.allocate(8000,{d:2000 for d in preparation.DOMAINS}),dict.fromkeys(preparation.DOMAINS,1000))
        with self.assertRaises(ValueError):
            preparation.allocate(8,{'a':3})

    def test_overlap_normalization_is_not_a_preprocessor(self):
        original='  Original\nEnglish TEXT.  '
        self.assertEqual(preparation.fingerprint(original),preparation.fingerprint('original english text.'))
        self.assertEqual(original,'  Original\nEnglish TEXT.  ')
        self.assertEqual(preparation.priority('id'),preparation.priority('id'))
        self.assertNotEqual(preparation.priority('id'),preparation.priority('other'))

    def test_frozen_threshold_metric_orientation(self):
        cutoff=.969521701335907
        rule=ThresholdArtifact('threshold',cutoff,.05,'cal','model',{},1)
        rows=tuple(Record(str(i),'text',label,f'group-{i}','domain','human' if not label else 'generator') for i,label in enumerate((0,0,1,1)))
        scores=tuple(ScoredRecord(str(i),score) for i,score in enumerate((.1,.99,cutoff,.8)))
        report=evaluate_scores(scores,rows,rule,groups_trustworthy=True)
        self.assertEqual(report.metrics['confusion_matrix'],[[1,1],[1,1]])
        self.assertEqual(report.metrics['fpr'],.5)
        self.assertEqual(report.metrics['tpr'],.5)
        self.assertEqual(report.metrics['precision'],.5)
        self.assertEqual(rule.value,cutoff)


if __name__=='__main__':
    unittest.main(verbosity=2)
