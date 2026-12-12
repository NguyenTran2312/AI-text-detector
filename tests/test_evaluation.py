from dataclasses import asdict, replace
import json
import unittest

from src.contracts import Record, ScoredRecord
from src.evaluate import apply_threshold, choose_threshold, compare_paired_scores, evaluate_scores


def scored(values):
    return tuple(ScoredRecord(str(index), score) for index, score in enumerate(values))


def labeled(labels, groups=None, *, source=None):
    if groups is None:
        groups = [f"doc-{index}" for index in range(len(labels))]
    return tuple(
        Record(str(index), "", label, group, source, "gen-x" if label == 1 else None)
        for index, (label, group) in enumerate(zip(labels, groups, strict=True))
    )


def calibrate(values, labels, budget=0):
    return choose_threshold(scored(values), {str(index): label for index, label in enumerate(labels)}, budget, "model", "cal")


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.artifact = calibrate([.9, .5, .4, .1], [1, 1, 0, 0])

    def test_threshold_ties_and_degenerate_inputs(self):
        artifact = calibrate([.9, .8, .7, .2], [1, 0, 1, 0])
        self.assertEqual(("threshold", .9, 0, "model", "cal"), (
            artifact.mode, artifact.value, artifact.budget, artifact.model_hash, artifact.calibration_hash,
        ))
        self.assertEqual(1, artifact.algorithm_version)
        self.assertEqual(.5, artifact.achieved_rates["tpr"])
        self.assertEqual(0, artifact.achieved_rates["fpr"])
        self.assertEqual({"tn": 2, "fp": 0, "fn": 1, "tp": 1}, artifact.achieved_rates["counts"])
        self.assertEqual({"0": 1, "1": 0, "2": 0, "3": 0}, apply_threshold(scored([.9, .8, .7, .2]), artifact))

        # Two tied positives must enter together. A lower cutoff with the same
        # recall and a higher FPR loses even when its FPR is within budget.
        artifact = calibrate([.8, .4, .8, .1], [1, 0, 1, 0], .5)
        self.assertEqual(.8, artifact.value)
        self.assertEqual({"0": 1, "1": 0, "2": 1, "3": 0}, apply_threshold(scored([.8, .4, .8, .1]), artifact))
        artifact = calibrate([.8, .8, .4, .1], [1, 0, 1, 0], .5)
        self.assertEqual((.4, .5, 1.0), (artifact.value, artifact.achieved_rates["fpr"], artifact.achieved_rates["tpr"]))

        for values, labels in (([.8, .8], [1, 0]), ([1, 0], [0, 1])):
            with self.subTest(values=values):
                artifact = calibrate(values, labels, .999)
                self.assertEqual(("reject_all", None), (artifact.mode, artifact.value))
                self.assertEqual("no_positive_recall_within_budget", artifact.achieved_rates["reason"])
                self.assertEqual({"0": 0, "1": 0}, apply_threshold(scored([1, 0]), artifact))
                self.assertIsNone(json.loads(json.dumps(asdict(artifact), allow_nan=False))["value"])

    def test_invalid_calibration_inputs(self):
        normal = scored([.9, .4])
        labels = {"0": 1, "1": 0}
        for scores, actual_labels, budget in [
            ((), {}, 0),
            (normal, {"0": 1}, 0),
            (normal, labels | {"extra": 1}, 0),
            (normal, {"0": 1, "1": 1}, 0),
            (normal, {"0": True, "1": 0}, 0),
            (normal, {"0": None, "1": 0}, 0),
            (normal, {"0": 2, "1": 0}, 0),
            ((normal[0], normal[0]), labels, 0),
            ((ScoredRecord("", .9), normal[1]), labels, 0),
            *((scored([value, .1]), labels, 0) for value in (float("nan"), float("inf"), -.01, 1.01, True, "0.4")),
            *((normal, labels, budget) for budget in (-.01, 1, float("nan"), float("inf"), False)),
        ]:
            with self.subTest(scores=scores, labels=actual_labels, budget=budget), self.assertRaises(ValueError):
                choose_threshold(scores, actual_labels, budget, "model", "cal")

    def test_evaluation_never_refits_threshold(self):
        scores = scored([.55, .1, .25, .6])
        records = labeled([0, 0, 1, 1], source="domain-x")
        report = evaluate_scores(scores[::-1], records, self.artifact)
        self.assertEqual(.5, self.artifact.value)
        metrics = report.metrics
        self.assertEqual([[1, 1], [1, 1]], metrics["confusion_matrix"])
        self.assertEqual({"0": .5, "1": .5}, metrics["per_class_f1"])
        self.assertEqual(.5, metrics["macro_f1"])
        self.assertEqual(.5, metrics["accuracy"])
        self.assertEqual(.5, metrics["fpr"])
        self.assertEqual(.5, metrics["tpr"])
        self.assertEqual(.5, metrics["precision"])
        self.assertEqual({"0": .5, "1": .5}, metrics["per_class_precision"])
        self.assertEqual({"0": .5, "1": .5}, metrics["per_class_recall"])
        self.assertEqual(.75, metrics["roc_auc"])
        self.assertAlmostEqual(5 / 6, metrics["average_precision"])
        self.assertEqual({"fpr": .5, "actual_tpr": 1.0}, metrics["fpr_at_95_tpr"])
        self.assertEqual(1, report.counts["fp"])
        self.assertEqual(2, report.counts["human_records"])
        self.assertEqual(4, report.counts["groups"])
        interval = metrics["intervals"]["fpr"]
        self.assertEqual("wilson", interval["method"])
        self.assertAlmostEqual(.0945312, interval["lower"], places=6)
        self.assertAlmostEqual(.9054688, interval["upper"], places=6)

        reject_all = calibrate([.5, .5], [0, 1])
        rejected = evaluate_scores(scores, records, reject_all)
        self.assertEqual([[2, 0], [2, 0]], rejected.metrics["confusion_matrix"])
        self.assertIsNone(rejected.metrics["precision"])
        self.assertIsNone(rejected.metrics["per_class_precision"]["1"])
        self.assertEqual("no_predicted_machine_records", rejected.undefined_reasons["precision"])
        self.assertEqual(metrics["roc_auc"], rejected.metrics["roc_auc"])
        self.assertEqual(metrics["average_precision"], rejected.metrics["average_precision"])

        restored = type(self.artifact)(**json.loads(json.dumps(asdict(self.artifact), allow_nan=False)))
        self.assertEqual(report, evaluate_scores(scores, records[::-1], restored))
        json.dumps(asdict(report), allow_nan=False, sort_keys=True)

    def test_evaluation_one_class_uses_null_for_rank_metrics_and_missing_rates(self):
        for label in (0, 1):
            with self.subTest(label=label):
                report = evaluate_scores(scored([.1, .7]), labeled([label, label]), self.artifact)
                absent_rate = "fpr" if label == 1 else "tpr"
                self.assertIsNone(report.metrics[absent_rate])
                self.assertIn(absent_rate, report.undefined_reasons)
                for metric in ("roc_auc", "average_precision", "fpr_at_95_tpr"):
                    self.assertIsNone(report.metrics[metric])
                    self.assertEqual("both_classes_required", report.undefined_reasons[metric])
                if label == 0:
                    self.assertEqual("wilson", report.metrics["intervals"]["fpr"]["method"])
                else:
                    self.assertIn("intervals.fpr", report.undefined_reasons)
                json.dumps(asdict(report), allow_nan=False)

    def test_descriptive_fpr_requires_observed_tpr_at_least_95_percent(self):
        scores = scored([.9] * 19 + [.7, .7, .8, .1])
        report = evaluate_scores(scores, labeled([1] * 21 + [0, 0]), self.artifact)
        self.assertEqual({"fpr": .5, "actual_tpr": 1.0}, report.metrics["fpr_at_95_tpr"])

    def test_group_bootstrap_subgroups_and_provenance_limitations(self):
        records = labeled([0, 0, 0, 1, 1], ["a", "a", "b", "c", "d"], source="domain")
        scores = scored([.1, .7, .1, .8, .8])
        report = evaluate_scores(scores, records, self.artifact)
        fpr_interval = report.metrics["intervals"]["fpr"]
        self.assertEqual(("group_bootstrap", .0, .5), (
            fpr_interval["method"], fpr_interval["lower"], fpr_interval["upper"],
        ))
        self.assertEqual(1000, fpr_interval["replicates"])
        self.assertEqual(0, fpr_interval["undefined_replicates"])
        self.assertEqual(2, report.counts["human_groups"])
        self.assertEqual(3, report.counts["human_records"])

        domain = report.subgroups["source"]["domain"]
        domain_fpr = domain["metrics"]["intervals"]["fpr"]
        self.assertEqual(1000, domain_fpr["replicates"])
        self.assertGreater(domain_fpr["undefined_replicates"], 0)
        self.assertLess(domain_fpr["undefined_replicates"], 1000)
        generator = report.subgroups["generator"]["gen-x"]
        self.assertEqual(2, generator["counts"]["machine_records"])
        self.assertEqual(0, generator["counts"]["human_records"])
        self.assertEqual(1000, generator["metrics"]["intervals"]["fpr"]["undefined_replicates"])
        self.assertIsNone(generator["metrics"]["intervals"]["fpr"]["lower"])
        self.assertIn("intervals.fpr", generator["undefined_reasons"])
        self.assertEqual(report, evaluate_scores(scores[::-1], records[::-1], self.artifact))

        derived = tuple(replace(record, group_id=f"derived:{record.group_id}") for record in records)
        unverified = evaluate_scores(scores, derived, self.artifact)
        self.assertEqual(report.metrics["fpr"], unverified.metrics["fpr"])
        self.assertIsNone(unverified.metrics["intervals"]["fpr"])
        self.assertEqual("group_provenance_unverified", unverified.undefined_reasons["intervals.fpr"])
        self.assertEqual(report, evaluate_scores(scores, derived, self.artifact, groups_trustworthy=True))

        missing = (replace(records[0], group_id=""), *records[1:])
        missing_report = evaluate_scores(scores, missing, self.artifact, groups_trustworthy=True)
        self.assertEqual(1, missing_report.counts["ungrouped_records"])
        self.assertEqual("missing_group_ids", missing_report.undefined_reasons["intervals.fpr"])

    def test_paired_comparison_resamples_shared_groups(self):
        records = labeled([0, 0, 1, 1], ["human-1", "human-2", "ai-1", "ai-2"])
        baseline = scored([.1, .9, .1, .9])
        candidate = scored([.9, .1, .9, .1])
        comparison = compare_paired_scores(baseline, candidate[::-1], records, self.artifact, self.artifact)
        self.assertEqual({"fpr": 0.0, "tpr": 0.0}, comparison["deltas"])
        for key in ("fpr", "tpr"):
            interval = comparison["intervals"][key]
            self.assertEqual("paired_group_bootstrap", interval["method"])
            self.assertEqual(1000, interval["replicates"])
            self.assertGreater(interval["undefined_replicates"], 0)
            self.assertEqual((-1.0, 1.0), (interval["lower"], interval["upper"]))
        identical = compare_paired_scores(baseline, baseline, records, self.artifact, self.artifact)
        for interval in identical["intervals"].values():
            self.assertEqual((0.0, 0.0), (interval["lower"], interval["upper"]))

        higher_threshold = replace(self.artifact, value=1)
        directional = compare_paired_scores(baseline, candidate, records, self.artifact, higher_threshold)
        self.assertEqual({"fpr": -.5, "tpr": -.5}, directional["deltas"])
        self.assertEqual(comparison, compare_paired_scores(
            baseline[::-1], candidate, records[::-1], self.artifact, self.artifact,
        ))
        json.dumps(comparison, allow_nan=False)

    def test_evaluation_and_application_reject_invalid_inputs(self):
        scores = scored([.1, .9])
        records = labeled([0, 1])
        for invalid in ((), records[:1], (records[0], records[0]), (replace(records[0], label=None), records[1])):
            with self.subTest(records=invalid), self.assertRaises(ValueError):
                evaluate_scores(scores, invalid, self.artifact)
        for invalid in (
            replace(self.artifact, value=None),
            replace(self.artifact, value=float("inf")),
            replace(self.artifact, mode="reject_all"),
            replace(self.artifact, mode="unknown"),
        ):
            with self.subTest(artifact=invalid), self.assertRaises(ValueError):
                apply_threshold(scores, invalid)
        for invalid in ((scores[0], scores[0]), scored([.1, float("nan")])):
            with self.subTest(scores=invalid), self.assertRaises(ValueError):
                apply_threshold(invalid, self.artifact)
        with self.assertRaises(ValueError):
            compare_paired_scores(scores, scores[:1], records, self.artifact, self.artifact)
        self.assertEqual({}, apply_threshold((), self.artifact))


if __name__ == "__main__":
    unittest.main()
