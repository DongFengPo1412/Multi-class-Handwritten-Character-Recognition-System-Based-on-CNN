"""Offline checks for the benchmark's sample scope and scoring conventions."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch.utils.data import TensorDataset

import ablation_benchmark as benchmark


class BenchmarkTests(unittest.TestCase):
    def test_nonpositive_sample_count_fails_before_model_or_data_loading(self):
        with patch.object(benchmark, "HandwrittenCNN") as cnn:
            for count in (0, -1):
                with self.assertRaisesRegex(ValueError, "--samples"):
                    benchmark.run_ablation(count, "cpu")
            cnn.assert_not_called()

    def test_exact_and_case_insensitive_scores_have_the_same_denominator(self):
        scores = benchmark.score_sequences([("aB", "AB"), ("000", "000")])
        self.assertEqual(scores["characters"], 5)
        self.assertEqual(scores["char_acc_exact"], 80)
        self.assertEqual(scores["seq_acc_exact"], 50)
        self.assertEqual(scores["seq_acc_ignore_case"], 100)

    def run_fixture(self, samples):
        # One glyph per class. The two subsets exercise both reporting paths.
        glyphs = TensorDataset(torch.zeros(62, 1, 28, 28), torch.arange(62))
        model = Mock(side_effect=lambda x: torch.zeros(len(x), 62))
        model.to.return_value = model
        loader = SimpleNamespace(dataset=glyphs)
        log = io.StringIO()
        with TemporaryDirectory() as d:
            folder = Path(d) / "checkpoints"
            folder.mkdir()
            torch.save({}, folder / "emnist_model.pth")
            archive = folder / "ablation_benchmark_results.json"
            archive.write_bytes(b"historical")
            with patch.object(benchmark, "__file__", str(Path(d) / "ablation_benchmark.py")), \
                    patch.object(benchmark, "HandwrittenCNN", return_value=model), \
                    patch.object(benchmark, "get_dataloaders", return_value=(None, None, loader)), \
                    patch.object(benchmark, "predict_tta_batch", side_effect=lambda net, x, _: net(x)), \
                    patch.object(benchmark, "HandwrittenCorrector") as corrector, redirect_stdout(log):
                corrector.return_value.apply_geometry_corrections.side_effect = lambda p, *_: p
                corrector.return_value.decode_sequence.side_effect = lambda p, *_: ("", "0" * len(p), "")
                benchmark.run_ablation(samples, "cpu")
            self.assertEqual(archive.read_bytes(), b"historical")
            result = json.loads((folder / "ablation_benchmark_latest.json").read_text("utf-8"))
        return result, log.getvalue()

    def test_missing_classes_report_only_the_completed_single_glyph_phase(self):
        report, log = self.run_fixture(10)
        self.assertEqual(report["single_glyphs"]["samples"], 10)
        self.assertIn("o", report["synthetic_sequences"]["missing_glyphs"])
        self.assertEqual(report["synthetic_sequences"]["sequences"], 0)
        self.assertNotIn("results", report["synthetic_sequences"])
        self.assertIn("Skipping synthetic sequences", log)

    def test_complete_fixture_keeps_glyph_and_sequence_scores_separate(self):
        report, log = self.run_fixture(62)
        self.assertNotIn("Centroid", log)
        self.assertNotIn("(+", log)
        self.assertEqual(set(report["single_glyphs"]["char_acc_exact"]), {"M1", "M2", "M3"})
        sequence = report["synthetic_sequences"]
        self.assertEqual(set(sequence["results"]), {"M1", "M2", "M3", "M4", "M5"})
        for stage in sequence["results"].values():
            self.assertEqual((stage["characters"], stage["sequences"]), (304, 50))
            self.assertEqual(stage["words"]["sequences"], 40)
            self.assertEqual(stage["digits"]["sequences"], 10)
            self.assertIn("seq_acc_exact", stage)
            self.assertIn("seq_acc_ignore_case", stage)
