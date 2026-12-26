"""Offline checks for the benchmark's sample scope and scoring conventions."""
import io
import json
import runpy
import shutil
from contextlib import redirect_stderr, redirect_stdout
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

    def test_unusable_checkpoint_fails_cli_and_preserves_latest(self):
        with TemporaryDirectory() as d:
            script = Path(d) / "ablation_benchmark.py"
            shutil.copyfile(benchmark.__file__, script)
            folder = Path(d) / "checkpoints"
            folder.mkdir()
            path = folder / "emnist_model.pth"
            latest = folder / "ablation_benchmark_latest.json"
            latest.write_bytes(b"previous")
            for failure in ("missing", "corrupt", "incompatible", "nan", "negative_variance"):
                with self.subTest(failure=failure):
                    if failure == "corrupt":
                        path.write_bytes(b"invalid")
                    elif failure == "incompatible":
                        torch.save({"wrong": torch.ones(1)}, path)
                    elif failure in ("nan", "negative_variance"):
                        state = benchmark.HandwrittenCNN().state_dict()
                        if failure == "nan":
                            state["fc2.bias"][0] = float("nan")
                        else:
                            state["bn1.running_var"][0] = -1
                        torch.save(state, path)
                    err = io.StringIO()
                    with patch("sys.argv", [str(script), "--device", "cpu"]), \
                            patch("src.utils.get_dataloaders") as data, \
                            redirect_stderr(err), redirect_stdout(io.StringIO()), \
                            self.assertRaises(SystemExit) as exit_status:
                        runpy.run_path(str(script), run_name="__main__")
                    self.assertEqual(exit_status.exception.code, 1)
                    self.assertTrue(err.getvalue())
                    data.assert_not_called()
                    self.assertEqual(latest.read_bytes(), b"previous")

    def test_invalid_scores_leave_previous_report_intact(self):
        model = benchmark.HandwrittenCNN()
        dataset = TensorDataset(torch.zeros(1, 1, 28, 28), torch.zeros(1, dtype=torch.long))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "checkpoints"
            folder.mkdir()
            torch.save(model.state_dict(), folder / "emnist_model.pth")
            latest = folder / "ablation_benchmark_latest.json"
            latest.write_bytes(b"original")
            with patch.object(benchmark, "__file__", str(Path(tmp) / "ablation_benchmark.py")), \
                    patch.object(benchmark, "get_dataloaders",
                                 return_value=(None, None, SimpleNamespace(dataset=dataset))), \
                    patch.object(benchmark.HandwrittenCNN, "forward",
                                 return_value=torch.full((1, 62), float("nan"))), \
                    self.assertRaises(FloatingPointError):
                benchmark.run_ablation(1, "cpu")
            self.assertEqual(latest.read_bytes(), b"original")

    def test_interrupted_or_incomplete_report_is_not_published(self):
        for error in (True, False):
            def partial(report, stream, **kwargs):
                stream.write('{"new":')
                if error:
                    raise OSError("interrupted")

            with self.subTest(error=error), TemporaryDirectory() as tmp:
                latest = Path(tmp) / "ablation_benchmark_latest.json"
                latest.write_bytes(b"previous")
                with patch.object(json, "dump", side_effect=partial), \
                        self.assertRaises(OSError if error else json.JSONDecodeError):
                    benchmark.save_results(Path(tmp) / "model.pth", {})
                self.assertEqual(latest.read_bytes(), b"previous")
                self.assertEqual(list(Path(tmp).iterdir()), [latest])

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
        model.state_dict.return_value = {}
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
