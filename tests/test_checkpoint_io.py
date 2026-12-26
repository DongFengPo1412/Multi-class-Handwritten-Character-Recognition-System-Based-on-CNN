"""Checkpoint failure paths, isolated from the user's model files."""
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import revert_model
from src.checkpoint_io import copy_weights, save_weights
from src.model import HandwrittenCNN
from src.local_ocr import LocalOCRRecognizer, predict_with_tta
import train


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        self.main = Path("checkpoints/emnist_model.pth")
        self.main.parent.mkdir()
        self.backup = self.main.with_name("emnist_model_backup.pth")
        self.state = HandwrittenCNN().state_dict()
        torch.save(self.state, self.main)
        self.original = self.main.read_bytes()

    def test_partial_save_keeps_model_for_next_backup(self):
        def interrupt(state, path):
            Path(path).write_bytes(b"partial")
            raise OSError("interrupted")

        with patch.object(torch, "save", side_effect=interrupt), self.assertRaises(OSError):
            save_weights(self.state, self.main)
        self.assertEqual(self.main.read_bytes(), self.original)
        self.assertEqual(list(self.main.parent.iterdir()), [self.main])
        copy_weights(self.main, self.backup)
        self.assertEqual(self.backup.read_bytes(), self.original)

    def test_bad_primary_stops_training_before_replacing_backup(self):
        self.backup.write_bytes(self.original)
        self.main.write_bytes(b"partial")
        with patch.object(train, "get_dataloaders") as loaders, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "备份"):
                train.train()
            loaders.assert_not_called()
        self.assertEqual(self.backup.read_bytes(), self.original)

    def test_bad_structure_or_nonfinite_values_cannot_replace_model(self):
        for bad in ({}, {**self.state, "fc2.bias": torch.zeros(10)},
                    {**self.state, "fc2.bias": torch.zeros(62, dtype=torch.int32)},
                    {**self.state, "fc2.bias": torch.full((62,), float("nan"))}):
            with self.assertRaises(ValueError):
                save_weights(bad, self.main)
            self.assertEqual(self.main.read_bytes(), self.original)

    def test_invalid_numbers_are_rejected_on_save_and_desktop_load(self):
        for key, value in (("fc2.bias", float("nan")), ("bn1.running_var", -1.0)):
            with self.subTest(key=key):
                bad = {**self.state, key: self.state[key].clone()}
                bad[key][0] = value
                with self.assertRaises(ValueError):
                    save_weights(bad, self.main)
                self.assertEqual(self.original, self.main.read_bytes())
                torch.save(bad, self.backup)
                with self.assertRaises(RuntimeError):
                    LocalOCRRecognizer(self.backup, device="cpu", warmup=False)

    def test_invalid_output_stops_warmup_and_prediction(self):
        def overflow(batch):
            return torch.full((len(batch), 62), float("inf"))

        with patch.object(HandwrittenCNN, "forward", side_effect=overflow):
            with self.assertRaisesRegex(RuntimeError, "warmup"):
                LocalOCRRecognizer(self.main, device="cpu")
        with self.assertRaises(FloatingPointError):
            predict_with_tta(overflow, torch.zeros(1, 1, 28, 28), torch.device("cpu"))

    def test_replace_failure_preserves_destination_and_cleans_up(self):
        self.backup.write_bytes(b"previous")
        with patch("os.replace", side_effect=PermissionError), self.assertRaises(PermissionError):
            copy_weights(self.main, self.backup)
        self.assertEqual(self.backup.read_bytes(), b"previous")
        self.assertEqual(set(self.main.parent.iterdir()), {self.main, self.backup})

    def test_missing_and_corrupt_backup_are_errors(self):
        with redirect_stderr(io.StringIO()):
            self.assertNotEqual(revert_model.revert(), 0)
            self.backup.write_bytes(b"partial")
            self.assertNotEqual(revert_model.revert(), 0)
        self.assertEqual(self.main.read_bytes(), self.original)

    def test_backup_and_restore_preserve_bytes_and_rng(self):
        rng = torch.get_rng_state()
        copy_weights(self.main, self.backup)
        self.main.write_bytes(b"damaged")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(revert_model.revert(), 0)
        self.assertEqual(self.main.read_bytes(), self.original)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
