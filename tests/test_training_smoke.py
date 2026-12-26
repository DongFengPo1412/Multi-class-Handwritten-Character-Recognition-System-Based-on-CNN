"""Exercise the real CNN on one synthetic batch, with no downloads or saved inputs."""
import io
import random
import os
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

import train


class TrainingSmokeTest(unittest.TestCase):
    @patch.object(train, "MAX_EPOCHS", 1)
    @patch.object(torch.cuda, "is_available", return_value=False)
    @patch.object(train, "get_dataloaders")
    def test_train_validate_save_and_reload(self, loaders, _cuda):
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            self.addCleanup(random.setstate, random.getstate())
            self.addCleanup(train.np.random.set_state, train.np.random.get_state())
            torch.manual_seed(42)
            previous = Path.cwd()
            model = train.HandwrittenCNN()
            before = model.conv1.weight.detach().clone()
            batch = DataLoader(TensorDataset(torch.randn(2, 1, 28, 28), torch.tensor([0, 1])),
                               batch_size=2)
            loaders.return_value = (batch, batch, batch)
            try:
                os.chdir(tmp)
                with patch.object(train, "HandwrittenCNN", return_value=model), \
                     patch.object(model, "load_state_dict", wraps=model.load_state_dict) as reload, \
                     redirect_stdout(io.StringIO()):
                    train.train()
                loaders.assert_called_once_with(batch_size=128, seed=42)
                reload.assert_called_once()
                self.assertFalse(model.training)
                self.assertFalse(torch.equal(before, model.conv1.weight))
                for name in ("data_augmentation_samples.png", "training_curves.png",
                             "confusion_matrix.png", "emnist_model.pth"):
                    self.assertGreater((Path("checkpoints") / name).stat().st_size, 0)
            finally:
                os.chdir(previous)

    @patch.object(train, "MAX_EPOCHS", 1)
    @patch.object(torch.cuda, "is_available", return_value=False)
    @patch.object(train, "get_dataloaders")
    def test_loss_overflow_preserves_checkpoint(self, loaders, _cuda):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(train.np.random.set_state, train.np.random.get_state())
        batch = DataLoader(TensorDataset(torch.ones(2, 1, 28, 28), torch.tensor([0, 1])),
                           batch_size=2)
        loaders.return_value = (batch, batch, batch)
        for phase in ("training", "validation"):
            with self.subTest(phase=phase), TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
                model = train.HandwrittenCNN()
                initial = model.conv1.weight.detach().clone()
                path = Path(tmp) / "checkpoints" / "emnist_model.pth"
                path.parent.mkdir()
                torch.save(model.state_dict(), path)
                original = path.read_bytes()

                def overflow(module, inputs, output):
                    if module.training == (phase == "training"):
                        # The logits are finite but their difference overflows float32.
                        scores = output.clone()
                        scores[:, 0], scores[:, 1] = 3e38, -3e38
                        self.assertTrue(torch.isfinite(scores).all())
                        return scores

                previous = Path.cwd()
                hook = model.register_forward_hook(overflow)
                try:
                    os.chdir(tmp)
                    with patch.object(train, "HandwrittenCNN", return_value=model), \
                         patch.object(torch.optim.lr_scheduler.ReduceLROnPlateau, "step") as step, \
                         patch("matplotlib.pyplot.savefig"), redirect_stdout(io.StringIO()):
                        with self.assertRaisesRegex(FloatingPointError, "Non-finite " + phase + " loss"):
                            train.train()
                    step.assert_not_called()
                    if phase == "training":
                        self.assertTrue(torch.equal(initial, model.conv1.weight))
                    self.assertEqual(path.read_bytes(), original)
                    self.assertEqual(path.with_name("emnist_model_backup.pth").read_bytes(), original)
                finally:
                    hook.remove()
                    os.chdir(previous)
