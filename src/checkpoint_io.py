"""Publish only complete, loadable 62-class CNN checkpoints."""
import os
from pathlib import Path
import shutil
import tempfile

import torch

from src.model import HandwrittenCNN


def _validate(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    # Initializing the reference network must not change the training sequence.
    with torch.random.fork_rng(devices=[]):
        model = HandwrittenCNN(num_classes=62)
    expected = model.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Unexpected checkpoint keys")
    for name, tensor in state.items():
        reference = expected[name]
        if (not isinstance(tensor, torch.Tensor) or tensor.shape != reference.shape
                or tensor.dtype != reference.dtype):
            raise ValueError(f"Invalid checkpoint tensor: {name}")
    model.load_state_dict(state, strict=True)
    for name, tensor in model.state_dict().items():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite checkpoint tensor: {name}")


def _publish(destination, write):
    destination = Path(destination)
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=destination.stem + "-",
                                     suffix=".tmp", delete=False) as temp:
        staged = Path(temp.name)
    try:
        write(staged)
        _validate(staged)
        os.replace(staged, destination)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def save_weights(state, destination):
    _publish(destination, lambda staged: torch.save(state, staged))


def copy_weights(source, destination):
    _publish(destination, lambda staged: shutil.copyfile(source, staged))
