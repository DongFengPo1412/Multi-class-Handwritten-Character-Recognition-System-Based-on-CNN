"""Publish only complete, loadable 62-class CNN checkpoints."""
import os
from pathlib import Path
import shutil
import tempfile

import torch

from src.model import HandwrittenCNN


def checked_output(values):
    """Reject invalid scores before classification, including inference overflow."""
    if not torch.isfinite(values).all():
        raise FloatingPointError("Non-finite CNN output")
    return values


def load_weights(model, path):
    """Validate the same CPU tensors that will be copied to the target device."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = model.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Unexpected checkpoint keys")
    for name, tensor in state.items():
        reference = expected[name]
        if (not isinstance(tensor, torch.Tensor) or tensor.shape != reference.shape
                or tensor.dtype != reference.dtype):
            raise ValueError(f"Invalid checkpoint tensor: {name}")
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite checkpoint tensor: {name}")
        if name.endswith(".running_var") and (tensor < 0).any():
            raise ValueError(f"Negative running variance: {name}")
    model.load_state_dict(state, strict=True)


def _validate(path):
    # Initializing the reference network must not change the training sequence.
    with torch.random.fork_rng(devices=[]):
        model = HandwrittenCNN(num_classes=62)
    load_weights(model, path)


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
