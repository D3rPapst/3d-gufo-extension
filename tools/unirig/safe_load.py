# Weights-only torch.load for the UniRig checkpoints: the skin checkpoint pickles its hyperparameters
# as box.box.Box; a harmless local dict subclass stands in for it (no foreign code is imported).
import collections
import torch
class _Box(dict):
    pass
def load_ckpt(path):
    with torch.serialization.safe_globals([(collections.OrderedDict, "box.box.Box")]):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
