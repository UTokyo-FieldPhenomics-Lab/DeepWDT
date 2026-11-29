import warnings

import torch


def load_checkpoint(path, map_location='cpu'):
    """Load a DeepWDT checkpoint on any PyTorch version.

    Released checkpoints contain only tensors and plain Python types, so they load with
    ``weights_only=True`` (the default since PyTorch 2.6). Checkpoints written by older
    versions of ``train.py`` also store the run configuration as an object, which
    ``weights_only=True`` rejects; for those we fall back to a full load. Only use this
    fallback with checkpoints you trust (e.g. ones you trained yourself).
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        warnings.warn(f'{path} contains non-tensor objects; loading it with weights_only=False. '
                      'Only do this for checkpoints from a trusted source.')
        return torch.load(path, map_location=map_location, weights_only=False)
