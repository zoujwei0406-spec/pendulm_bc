"""Device selection for BLIP. Pure asset verification does not import PyTorch."""

DEVICES = ("cuda", "mps", "cpu")


def resolve_device(requested=None):
    if requested == "cpu":
        return "cpu"
    if requested is not None and requested not in DEVICES:
        raise ValueError(f"Unknown device {requested!r}; choose cuda, mps or cpu")

    import torch

    if requested in (None, "cuda") and torch.cuda.is_available():
        return "cuda"
    if requested == "cuda":
        raise ValueError("CUDA is unavailable. Check your NVIDIA driver and CUDA-enabled PyTorch, or use --device cpu.")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    if requested == "mps":
        raise ValueError("MPS is unavailable. Use a compatible Mac and MPS-enabled PyTorch, or use --device cpu.")
    return "cpu"


def cli_device(parser, requested):
    try:
        return resolve_device(requested)
    except ValueError as error:
        parser.error(str(error))
