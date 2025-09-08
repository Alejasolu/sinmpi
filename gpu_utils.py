import torch
from contextlib import contextmanager

def get_free_total_gb(device_idx: int = 0) -> tuple[float, float]:
    free, total = torch.cuda.mem_get_info(device_idx)
    return free / 1e9, total / 1e9

def pick_best_device(min_free_gb: float = 3.0) -> torch.device:
    if torch.cuda.is_available():
        best_idx = None
        max_free = 0.0
        for i in range(torch.cuda.device_count()):
            free, _ = get_free_total_gb(i)
            if free >= min_free_gb and free > max_free:
                best_idx = i
                max_free = free
        if best_idx is not None:
            return torch.device(f"cuda:{best_idx}")
    return torch.device("cpu")

@contextmanager
def autocast_if_cuda(device: torch.device):
    """
    Context manager that enables torch.cuda.amp.autocast only if device.type == 'cuda'.
    """
    if device.type == "cuda":
        with torch.cuda.amp.autocast():
            yield
    else:
        yield