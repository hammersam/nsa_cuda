import os
from typing import Optional, Tuple

import torch
from torch.utils.cpp_extension import load

_loaded_mod = None


def _compute_arch_flag():
    if not torch.cuda.is_available():
        return []
    major, minor = torch.cuda.get_device_capability()
    sm = f"{major}{minor}"
    return [f"-gencode=arch=compute_{sm},code=sm_{sm}"]


def load_nsa_v0_cuda(verbose: bool = True):
    global _loaded_mod
    if _loaded_mod is not None:
        return _loaded_mod

    this_dir = os.path.dirname(__file__)
    srcs = [os.path.join(this_dir, "nsa_v0.cu")]
    extra_cuda_cflags = ["-O3", "-lineinfo"] + _compute_arch_flag()
    extra_cflags = ["-O3"]

    if verbose:
        print("[nsa_v0_cuda] src_dir:", os.path.abspath(this_dir))
        print("[nsa_v0_cuda] sources:", [os.path.abspath(s) for s in srcs])
        print("[nsa_v0_cuda] extra_cflags:", extra_cflags)
        print("[nsa_v0_cuda] extra_cuda_cflags:", extra_cuda_cflags)

    _loaded_mod = load(
        name="nsa_v0_cuda",
        sources=srcs,
        verbose=verbose,
        extra_cflags=extra_cflags,
        extra_cuda_cflags=extra_cuda_cflags,
    )
    return _loaded_mod


def nsa_v0_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   k_cmp: torch.Tensor, v_cmp: torch.Tensor,
                   g_cmp: torch.Tensor, g_slc: torch.Tensor, g_swa: torch.Tensor,
                   block_size: int, window_size: int, scale: float,
                   use_dynamic_indices: bool, Ksel: int,
                   block_indices: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mod = load_nsa_v0_cuda()
    return mod.nsa_baseline_forward(q, k, v, k_cmp, v_cmp, g_cmp, g_slc, g_swa,
                                    block_size, window_size, scale,
                                    use_dynamic_indices, Ksel, block_indices)