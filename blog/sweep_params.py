#!/usr/bin/env python3
import argparse
import csv
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List

import torch

from .nsa_v0_loader import nsa_v0_forward


DTYPE_MAP = {
    'fp16': torch.float16,
    'bf16': torch.bfloat16,
    'fp32': torch.float32,
}


@torch.no_grad()
def time_cuda(fn, warmup=5, iters=30):
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


@torch.no_grad()
def _mean_pool_blocks(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Reference mean pooling over block_size positions for baseline inputs."""
    B, G, N, D = x.shape
    num_blocks = (N + block_size - 1) // block_size
    out = torch.zeros(B, G, num_blocks, D, device=x.device, dtype=x.dtype)
    for blk in range(num_blocks):
        start = blk * block_size
        end = min(start + block_size, N)
        segment = x[:, :, start:end, :]
        out[:, :, blk, :] = segment.mean(dim=2)
    return out.contiguous()


@torch.no_grad()
def _prepare_inputs(B: int, H: int, G: int, T: int, N: int, D: int, Dv: int,
                    block_size: int, dtype: torch.dtype) -> dict:
    device = 'cuda'
    q = torch.randn(B, H, T, D, device=device, dtype=dtype)
    k = torch.randn(B, G, N, D, device=device, dtype=dtype)
    v = torch.randn(B, G, N, Dv, device=device, dtype=dtype)
    k_cmp = _mean_pool_blocks(k, block_size)
    v_cmp = _mean_pool_blocks(v, block_size)
    gates_shape = (B, T, H)
    g_cmp = torch.ones(gates_shape, device=device, dtype=dtype)
    g_slc = torch.ones(gates_shape, device=device, dtype=dtype)
    g_swa = torch.ones(gates_shape, device=device, dtype=dtype)
    scale = 1.0 / math.sqrt(D)
    return {
        'q': q,
        'k': k,
        'v': v,
        'k_cmp': k_cmp,
        'v_cmp': v_cmp,
        'g_cmp': g_cmp,
        'g_slc': g_slc,
        'g_swa': g_swa,
        'block_size': block_size,
        'scale': scale,
    }


def _time_forward(data: dict, ksel: int, window: int, warmup: int, iters: int) -> float:
    def _call():
        nsa_v0_forward(
            data['q'], data['k'], data['v'],
            data['k_cmp'], data['v_cmp'],
            data['g_cmp'], data['g_slc'], data['g_swa'],
            data['block_size'], window,
            data['scale'], True,
            ksel, None,
        )

    return time_cuda(_call, warmup=warmup, iters=iters)


@torch.no_grad()
def run_case(B: int, H: int, G: int, T: int, N: int, D: int, Dv: int,
             block_size: int, Ksel: int, window: int, dtype: torch.dtype,
             iters: int = 30, warmup: int = 5) -> dict:
    torch.manual_seed(0)
    data = _prepare_inputs(B, H, G, T, N, D, Dv, block_size, dtype)

    base_ms = _time_forward(data, ksel=0, window=0, warmup=warmup, iters=iters)

    selection_total_ms = base_ms
    if Ksel > 0:
        selection_total_ms = _time_forward(data, ksel=Ksel, window=0, warmup=warmup, iters=iters)
        selection_ms = max(selection_total_ms - base_ms, 0.0)
    else:
        selection_ms = float('nan')

    sliding_total_ms = base_ms
    if window > 0:
        sliding_total_ms = _time_forward(data, ksel=0, window=window, warmup=warmup, iters=iters)
        sliding_ms = max(sliding_total_ms - base_ms, 0.0)
    else:
        sliding_ms = float('nan')

    if Ksel > 0 or window > 0:
        full_ms = _time_forward(data, ksel=Ksel, window=window, warmup=warmup, iters=iters)
    else:
        full_ms = base_ms

    return {
        't_base_ms': base_ms,
        't_selection_total_ms': selection_total_ms,
        't_sliding_total_ms': sliding_total_ms,
        't_selection_ms': selection_ms,
        't_sliding_ms': sliding_ms,
        't_full_ms': full_ms,
    }


def _fmt_float(val: float, precision: int = 2) -> str:
    if val is None or math.isnan(val):
        return 'nan'
    return f"{val:.{precision}f}"


def run_ncu(case_args: dict, branch: str, out_dir: Path, ncu_args: List[str]):
    if shutil.which('ncu') is None:
        return None
    if branch == 'selection' and case_args['ksel'] <= 0:
        return None
    if branch == 'sliding' and case_args['window'] <= 0:
        return None

    kernel_regex = {
        'compression': 'blog_baseline::compression_kernel',
        'selection': 'blog_baseline::selection_kernel',
        'sliding': 'blog_baseline::sliding_kernel',
        'full': 'blog_baseline::',
    }[branch]

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        'ncu', '--csv', '--target-processes', 'all',
        '--kernel-name-base', 'demangled',
        '--kernel-name', f'regex:{kernel_regex}',
        '--replay-mode', 'kernel',
        '--launch-skip', '5', '--launch-count', '10',
    ] + ncu_args + [
        sys.executable, __file__, '--single', '--op', branch,
        '--iters', '20', '--warmup', '10',
        '--B', str(case_args['B']), '--H', str(case_args['H']), '--G', str(case_args['G']),
        '--T', str(case_args['T']), '--N', str(case_args['N']), '--D', str(case_args['D']), '--Dv', str(case_args['Dv']),
        '--block_size', str(case_args['block_size']), '--ksel', str(case_args['ksel']), '--window', str(case_args['window']),
        '--dtype', case_args['dtype'],
    ]

    env = os.environ.copy()
    out = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    raw_path = out_dir / f"ncu_{branch}_{int(time.time()*1000)}.csv"
    raw_path.write_text(out.stdout)
    return str(raw_path)


def run_nsys(case_args: dict, branch: str, out_dir: Path):
    if shutil.which('nsys') is None:
        return None
    if branch == 'selection' and case_args['ksel'] <= 0:
        return None
    if branch == 'sliding' and case_args['window'] <= 0:
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"nsys_{branch}_{int(time.time()*1000)}"
    cmd = [
        'nsys', 'profile', '--trace=cuda,nvtx,osrt', '-o', str(base),
        sys.executable, __file__, '--single', '--op', branch,
        '--iters', '200', '--warmup', '50',
        '--B', str(case_args['B']), '--H', str(case_args['H']), '--G', str(case_args['G']),
        '--T', str(case_args['T']), '--N', str(case_args['N']), '--D', str(case_args['D']), '--Dv', str(case_args['Dv']),
        '--block_size', str(case_args['block_size']), '--ksel', str(case_args['ksel']), '--window', str(case_args['window']),
        '--dtype', case_args['dtype'],
    ]
    env = os.environ.copy()
    subprocess.run(cmd, env=env)
    return str(base)


def _parse_list(s: str):
    return None if not s else [int(x) for x in s.split(',') if x]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', type=str, default='small', choices=['small', 'medium', 'large', 'grid', 'tune5090'])
    ap.add_argument('--dtype', type=str, default='fp16', choices=list(DTYPE_MAP.keys()))
    ap.add_argument('--window', type=int, default=128)
    ap.add_argument('--block_size', type=int, default=64)
    ap.add_argument('--ksel', type=int, default=4)
    ap.add_argument('--iters', type=int, default=30)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--out_csv', type=str, default='scripts/results/sweep_results.csv')
    ap.add_argument('--profile', type=str, default='none', choices=['none', 'ncu', 'nsys', 'both'])
    ap.add_argument('--op', type=str, default='full', choices=['full', 'compression', 'selection', 'sliding'])
    ap.add_argument('--ncu-args', type=str, default='', help='extra args for ncu, space-separated')
    ap.add_argument('--B', type=str, default='')
    ap.add_argument('--H', type=str, default='')
    ap.add_argument('--G', type=str, default='')
    ap.add_argument('--T', type=str, default='')
    ap.add_argument('--N', type=str, default='')
    ap.add_argument('--D', type=str, default='')
    ap.add_argument('--Dv', type=str, default='')
    ap.add_argument('--single', action='store_true')
    args = ap.parse_args()

    if args.single:
        assert torch.cuda.is_available(), 'CUDA device required'
        dtype = DTYPE_MAP[args.dtype]
        B = int(args.B or 2)
        H = int(args.H or 8)
        G = int(args.G or 2)
        T = int(args.T or 1024)
        N = int(args.N or 1024)
        D = int(args.D or 64)
        Dv = int(args.Dv or 64)
        torch.manual_seed(0)
        data = _prepare_inputs(B, H, G, T, N, D, Dv, args.block_size, dtype)

        branch = args.op
        if branch == 'compression':
            ksel = 0
            window = 0
        elif branch == 'selection':
            if args.ksel <= 0:
                raise ValueError('selection branch requested but Ksel <= 0')
            ksel = args.ksel
            window = 0
        elif branch == 'sliding':
            if args.window <= 0:
                raise ValueError('sliding branch requested but window <= 0')
            ksel = 0
            window = args.window
        else:
            ksel = args.ksel
            window = args.window

        time_cuda(lambda: nsa_v0_forward(
            data['q'], data['k'], data['v'],
            data['k_cmp'], data['v_cmp'],
            data['g_cmp'], data['g_slc'], data['g_swa'],
            data['block_size'], window,
            data['scale'], True,
            ksel, None,
        ), warmup=args.warmup, iters=args.iters)
        print(json.dumps({'status': 'ok'}))
        return

    assert torch.cuda.is_available(), 'CUDA device required'
    dtype = DTYPE_MAP[args.dtype]

    grids = {
        'small': [(2, 8, 2, 1024, 1024, 64, 64)],
        'medium': [(2, 16, 4, 2048, 2048, 128, 128)],
        'large': [(4, 32, 4, 4096, 4096, 128, 128)],
        'grid': list(itertools.product([1, 2, 4], [8, 16], [2, 4], [1024, 2048], [1024, 2048], [64, 128], [64, 128])),
        'tune5090': list(itertools.product([2, 4], [16, 32], [4], [2048, 4096], [2048, 4096], [128], [128])),
    }

    custom = {k: _parse_list(getattr(args, k)) for k in ['B', 'H', 'G', 'T', 'N', 'D', 'Dv']}
    if any(v for v in custom.values()):
        defaults = [2, 16, 4, 2048, 2048, 128, 128]
        keys = ['B', 'H', 'G', 'T', 'N', 'D', 'Dv']
        lists = [custom[k] if custom[k] is not None else [defaults[idx]] for idx, k in enumerate(keys)]
        cases = list(itertools.product(*lists))
    else:
        cases = grids[args.cases]

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        'device', 'cc', 'dtype', 'B', 'H', 'G', 'T', 'N', 'D', 'Dv',
        'block_size', 'ksel', 'window',
        't_base_ms', 't_selection_total_ms', 't_sliding_total_ms', 't_full_ms',
        't_selection_ms', 't_sliding_ms',
        'ncu_csv', 'nsys_rep',
    ]
    if not out_path.exists():
        out_path.write_text(','.join(header) + '\n')

    dev = torch.cuda.get_device_properties(0)
    device_name = dev.name.replace(',', ' ')
    cc = f"{dev.major}{dev.minor}"
    ncu_extra = args.ncu_args.split() if args.ncu_args else []

    with out_path.open('a', newline='') as f:
        writer = csv.writer(f)
        for (B, H, G, T, N, D, Dv) in cases:
            res = run_case(B, H, G, T, N, D, Dv, args.block_size, args.ksel, args.window,
                           dtype=dtype, iters=args.iters, warmup=args.warmup)
            fmt2 = lambda x: _fmt_float(x, precision=2)
            print(
                f"B{B} H{H} G{G} T{T} N{N} D{D} Dv{Dv} | base {fmt2(res['t_base_ms'])} ms | "
                f"selΔ {fmt2(res['t_selection_ms'])} ms | sldΔ {fmt2(res['t_sliding_ms'])} ms | "
                f"full {fmt2(res['t_full_ms'])} ms"
            )

            case_args = {
                'B': B, 'H': H, 'G': G, 'T': T, 'N': N, 'D': D, 'Dv': Dv,
                'block_size': args.block_size, 'ksel': args.ksel, 'window': args.window,
                'dtype': args.dtype,
            }
            out_dir = Path('scripts/results')
            ncu_csv = None
            nsys_rep = None
            if args.profile in ('ncu', 'both'):
                ncu_csv = run_ncu(case_args, args.op, out_dir, ncu_extra)
            if args.profile in ('nsys', 'both'):
                nsys_rep = run_nsys(case_args, args.op, out_dir)

            writer.writerow([
                device_name, cc, args.dtype,
                B, H, G, T, N, D, Dv,
                args.block_size, args.ksel, args.window,
                _fmt_float(res['t_base_ms'], precision=4),
                _fmt_float(res['t_selection_total_ms'], precision=4),
                _fmt_float(res['t_sliding_total_ms'], precision=4),
                _fmt_float(res['t_full_ms'], precision=4),
                _fmt_float(res['t_selection_ms'], precision=4),
                _fmt_float(res['t_sliding_ms'], precision=4),
                ncu_csv or '',
                nsys_rep or '',
            ])


if __name__ == '__main__':
    main()
