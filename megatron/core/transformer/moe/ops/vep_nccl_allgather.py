# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Compile against actual container NCCL/CUDA headers, with no numerical fallback."""

import functools
import glob
import hashlib
import sysconfig
from pathlib import Path


@functools.lru_cache(maxsize=1)
def initialize():
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, load

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Initialize the VEP NCCL backend before CUDA capture.")
    source = Path(__file__).with_name("csrc") / "vep_nccl_allgather.cpp"
    headers = [Path('/usr/include/nccl.h'), Path('/usr/local/include/nccl.h')]
    if CUDA_HOME:
        headers.append(Path(CUDA_HOME) / 'include/nccl.h')
    headers += [
        Path(p) for p in glob.glob(sysconfig.get_paths()['purelib'] + '/nvidia/nccl/include/nccl.h')
    ]
    headers += [
        Path(p)
        for p in glob.glob('/opt/nvidia/hpc_sdk/Linux_aarch64/*/comm_libs/nccl/include/nccl.h')
    ]
    candidates = [p for p in headers if p.is_file()]
    if not candidates:
        raise RuntimeError('Container is missing NCCL development headers for the VEP backend.')
    header = candidates[0]
    digest = hashlib.sha256(source.read_bytes() + header.read_bytes()).hexdigest()[:12]
    includes = [str(header.parent)]
    if CUDA_HOME:
        includes.append(str(Path(CUDA_HOME) / 'include'))
    return load(
        name='mcore_vep_nccl_' + digest,
        sources=[str(source)],
        extra_include_paths=includes,
        extra_cflags=['-O3', '-std=c++17'],
        extra_ldflags=['-ldl'],
        verbose=True,
    )
