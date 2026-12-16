# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Compile indexed native-MXFP8 kernels for SM100 without requiring a GPU."""

import argparse
import importlib.util
import json
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tma-gather', action='store_true')
    parser.add_argument('--fc1-block-n', type=int, choices=[64, 128], default=128)
    parser.add_argument('--carry', action='store_true')
    parser.add_argument('--aligned-weights', action='store_true')
    parser.add_argument(
        '--aligned-buffers',
        action='store_true',
        help='Model the 16-byte direct pointer specialization independently of indirect weights.',
    )
    parser.add_argument('--virtual-ep', type=int, choices=[4, 8, 16], default=8)
    parser.add_argument('--tuned-indexed', action='store_true')
    args = parser.parse_args()
    if args.tuned_indexed and (
        args.virtual_ep not in (4, 8)
        or not args.tma_gather
        or not args.aligned_weights
        or args.carry
        or args.fc1_block_n != 128
    ):
        parser.error('Tuned VEP4/8 requires aligned TMA gather and full FC1 tiles without carry.')
    root = Path(__file__).resolve().parents[2]
    path = root / 'megatron/core/transformer/moe/ops/virtual_ep_group_kernels.py'
    spec = importlib.util.spec_from_file_location('indexed_vep_kernels_compile', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tokens = args.virtual_ep * 4096
    local = 256 // args.virtual_ep
    capacity = ((tokens * 6 + local * 127 + 127) // 128) * 128
    cases = [
        (
            'push_group_headers',
            dict(Send='*i64', Peers='*i64', source='i32'),
            dict(
                C=4096, R=64, V=args.virtual_ep, K=6, FLAG_OFFSET=args.virtual_ep * 4096 * 6, B=512
            ),
        ),
        ('wait_group_headers', dict(Flags='*i64'), dict(R=64)),
        ('release_group_headers', dict(Flags='*i64'), dict(R=64)),
        ('delay_header_sender', {}, dict(Delay=500000)),
        (
            'pack_seed_bf16',
            dict(Source='*bf16', Destination='*bf16'),
            dict(T=4096, H=4096, R=64, V=args.virtual_ep, B=1024),
        ),
        (
            'unpack_seed_bf16',
            dict(Source='*bf16', Destination='*bf16'),
            dict(T=4096, H=4096, R=64, V=args.virtual_ep, B=1024),
        ),
        (
            'quantize_rows',
            dict(Source='*bf16', Destination='*u8'),
            dict(T=4096, H=4096, R=64, V=args.virtual_ep, PACK=True, BM=4, BN=128),
        ),
        (
            'pack_route_headers',
            dict(Probs='*fp32', Routes='*i1', Headers='*i64', Error='*i32'),
            dict(
                T=4096,
                E=256,
                K=6,
                R=64,
                V=args.virtual_ep,
                PS0=256,
                PS1=1,
                RS0=256,
                RS1=1,
                BM=8,
                BE=256,
            ),
        ),
        (
            'pack_sparse_route_headers',
            dict(Probs='*fp32', Routes='*i64', Headers='*i64', Error='*i32'),
            dict(
                T=4096, E=256, K=6, R=64, V=args.virtual_ep, PS0=6, PS1=1, RS0=6, RS1=1, BM=8, BK=8
            ),
        ),
        (
            'select_group_headers',
            dict(Global='*i64', Local='*i64'),
            dict(C=4096, R=64, V=args.virtual_ep, GROUP=2, K=6, B=256),
        ),
        (
            'count_local_routes',
            dict(Headers='*i64', Lookup='*i32', Counts='*i32'),
            dict(N=tokens * 6, E=256, B=256),
        ),
        (
            'prefix_local_routes',
            dict(Counts='*i32', Offsets='*i32', Cursors='*i32', Error='*i32'),
            dict(L=local, ALIGN=128, CAPACITY=capacity, BL=local),
        ),
        (
            'prefix_split_routes',
            {
                n: '*i32'
                for n in [
                    'Counts0',
                    'Counts1',
                    'Counts',
                    'Offsets',
                    'Work0',
                    'Work1',
                    'Starts0',
                    'Starts1',
                    'Cursor0',
                    'Cursor1',
                    'Error',
                ]
            },
            dict(L=local, ALIGN=128, CAPACITY=capacity, BL=local),
        ),
        (
            'scatter_local_routes',
            dict(
                Headers='*i64',
                Lookup='*i32',
                Counts='*i32',
                Offsets='*i32',
                Cursors='*i32',
                RowIndices='*i32',
                RowProbs='*fp32',
                Inverse='*i32',
                Error='*i32',
            ),
            dict(N=tokens * 6, E=256, K=6, CAPACITY=capacity, B=256, ROW_BASE=0),
        ),
        (
            'indexed_fc1',
            dict(
                X='*u8',
                Rows='*i32',
                RowProbs='*fp32',
                Counts='*i32',
                Offsets='*i32',
                WPtr='*i64',
                SPtr='*i64',
                Mid='*u8',
                MidScales='*u8',
            ),
            dict(
                H=4096,
                I=2048,
                L=32,
                SW=128,
                GLU=0,
                CLAMP=10.0,
                LINEAR_OFFSET=0.0,
                POST_PROBS=True,
                USE_TMA=False,
                PHASE=False,
                BM=128,
                BN=128,
                BK=128,
                BL=32,
                SMS=128,
            ),
        ),
        (
            'indexed_fc2',
            dict(
                Mid='*u8',
                MidScales='*u8',
                RowProbs='*fp32',
                Counts='*i32',
                Offsets='*i32',
                WPtr='*i64',
                SPtr='*i64',
                Output='*bf16',
            ),
            dict(
                H=4096,
                I=2048,
                L=32,
                SW=64,
                POST_PROBS=True,
                PHASE=False,
                BM=128,
                BN=128,
                BK=128,
                BL=32,
                SMS=128,
            ),
        ),
        (
            'reduce_local_outputs',
            dict(Experts='*bf16', Inverse='*i32', Output='*bf16'),
            dict(T=tokens, H=4096, K=6, B=1024),
        ),
    ]
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, signature, constants in cases:
        if args.carry and name == 'scatter_local_routes':
            signature['BeforeCounts'] = '*i32'
            constants.update(ROW_BASE=tokens // 2, N=tokens // 2 * 6)
        if args.carry and name.startswith('indexed_fc'):
            signature.update(WorkOffsets='*i32', RowStarts='*i32')
            constants['PHASE'] = True
        if name.startswith('indexed_fc'):
            constants['ALIGNED_WEIGHTS'] = args.aligned_weights
            constants['L'] = constants['BL'] = 256 // args.virtual_ep
        if name == 'indexed_fc1':
            constants['BN'] = args.fc1_block_n
        if name == 'indexed_fc1' and args.tma_gather:
            signature['XDescriptor'] = 'tensordesc<u8[1,128]>'
            constants['USE_TMA'] = True
        if name.startswith('indexed_fc'):
            constants['USE_WEIGHT_TMA'] = args.tuned_indexed
            if args.tuned_indexed:
                signature.update(WeightDescriptor='tensordesc<u8[128,128]>', WeightRows='*i32')
                if name == 'indexed_fc2':
                    signature['MidDescriptor'] = 'tensordesc<u8[128,128]>'
        fn = getattr(module, name)
        attrs = {}
        if name.startswith('indexed_fc') and args.aligned_buffers:
            attrs = {
                (fn.arg_names.index(k),): [['tt.divisibility', 16]]
                for k, v in signature.items()
                if v.startswith('*')
            }
        compiled = triton.compile(
            ASTSource(fn, signature=signature, constexprs=constants, attrs=attrs),
            target=GPUTarget('cuda', 100, 32),
            options=dict(
                num_warps=8 if not args.tuned_indexed and name.startswith('indexed_fc') else 4
            ),
        )
        if name in ('push_group_headers', 'wait_group_headers', 'release_group_headers'):
            ptx = compiled.asm['ptx']
            args.output.with_name(name + '.ptx').write_text(ptx)
            if name != 'release_group_headers':
                assert '.sys.acquire' in ptx and 'trap;' in ptx
            if name != 'wait_group_headers':
                assert '.sys.release' in ptx
        native = None
        if name.startswith('indexed_fc'):
            ptx = compiled.asm['ptx']
            native = 'tcgen05.mma' in ptx and 'block_scale' in ptx
            assert native, 'Indexed FP8 path must lower to native block-scaled Tensor Core MMA'
            if name == 'indexed_fc1' and args.tma_gather:
                assert 'gather4' in ptx, 'TMA operand variant must lower to hardware gather4'
            if args.tuned_indexed:
                assert 'cp.async.bulk.tensor.2d.' in ptx
            elif args.aligned_weights and not any(
                op in ptx
                for op in ('cp.async.cg.shared.global', 'ld.global.v4.b32', 'ld.global.v4.u32')
            ):
                raise AssertionError('Expected wide global operand loads')
            args.output.with_name(name + '.ptx').write_text(ptx)
        rows.append(dict(kernel=name, shared=compiled.metadata.shared, native_scaled_mma=native))
        print('COMPILED', json.dumps(rows[-1]), flush=True)
    result = dict(
        status='passed',
        target='sm100',
        triton=triton.__version__,
        cases=rows,
        scope='Compilation only; this is not GPU numerical or performance validation.',
    )
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
