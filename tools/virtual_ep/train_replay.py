# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Replay two DSv4 Flash block instances with fixed weights and full activation backward."""

import argparse
import contextlib
import copy
import dataclasses
import hashlib
import importlib
import json
import logging
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F


def tree_to(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(tree_to(x, device) for x in value)
    if isinstance(value, list):
        return [tree_to(x, device) for x in value]
    if isinstance(value, dict):
        if value.get("__cp_singleton__"):
            from megatron.core import parallel_state as mpu

            group = mpu.get_context_parallel_group()
            assert group.size() == 1
            return group
        if "__dataclass_module__" in value:
            cls = getattr(
                importlib.import_module(value["__dataclass_module__"]), value["__dataclass_name__"]
            )
            fields = {k: tree_to(v, device) for k, v in value["fields"].items()}
            if cls.__name__ == "PackedSeqParams":
                # The recorded dev fixture uses separate CP-off and layout metadata.
                singleton = fields.pop("cp_singleton_group", None)
                assert fields.pop("cp_partition_route", None) is None
                assert fields.get("local_cp_size") in (None, 1)
                if singleton is not None:
                    assert singleton.size() == 1
                    if fields.get("local_cp_size") == 1 and fields.get("cp_group") is None:
                        fields["cp_group"] = singleton
            return cls(**fields)
        return {k: tree_to(v, device) for k, v in value.items()}
    if dataclasses.is_dataclass(value):
        return dataclasses.replace(
            value,
            **{
                f.name: tree_to(getattr(value, f.name), device)
                for f in dataclasses.fields(value)
                if f.init
            },
        )
    return value


def tensor_output(output):
    return output[0] if isinstance(output, tuple) else output


def restore_config(record, *, precision="bf16", **overrides):
    cls = getattr(importlib.import_module(record["class_module"]), record["class_name"])
    fields = dict(record["fields"])
    fields.update(
        dict(
            activation_func=F.silu,
            fp8=None,
            fp8_param=False,
            fp4=None,
            fp8_param_gather=False,
            moe_megakernel_backend=None,
            moe_megakernel_backend_config=None,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            mtp_num_layers=None,
            tensor_model_parallel_size=1,
            context_parallel_size=1,
            expert_tensor_parallel_size=1,
            expert_model_parallel_size=64,
            cuda_graph_impl="none",
            cuda_graph_modules=None,
            deterministic_mode=True,
            moe_router_aux_loss_fusion=False,
            te_rng_tracker=True,
            recompute_granularity=None,
            cpu_offloading=False,
            fine_grained_activation_offloading=False,
            moe_router_force_load_balancing=False,
            moe_router_mock_maxvio=None,
            moe_router_padding_for_quantization=False,
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="hybridep",
            moe_grouped_gemm=True,
            moe_single_grouped_weight=False,
            moe_single_grouped_bias=False,
            use_transformer_engine_op_fuser=True,
            gradient_accumulation_fusion=True,
            moe_router_dtype="fp32",
            moe_hybridep_routing_map_mode="bool",
            moe_pad_experts_for_cuda_graph_inference=False,
            moe_expert_rank_capacity_factor=5.0,
            params_dtype=torch.bfloat16,
            bf16=True,
        )
    )
    if precision == "mxfp8":
        fields.update(
            fp8="e4m3", fp8_recipe="mxfp8", fp8_param=True, moe_router_padding_for_quantization=True
        )
    elif precision != "bf16":
        raise ValueError("Unsupported explicit model precision")
    fields.update(overrides)
    allowed = {f.name for f in dataclasses.fields(cls) if f.init}
    # Fields absent from the historical class are intentionally not invented.
    unknown = set(overrides) - allowed
    if unknown:
        raise ValueError(f"Unsupported explicit config fields: {unknown}")
    return cls(**{k: v for k, v in fields.items() if k in allowed})


def strict_restore(module, state):
    """All learned parameters and checkpoint tensors must be accounted for."""
    current = module.state_dict()
    missing_parameters = set(dict(module.named_parameters())) - set(state)
    if missing_parameters:
        raise RuntimeError(f"Unrestored genuine parameters: {missing_parameters}")
    unexpected = set(state) - set(current)
    if unexpected:
        raise RuntimeError(f"Unused captured state: {unexpected}")

    module.load_state_dict(state, strict=True)
    for name, param in module.named_parameters():
        if param.dtype != state[name].dtype:
            raise RuntimeError(
                "Trained parameter dtype changed: "
                + name
                + " "
                + str((param.dtype, state[name].dtype))
            )
        from megatron.core.fp8_utils import is_mxfp8tensor

        if is_mxfp8tensor(param):
            # Independently quantize the real master value with the native recipe.
            expected = param._quantizer(state[name].to(device=param.device))
            for component in (
                "_rowwise_data",
                "_rowwise_scale_inv",
                "_columnwise_data",
                "_columnwise_scale_inv",
            ):
                if getattr(param, component) is None:
                    continue
                if not torch.equal(getattr(param, component), getattr(expected, component)):
                    raise RuntimeError(
                        "Native MXFP8 checkpoint quantization differs: " + name + component
                    )
        elif not torch.equal(param.detach().cpu(), state[name]):
            raise RuntimeError("Loaded parameter differs from captured trained value: " + name)


class Block:
    def __init__(self, state, pg, logical_router=None):
        precision = self.precision = "mxfp8"
        from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_dsv4_stack_spec
        from megatron.core.models.hybrid.layers.hybrid_hyper_connection import (
            HyperConnectionHybridLayer,
        )
        from megatron.core.transformer.spec_utils import build_module

        acfg = restore_config(state["configs"][0], precision=precision)
        mcfg = restore_config(state["configs"][1], precision=precision)
        if logical_router is not None:
            # MoonEP operates on compact outputs from the original DSv4 router.
            mcfg = restore_config(
                state["configs"][1],
                precision=precision,
                moe_virtual_expert_load_balance=True,
                moe_hybridep_routing_map_mode="indices",
                moe_router_enable_expert_bias=False,
                moe_expert_rank_capacity_factor=None,
                moe_use_grouped_tensor=True,
                moe_flex_dispatcher_num_sms=32,
            )
        number = 2 * (state["layer_0based"] + 1)
        # Main selects CSA from the static stack specification and layer config.
        specs = hybrid_dsv4_stack_spec.submodules
        if acfg.compress_ratio != 4:
            raise ValueError("Expected a ratio-four CSA fixture at block 20")
        aspec = specs.csa_qk_layernorm_layer if acfg.qk_layernorm else specs.csa_layer
        from megatron.core.fp8_utils import get_fp8_context

        with get_fp8_context(acfg, is_init=True):
            inner_attention = build_module(
                aspec,
                config=acfg,
                layer_number=number - 1,
                add_layer_offset=False,
                pg_collection=pg,
            )
            self.attention = HyperConnectionHybridLayer(acfg, inner_attention).cuda()
        with get_fp8_context(mcfg, is_init=True):
            inner_moe = build_module(
                specs.moe_layer,
                config=mcfg,
                layer_number=number,
                add_layer_offset=False,
                pg_collection=pg,
                hash_moe_layer_threshold=6,
            )
            self.target = HyperConnectionHybridLayer(mcfg, inner_moe).cuda()
        if logical_router is not None:
            logical_router.config = copy.copy(logical_router.config)
            logical_router.config.moe_virtual_expert_load_balance = True
            self.target.inner_layer.mlp.router = logical_router
        strict_restore(self.attention, state["attention"])
        strict_restore(self.target, state["moe"])
        for module in (self.attention, self.target):
            module.train()
            for param in module.parameters():
                # TE accumulates into caller-owned FP32 buffers.
                param.main_grad = torch.zeros(param.shape, device=param.device, dtype=torch.float32)
                param.grad_added_to_main_grad = False
                param.overwrite_main_grad = False
                param.requires_grad_(True)
        self.moe = self.target.inner_layer.mlp
        self.moe.router.frozen_expert_bias = True

    def __call__(self, fixture):
        from megatron.core.fp8_utils import get_fp8_context

        with get_fp8_context(self.target.config):
            if hasattr(self, "schedule"):
                self.schedule.forward_start()
            result = self.attention(*fixture["attention_args"], **fixture["attention_kwargs"])
            new_hidden = tensor_output(result)
            self.last_attention = new_hidden
            return self.target_only(fixture, new_hidden)

    def target_only(self, fixture, new_hidden):
        margs = list(fixture["moe_args"])
        mkwargs = dict(fixture["moe_kwargs"])
        if margs:
            margs[0] = new_hidden
        else:
            mkwargs["hidden_states"] = new_hidden
        with torch.profiler.record_function("target_mhc_router_moe"):
            output = self.target(*margs, **mkwargs)
        return tensor_output(output)


def digest(t):
    return hashlib.sha256(
        t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def run():
    ap = argparse.ArgumentParser()
    for key in ('fixtures', 'output', 'mode'):
        ap.add_argument('--' + key, required=True)
    ap.add_argument(
        "--reference-dir",
        type=Path,
        help="Unique audit directory shared across matched runs. Write reference samples first.",
    )
    ap.add_argument(
        "--graph-events",
        action="store_true",
        help="Use external timing events inside capture for phase diagnostics.",
    )
    ap.add_argument(
        "--forward-path",
        choices=(
            "reference",
            "weighted",
            "overlap",
            "mxfp8",
            "direct",
            "fused",
            "compact",
            "stable",
            "inline",
            "inline128",
            "late",
            "static",
            "reverse",
            "pool",
            "trim",
        ),
        default="reference",
    )
    ap.add_argument(
        "--write-reference", action="store_true", help="Save matched VEP audit samples."
    )
    ap.add_argument(
        "--match-prob-sum",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use the reference FP32 probability gradient reduction.",
    )
    ap.add_argument(
        "--grad-backend",
        choices=["rs", "nvls", "egtp", "ce", "ce-bounded", "ce-bf16"],
        default="rs",
    )
    ap.add_argument("--grad-blocks", type=int, default=16)
    ap.add_argument(
        "--force-balance",
        action="store_true",
        help="Replay the same two rank-local RandomSTE draws on every step with neutral bias.",
    )
    ap.add_argument(
        "--profile-dir",
        type=Path,
        help="Export one rank-zero Chrome trace after each timed cohort.",
    )
    args = ap.parse_args()
    if args.grad_blocks < 1 or (args.mode.endswith("moon") and args.grad_backend != "rs"):
        ap.error("Gradient backends require VEP and positive launch bounds")
    if args.match_prob_sum is None:
        args.match_prob_sum = args.forward_path != "reference"
    if args.match_prob_sum and args.forward_path == "reference":
        ap.error("--match-prob-sum requires a weighted forward")
    if args.write_reference and args.reference_dir is None:
        ap.error("--write-reference requires --reference-dir")
    if args.forward_path != "reference" and not args.mode.removeprefix("graph").startswith("fast"):
        ap.error("Select a fast VEP mode for optimized forwards")
    modes = {
        flavor + stage + suffix
        for flavor in ("", "fast")
        for stage in ("s0", "s1", "s2", "s3")
        for suffix in ("", "v16")
    }
    if args.mode.removeprefix("graph") not in modes | {"moon"}:
        ap.error(
            "Expected moon or s0/s1/s2/s3 with optional fast prefix and v16 suffix. Prefix graph for capture."
        )
    graph_mode = args.mode.startswith("graph")
    if args.graph_events and not graph_mode:
        ap.error("graph-events requires graph mode")
    args.mode = args.mode.removeprefix("graph")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if graph_mode:
        torch.cuda.set_stream(torch.cuda.Stream())
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    rank = dist.get_rank()
    assert dist.get_world_size() == 64
    from megatron.core import parallel_state as mpu
    from megatron.core.fp8_utils import is_mxfp8tensor
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    mpu.initialize_model_parallel(expert_model_parallel_size=64, expert_tensor_parallel_size=1)
    model_parallel_cuda_manual_seed(20261128, te_rng_tracker=True)
    pg = ProcessGroupCollection.use_mpu_process_groups()
    logging.getLogger("CSACompressorForward").setLevel(logging.ERROR)
    root = Path(args.fixtures)
    owners = [
        json.loads(p.read_text())["rank"]
        for p in sorted(root.glob("capture_rank*.json"))
        if json.loads(p.read_text())["owns_target"]
    ]
    assert len(owners) == 64
    owner = owners[rank]
    state = torch.load(root / f"state_rank{owner:03d}.pt", map_location="cpu", weights_only=False)

    assert state["layer_0based"] == 20

    from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler

    MoEAuxLossAutoScaler.set_loss_scale(torch.ones(1, device="cuda"))
    out = Path(args.output)
    out.mkdir(exist_ok=True, parents=True)

    def say(*a):
        if not rank:
            print(*a, flush=True)

    def sample(cid):
        return tree_to(
            torch.load(
                root / f"sample{cid*64+rank:04d}_rank{owner:03d}.pt",
                map_location='cpu',
                weights_only=False,
            ),
            'cuda',
        )

    def layer(st):
        with torch.no_grad():
            b = Block(st, pg)
            if args.mode == 'moon':
                b = Block(st, pg, logical_router=b.moe.router)
            for module, key in [(b.attention, 'attention'), (b.target, 'moe')]:
                for n, p in module.named_parameters():
                    if is_mxfp8tensor(p):
                        q = p._quantizer
                        q.set_usage(rowwise=True, columnwise=True)
                        full = q(st[key][n].to(p.device))
                        for field in ('_rowwise_data', '_rowwise_scale_inv'):
                            assert torch.equal(getattr(p, field), getattr(full, field))
                        for field in ('_columnwise_data', '_columnwise_scale_inv'):
                            setattr(p, field, getattr(full, field))
            b.moe.router.register_forward_hook(lambda mod, inp, y: setattr(b, 'pair', y))
            return b

    second = dict(state, moe=dict(state['moe']))
    names = sorted(
        k
        for k in state['moe']
        if 'experts.linear_fc2.weight' in k
        and 'shared' not in k
        and torch.is_tensor(state['moe'][k])
        and state['moe'][k].ndim == 2
    )
    assert len(names) == 4
    for j, n in enumerate(names):
        second['moe'][n] = state['moe'][names[(j + 1) % 4]]
    current = [0]
    if args.force_balance:
        import megatron.core.transformer.moe.router as routing

        # Same fixed RandomSTE draw per rank and block, independent of model construction.
        original_draw = routing.apply_random_logits
        draws = [
            routing.apply_random_logits(
                torch.empty((4096, 256), device='cuda', dtype=torch.float32)
            )
            for _ in range(2)
        ]

        class ReplaySTE(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                v = draws[current[0]]
                assert x.dtype == v.dtype and x.numel() == v.numel()
                return v.view_as(x).clone()

            @staticmethod
            def backward(ctx, dy):
                return dy

        routing.apply_random_logits = ReplaySTE.apply
    layers = [layer(st) for st in [state, second]]
    engine = None
    if args.mode != 'moon':
        from vep_backward import Engine

        engine = Engine(
            layers,
            pg,
            args.mode,
            graph_events=args.graph_events,
            match_sum=args.match_prob_sum,
            forward_path=args.forward_path,
            grad_backend=args.grad_backend,
            grad_blocks=args.grad_blocks,
        )
    if args.force_balance:
        for b in layers:
            b.moe.router.config.moe_router_force_load_balancing = True
            if b.moe.router.expert_bias is not None:
                with torch.no_grad():
                    b.moe.router.expert_bias.zero_()
    say('READY', args.mode)
    for cid in range(1 if args.force_balance else 4):
        f = sample(cid)

        def forward(b, x):
            aa = list(f['attention_args'])
            kw = dict(f['attention_kwargs'])
            if aa:
                aa[0] = x
            else:
                kw['hidden_states'] = x
            return b(dict(f, attention_args=aa, attention_kwargs=kw))

        x = (
            (
                f['attention_args'][0]
                if f['attention_args']
                else f['attention_kwargs']['hidden_states']
            )
            .detach()
            .requires_grad_()
        )
        dy = (
            torch.randn(
                x.shape,
                device=x.device,
                dtype=x.dtype,
                generator=torch.Generator(device='cuda').manual_seed(314159 + rank + cid * 64),
            )
            * 0.001
        )
        say('INPUT', cid, x.shape)
        events = {
            k: torch.cuda.Event(enable_timing=True, external=args.graph_events)
            for k in "start f0 f1 att1 end1 att0 end0".split()
        }

        def stamp(k):
            def hook(grad):
                events[k].record()

            return hook

        def step():
            x.grad = None
            events['start'].record()
            if engine:
                engine.begin(events["start"])
            current[0] = 0
            z = forward(layers[0], x)
            events['f0'].record()
            current[0] = 1
            y = forward(layers[1], z)
            events['f1'].record()
            layers[1].last_attention.register_hook(stamp('att1'))
            z.register_hook(stamp('end1'))
            layers[0].last_attention.register_hook(stamp('att0'))
            if engine:
                engine.before_backward()
            y.backward(dy)
            if engine:
                engine.finish()
            events['end0'].record()
            return y

        params = [p for b in layers for m in (b.target, b.attention) for p in m.parameters()]
        captured = False

        def clear():
            for p in params:
                if not captured:
                    p.grad = None
                p.main_grad.zero_()

        clear()
        y = step()
        torch.cuda.synchronize()
        say('BACKWARD_OK', cid)

        def audit():
            result = {}
            assignments = []
            for i, b in enumerate(layers):
                probs, ids = b.pair
                assert ids.shape == (4096, 6) and ids.dtype == torch.int64
                counts = torch.bincount(ids.flatten(), minlength=256)
                dist.all_reduce(counts)
                assignments.append(counts[rank * 4 : rank * 4 + 4])
                result[str(i)] = [
                    digest(ids),
                    float(counts.reshape(64, 4).sum(1).max() / 24576 - 1),
                ]
            weights = [
                lin.get_parameter(f'weight{j}').main_grad
                for b in layers
                for lin in (b.moe.experts.linear_fc1, b.moe.experts.linear_fc2)
                for j in range(4)
            ]
            norms = torch.stack([t.float().norm() for t in [x.grad, y, *weights]])
            active = torch.cat([a.repeat(2) for a in assignments]) > 0
            assert (
                norms.isfinite().all()
                and (norms[:2] > 0).all()
                and torch.equal(norms[2:] > 0, active)
            ), (norms, assignments)
            check = [x.grad, y] + weights
            for b in layers:
                router = b.moe.router.weight
                grad = router.grad if router.grad is not None else router.main_grad
                assert grad.float().norm().isfinite() and grad.float().norm() > 0
                check.append(grad)
            # Optional reference for comparison across separate launches.
            refroot = args.reference_dir
            delta = {}
            if refroot is not None:
                refroot.mkdir(exist_ok=True, parents=True)
                ref = refroot / f"{rank}-{cid}.pt"
                # Compare deterministic strided samples, plus full per-tensor norms.
                sm = torch.stack(
                    [
                        t.detach().flatten()[:: max(1, t.numel() // 8192)][:8192].float()
                        for t in check
                    ]
                )
                assert sm.isfinite().all()
                if args.mode == 'moon' or args.write_reference:
                    if not ref.exists():
                        torch.save((digest(dy), sm.cpu()), ref)
                    else:
                        h, stored = torch.load(ref, map_location="cpu", weights_only=True)
                        assert h == digest(dy) and torch.equal(
                            sm.cpu(), stored
                        ), "stale reference directory"
                else:
                    h, base = torch.load(ref, map_location='cpu', weights_only=True)
                    assert h == digest(dy)
                    base = base.cuda()
                    delta = dict(
                        l2=((sm - base).norm(dim=1) / base.norm(dim=1).clamp_min(1.0e-12)).tolist(),
                        cos=F.cosine_similarity(sm, base).tolist(),
                    )
            return dict(
                rows=[int(l.splits.sum()) for l in engine.slots] if engine else [],
                assigned=[a.tolist() for a in assignments],
                check=delta,
                dy=digest(dy),
                routes=result,
                norms=norms.tolist(),
                hashes=[digest(x.grad), digest(y)] + [digest(t) for t in weights],
            )

        info = audit()
        for _ in range(4):
            clear()
            step()
        call = step
        if graph_mode:
            from megatron.core.tensor_parallel.random import get_all_rng_states

            stream = torch.cuda.current_stream()
            with torch.cuda.stream(stream):
                for _ in range(3):
                    clear()
                    y = step()
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            for gen in get_all_rng_states().values():
                cg.register_generator_state(gen)
            clear()
            with torch.cuda.graph(cg, stream=stream):
                static = step()
            # Keep autograd-owned grad pointers alive for replay.
            captured = True
            torch.cuda.synchronize()

            def call():
                cg.replay()
                return static

            for _ in range(4):
                clear()
                y = call()
            torch.cuda.synchronize()
            capture_audit = audit()
            assert capture_audit['routes'] == info['routes']
            assert capture_audit['hashes'] == info['hashes'], [
                k for k, (u, v) in enumerate(zip(capture_audit['hashes'], info['hashes'])) if u != v
            ]
            say('GRAPH_OK', cid)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        free, total = torch.cuda.mem_get_info()
        times = []
        phases = []
        for _ in range(15):
            clear()
            dist.barrier()
            torch.cuda.synchronize()
            t = time.perf_counter()
            y = call()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t) * 500)
            if not graph_mode or args.graph_events:
                phases.append(
                    dict(
                        **{k: events['start'].elapsed_time(v) for k, v in events.items()},
                        **(engine.trace() if engine else {}),
                    )
                )
        last = audit()
        assert last["routes"] == info["routes"]
        assert last["hashes"] == info["hashes"], [
            k for k, (a, b) in enumerate(zip(last["hashes"], info["hashes"])) if a != b
        ]
        info.update(
            match_sum=args.match_prob_sum,
            forward_path=args.forward_path,
            times=times,
            force_balance=args.force_balance,
            phases=phases,
            grad_backend=args.grad_backend,
            grad_blocks=args.grad_blocks,
            workspace_gib=engine.grad_exchange.extra_bytes / 2**30 if engine else 0,
            device_used_gib=(total - free) / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            peak=torch.cuda.max_memory_allocated() / 2**30,
        )
        if engine and (not graph_mode or args.graph_events):
            info['trace'] = engine.trace()
        if args.profile_dir is not None:
            clear()
            dist.barrier()
            capture = (
                torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                )
                if rank == 0
                else contextlib.nullcontext()
            )
            with capture as prof:
                with torch.profiler.record_function("ProfilerStep#0"):
                    y = call()
                    torch.cuda.synchronize()
            if rank == 0:
                args.profile_dir.mkdir(parents=True, exist_ok=True)
                trace = args.profile_dir / f"{args.mode}-{args.grad_backend}-c{cid}-rank0.json.gz"
                prof.export_chrome_trace(str(trace))
            dist.barrier()
        (out / f'rank{rank:03d}_c{cid}.json').write_text(json.dumps(info))
        say('COHORT', cid, sorted(times)[7])
        if graph_mode:
            del call, static
            cg.reset()
    if args.force_balance:
        routing.apply_random_logits = original_draw
    if engine:
        engine.close()
    dist.barrier()
    mpu.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == '__main__':
    run()
