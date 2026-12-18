# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Replay trusted DSv4 Flash block-20 state and inputs with frozen virtual EP."""

import argparse
import contextlib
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

from megatron.core.transformer.moe.frozen_virtual_ep import FrozenVirtualEP
from megatron.core.transformer.moe.virtual_ep_graph import FrozenGraphSegment
from megatron.core.transformer.moe.virtual_ep_hybrid_graph import (
    FrozenHybridGraphSegment,
)


def canonical(probabilities, routes, width):
    if routes.dtype == torch.bool:
        assert routes.ndim == 2 and routes.size(1) == width
        return probabilities, routes
    valid = routes >= 0
    ids = routes.long().clamp_min(0)
    counts = torch.zeros(
        (routes.size(0), width), device=routes.device, dtype=torch.int32
    )
    counts.scatter_add_(1, ids, valid.int())
    assert bool((counts <= 1).all()), "Repeated logical or physical instance"
    dense = probabilities.new_zeros(counts.shape)
    dense.scatter_add_(1, ids, torch.where(valid, probabilities, 0))
    return dense, counts.bool()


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
                importlib.import_module(value["__dataclass_module__"]),
                value["__dataclass_name__"],
            )
            fields = {k: tree_to(v, device) for k, v in value["fields"].items()}
            if cls.__name__ == "PackedSeqParams":
                # The recorded dev fixture uses separate CP-off and layout metadata.
                singleton = fields.pop("cp_singleton_group", None)
                assert fields.pop("cp_partition_route", None) is None
                assert fields.get("local_cp_size") in (None, 1)
                if singleton is not None:
                    assert singleton.size() == 1
                    if (
                        fields.get("local_cp_size") == 1
                        and fields.get("cp_group") is None
                    ):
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
            fp8="e4m3",
            fp8_recipe="mxfp8",
            fp8_param=True,
            moe_router_padding_for_quantization=True,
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
                if not torch.equal(
                    getattr(param, component), getattr(expected, component)
                ):
                    raise RuntimeError(
                        "Native MXFP8 checkpoint quantization differs: "
                        + name
                        + component
                    )
        elif not torch.equal(param.detach().cpu(), state[name]):
            raise RuntimeError(
                "Loaded parameter differs from captured trained value: " + name
            )


def parameter_digest(module):
    from megatron.core.fp8_utils import is_mxfp8tensor

    result = {}
    for name, p in module.named_parameters():
        value = p.dequantize() if is_mxfp8tensor(p) else p.detach()
        raw = value.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        result[name] = hashlib.sha256(raw).hexdigest()
    return result


class Block:
    def __init__(self, state, pg, tight=False):
        precision = self.precision = "mxfp8"
        self.vep = None
        self.segments = []
        from megatron.core.models.hybrid.hybrid_layer_specs import (
            hybrid_dsv4_stack_spec,
        )
        from megatron.core.models.hybrid.layers.hybrid_hyper_connection import (
            HyperConnectionHybridLayer,
        )
        from megatron.core.transformer.spec_utils import build_module

        acfg = restore_config(state["configs"][0], precision=precision)
        mcfg = restore_config(state["configs"][1], precision=precision)
        if tight:
            mcfg = restore_config(
                state['configs'][1],
                precision=precision,
                moe_expert_rank_capacity_factor=1.125,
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
        strict_restore(self.attention, state["attention"])
        strict_restore(self.target, state["moe"])
        for module in (self.attention, self.target):
            module.eval()
            for param in module.parameters():
                # TE fused grouped ops require a real owner-provided main-grad
                # destination even in forward-only mode. This caller owns it;
                # no optimizer or backward operation is constructed.
                param.main_grad = torch.zeros(
                    param.shape, device=param.device, dtype=torch.float32
                )
                param.grad_added_to_main_grad = False
                param.overwrite_main_grad = False
                param.requires_grad_(False)
        self.moe = self.target.inner_layer.mlp
        self.moe.router.frozen_expert_bias = True
        self._loaded_parameter_digests = (
            {
                "attention": parameter_digest(self.attention),
                "moe": parameter_digest(self.target),
            }
            if precision == "mxfp8"
            else None
        )

    def verify_source_parameters(self, state):
        for prefix, module in [("attention", self.attention), ("moe", self.target)]:
            if self.precision == "mxfp8":
                assert (
                    parameter_digest(module) == self._loaded_parameter_digests[prefix]
                ), ("Frozen MXFP8 learned parameter changed", prefix)
            else:
                for name, param in module.named_parameters():
                    assert torch.equal(param.detach().cpu(), state[prefix][name]), (
                        "Frozen learned parameter changed",
                        prefix,
                        name,
                    )

    def install(
        self,
        pg,
        size,
        launch,
        aligned,
        tune_indexed=True,
        te=False,
        fuse_scale=False,
        direct_mxfp8=False,
        valid_rows=False,
        alignment=256,
        source_mode="pack",
        return_parts=1,
        pool=None,
    ):
        from megatron.core.tensor_parallel.random import get_all_rng_states

        generators = tuple(get_all_rng_states().values())
        hc = self.target.hyper_connection
        for module, name, cls in [
            (self.attention, "forward", FrozenHybridGraphSegment),
            (hc, "forward", FrozenGraphSegment),
            (hc, "fused_h_res_h_post_bda", FrozenGraphSegment),
            (self.target.inner_layer.pre_mlp_layernorm, "forward", FrozenGraphSegment),
        ]:
            segment = cls(getattr(module, name), rng_generators=generators)
            setattr(module, name, segment)
            self.segments.append(segment)
        self.vep = FrozenVirtualEP(
            self.moe,
            pg.ep,
            size,
            launch=launch,
            aligned_weights=aligned,
            tune_indexed=tune_indexed,
            source_mode=source_mode,
            return_parts=return_parts,
            pool=pool,
            row_capacity=40960 if te else None,
        )
        if te:
            from megatron.core.transformer.moe.virtual_ep_te import install_te

            install_te(
                self.vep,
                pg,
                fuse_scale=fuse_scale,
                direct_mxfp8=direct_mxfp8,
                valid_rows=valid_rows,
                alignment=alignment,
            )
        self.segments.extend(
            [
                self.vep.router,
                self.vep.compute,
                *self.vep.extra_returns,
                self.vep.shared,
                self.vep.final,
            ]
        )

    def __call__(self, fixture):
        from megatron.core.fp8_utils import get_fp8_context

        with get_fp8_context(self.target.config):
            if self.vep:
                self.vep.begin()
            result = self.attention(
                *fixture["attention_args"], **fixture["attention_kwargs"]
            )
            new_hidden = tensor_output(result)
            if self.vep:
                self.vep.after_attention()
            self.last_attention = new_hidden
            return self.target_only(fixture, new_hidden, prepared=True)

    def target_only(self, fixture, new_hidden, prepared=False):
        if not prepared:
            from megatron.core.fp8_utils import get_fp8_context

            with get_fp8_context(self.target.config):
                self.vep.begin()
                self.vep.after_attention()
                return self.target_only(fixture, new_hidden, prepared=True)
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


class Timeline:
    """Graph-aware CUDA events for the frozen forward benchmark."""

    def __init__(self, block, v=None):
        self.events = {}
        self.block = block
        self.create('total')
        self.bind('attention', block.attention, 'forward')
        self.bind('router', block.moe, 'route')
        if v is None:
            self.bind('dispatch', block.moe, 'dispatch')
            self.bind('expert', block.moe.experts, 'forward')
            self.bind('shared', block.moe, 'shared_experts_compute')
            self.bind('combine', block.moe, 'combine')
        else:
            self.bind('dispatch', v.exchange, 'start_headers')
            self.bind('weight_wait', v.transport, 'wait')
            if v.transport.source_mode == "pack":
                self.bind("weight_pack", v.transport, "pack_source")
            if v.transport.source_mode != "resident":
                self.bind("weight_gather", v.transport, "gather_weights")
            self.bind_parts("reduce_scatter", v.exchange, "reduce_output")
            self.bind_parts("return_a2a_unpack", v.exchange, "return_output")
            self.bind('shared', v.shared, 'function')
            self.bind('index', v.workspace, 'prepare_indices')
            if hasattr(v.workspace, 'permute'):
                self.bind('permute', v.workspace, 'permute')
            self.bind('expert', v.workspace, 'compute_phase')
            self.bind('combine', v.exchange, 'join')

    def create(self, key):
        self.events[key] = [
            torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)
        ]
        for e in self.events[key]:
            e.record()
        return self.events[key]

    def bind_parts(self, key, exchange, attr):
        pairs = [self.create(f"{key}_{part}") for part in range(exchange.return_parts)]
        original = getattr(exchange, attr)

        def measure(*args, **kwargs):
            index = sum(exchange.return_submitted) - 1
            begin, end = pairs[index]
            begin.record()
            result = original(*args, **kwargs)
            end.record()
            return result

        setattr(exchange, attr, measure)

    def bind(self, key, obj, attr):
        begin, end = self.create(key)
        fn = getattr(obj, attr)

        def measure(*args, **kwargs):
            begin.record()
            result = fn(*args, **kwargs)
            end.record()
            return result

        setattr(obj, attr, measure)

    def measure(self, fixture):
        rows = []
        a, b = self.events['total']
        for _ in range(30):
            dist.barrier()
            torch.cuda.synchronize()
            a.record()
            self.block(fixture)
            b.record()
            b.synchronize()
            rows.append(
                {
                    k: [a.elapsed_time(u), a.elapsed_time(v)]
                    for k, (u, v) in self.events.items()
                }
            )
        return rows

    def profile(self, fixture, out, rank):
        dist.barrier()
        torch.cuda.synchronize()
        if rank in (0, 1, 21, 53):
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof:
                dist.barrier()
                torch.cuda.synchronize()
                for _ in range(3):
                    self.block(fixture)
                    torch.cuda.synchronize()
            prof.export_chrome_trace(str(out / f'rank{rank:03d}.trace.json.gz'))
        else:
            dist.barrier()
            torch.cuda.synchronize()
            for _ in range(3):
                self.block(fixture)
                torch.cuda.synchronize()
        dist.barrier()


def run_balanced_m0(args, block, state, sample, refs, rank, out):
    from megatron.core.tensor_parallel.random import get_all_rng_states

    saved = {}

    def tap(mod, inp, result):
        saved['pair'] = result

    hook = block.moe.router.register_forward_hook(tap)
    for _ in range(6):
        block(sample(0))
    torch.cuda.synchronize()
    print('EAGER_OK', rank, flush=True)
    generators = tuple(get_all_rng_states().values())
    hc = block.target.hyper_connection
    for module, name, cls in [
        (block.attention, 'forward', FrozenHybridGraphSegment),
        (hc, 'forward', FrozenGraphSegment),
        (hc, 'fused_h_res_h_post_bda', FrozenGraphSegment),
        (block.target.inner_layer.pre_mlp_layernorm, 'forward', FrozenGraphSegment),
        (block.moe, 'forward', FrozenHybridGraphSegment),
    ]:
        g = cls(getattr(module, name), rng_generators=generators)
        setattr(module, name, g)
        block.segments.append(g)
    if args.events:
        timeline = Timeline(block)
    for cid, (native, p0, r0) in enumerate(refs):
        fixture = sample(cid)

        def audit():
            y = block(fixture)
            probs, routes = canonical(*saved['pair'], 256)
            assert torch.equal(probs, p0) and torch.equal(routes, r0)
            loads = routes.sum(0).reshape(64, 4).sum(1)
            dist.all_reduce(loads)
            assert loads.sum().item() == 1572864
            a, b = y.double().flatten(), native.double().flatten()
            rel = float((a - b).norm() / b.norm())
            cos = float(torch.dot(a, b) / (a.norm() * b.norm()))
            assert rel <= 0.01 and cos >= 0.999, (rank, cid, rel, cos)
            return dict(
                maxvio=int(loads.max()) / 24576 - 1,
                relative_l2=rel,
                cosine=cos,
                mismatch=[],
                hashes=dict(
                    output_sha256=digest(y),
                    logical_route_sha256=digest(routes),
                    prob_sha256=digest(probs),
                    attention=digest(block.last_attention),
                ),
            )

        for _ in range(20):
            block(fixture)
        before = audit()
        wall = []
        for _ in range(100):
            dist.barrier()
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            t = time.perf_counter()
            start.record()
            block(fixture)
            end.record()
            end.synchronize()
            wall.append((time.perf_counter() - t) * 1000)
        after = audit()
        if args.events:
            rows = timeline.measure(fixture)
            if cid == 3:
                timeline.profile(fixture, out, rank)
            assert audit() == before
            after['timeline'] = before['timeline'] = rows
        assert before == after
        assert all(g.captures == 1 and g.replays >= 100 for g in block.segments)
        (out / f'rank{rank:03d}_c{cid}.json').write_text(
            json.dumps(dict(**after, wall=wall))
        )
        if not rank:
            print('COHORT', cid, after['maxvio'], flush=True)
    block.verify_source_parameters(state)
    hook.remove()
    dist.barrier()
    from megatron.core import parallel_state as mpu

    saved.clear()
    for segment in reversed(block.segments):
        segment.graph.reset()
    torch.cuda.synchronize()
    dist.barrier()
    mpu.destroy_model_parallel()
    dist.destroy_process_group()


@torch.no_grad()
def run(stack):
    p = argparse.ArgumentParser()
    p.add_argument("--fixtures", required=True)
    p.add_argument("--size", type=int, choices=(4, 8, 16), required=True)
    p.add_argument("--launch", choices=("pre", "post", "input"), required=True)
    p.add_argument("--gold", required=True)
    p.add_argument("--scalar", action="store_true")
    p.add_argument(
        "--untuned-indexed",
        action="store_true",
        help="Use the original aligned eight-warp GEMMs.",
    )
    p.add_argument("--output", required=True)
    p.add_argument(
        "--boundary-dir",
        type=Path,
        help="Node-local reference hidden states for paired replay.",
    )
    p.add_argument(
        "--record-boundary",
        action="store_true",
        help="Create or verify the dev reference inputs.",
    )
    p.add_argument(
        '--m0',
        action='store_true',
        help='Use native HybridEP with a checked 1.125x budget under --force-balance.',
    )
    p.add_argument(
        '--force-balance',
        dest='force',
        action='store_true',
        help='Replay four fixed rank-local RandomSTE draws with neutral expert bias.',
    )
    p.add_argument(
        '--te',
        action='store_true',
        help='Permute into a VEP4/8 TE grouped MLP with 40960 packed rows.',
    )
    p.add_argument(
        '--events',
        action='store_true',
        help='Instrument graph boundaries and profile the fourth input.',
    )
    p.add_argument(
        "--fuse-scale",
        action="store_true",
        help="Fuse TE FC2 scaling with local reduction.",
    )
    p.add_argument(
        "--direct-mxfp8",
        action="store_true",
        help="Feed swizzled MXFP8 activations directly to the TE grouped GEMM.",
    )
    p.add_argument(
        "--valid-rows",
        action="store_true",
        help="Use device offsets to limit work to aligned live segments.",
    )
    p.add_argument(
        "--vep-expert-alignment", type=int, choices=(64, 128, 256), default=256
    )
    p.add_argument(
        "--vep-source", choices=("pack", "static", "arena", "resident"), default="pack"
    )
    p.add_argument("--vep-return-parts", type=int, choices=(1, 2, 4), default=1)
    args = p.parse_args()
    if (
        args.vep_expert_alignment != 256
        or args.vep_return_parts != 1
        or args.vep_source != "pack"
    ) and not args.valid_rows:
        p.error("CE ablations require --te --fuse-scale --direct-mxfp8 --valid-rows")
    if args.direct_mxfp8 and not args.fuse_scale:
        p.error("--direct-mxfp8 requires --fuse-scale")
    if args.valid_rows and not args.direct_mxfp8:
        p.error("--valid-rows requires --direct-mxfp8")
    if args.fuse_scale and not args.te:
        p.error("--fuse-scale requires --te")
    if args.m0 and (not args.force or args.te):
        p.error("--m0 requires --force-balance and excludes --te")
    if (args.force or args.te) and (
        args.size not in (4, 8)
        or args.boundary_dir
        or args.scalar
        or args.untuned_indexed
    ):
        p.error(
            "The comparison requires aligned VEP4 or VEP8, without isolated-boundary replay"
        )

    if args.record_boundary and args.boundary_dir is None:
        p.error("--record-boundary requires --boundary-dir")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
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

    mpu.initialize_model_parallel(
        expert_model_parallel_size=64, expert_tensor_parallel_size=1
    )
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
    state = torch.load(
        root / f"state_rank{owner:03d}.pt", map_location="cpu", weights_only=False
    )

    assert state["layer_0based"] == 20
    block = Block(state, pg)
    assert all(is_mxfp8tensor(p) for p in block.moe.experts.parameters())
    gold = json.loads(Path(args.gold).read_text())
    out = Path(args.output)
    out.mkdir(exist_ok=True, parents=True)

    if args.force:
        import megatron.core.transformer.moe.router as routing

        original = routing.apply_random_logits
        # Materialize exactly four native RandomSTE tensors for identical graph replays.
        bank = [
            original(torch.empty((4096, 256), device='cuda', dtype=torch.float32))
            for _ in range(4)
        ]
        fixed = torch.empty_like(bank[0])

        def replay_logits(logits):
            assert logits.numel() == fixed.numel() and logits.dtype == fixed.dtype
            return fixed.view_as(logits).clone()

        # Process-local benchmark only. Restore the original generator on return.
        stack.callback(setattr, routing, "apply_random_logits", original)
        routing.apply_random_logits = replay_logits

        def force(b):
            b.moe.router.config.moe_router_force_load_balancing = True
            if b.moe.router.expert_bias is not None:
                b.moe.router.expert_bias.zero_()

        force(block)

    def sample(cid):
        if args.force:
            fixed.copy_(bank[cid])
        return tree_to(
            torch.load(
                root / f"sample{cid*64+rank:04d}_rank{owner:03d}.pt",
                map_location="cpu",
                weights_only=False,
            ),
            "cuda",
        )

    refs = []
    for cid in range(4):
        fixture = sample(cid)
        for _ in range(3):
            block(fixture)
        logical = []
        hook = block.moe.router.register_forward_hook(
            lambda m, i, y: logical.append(tuple(t.clone() for t in y))
        )
        try:
            native = block(fixture).clone()
        finally:
            hook.remove()
        refs.append((native, *canonical(*logical[0], 256)))
    if rank == 0:
        print("NATIVE_READY", flush=True)
    if args.force:
        for _, p0, r0 in refs:
            counts = r0.sum(0)
            dist.all_reduce(counts)
            padded = ((counts + 255) // 256 * 256).view(64, 4).sum(1)
            assert int(padded.max()) <= 27648, (padded, rank)
            assert int(counts.sum()) == 1572864
        if args.m0:
            block = Block(state, pg, tight=True)
            force(block)
    if args.m0:
        return run_balanced_m0(args, block, state, sample, refs, rank, out)
    block.install(
        pg,
        args.size,
        args.launch,
        not args.scalar,
        tune_indexed=not args.untuned_indexed,
        te=args.te,
        fuse_scale=args.fuse_scale,
        direct_mxfp8=args.direct_mxfp8,
        valid_rows=args.valid_rows,
        alignment=args.vep_expert_alignment,
        source_mode=args.vep_source,
        return_parts=args.vep_return_parts,
    )
    v = block.vep
    if args.events:
        timeline = Timeline(block, v)
    for cid, (native, p0, r0) in enumerate(refs):
        fixture = sample(cid)
        key = f"G{args.size}-{rank}-{cid}"
        if args.te and not args.force:
            # Output bytes belong to a backend. Keep logical and placement checks.
            expected = {
                k: v for k, v in gold.get(key, {}).items() if k != 'output_sha256'
            }
            expected['logical_route_sha256'] = gold[f"G8-{rank}-{cid}"][
                'logical_route_sha256'
            ]
        elif args.force:
            expected = {'logical_route_sha256': digest(r0), 'prob_sha256': digest(p0)}
        elif args.size == 4 and key not in gold:
            # A new physical layout shares only the logical routes with VEP8.
            expected = {
                "logical_route_sha256": gold[f"G8-{rank}-{cid}"]["logical_route_sha256"]
            }
        else:
            expected = gold[key]

        def audit():
            y = block(fixture)
            probs, routes = canonical(*v.last_routes[:2], 256)
            physical, weights = v.last_routes[2:]
            assert torch.equal(probs, p0) and torch.equal(routes, r0)
            assert (routes.sum(1) == 6).all()
            index = v.layout.flatten().expand(routes.size(0), -1)
            assert torch.equal(
                torch.zeros_like(routes, dtype=torch.int32).scatter_add_(
                    1, index, physical.int()
                ),
                routes.int(),
            )
            assert torch.equal(
                torch.zeros_like(probs).scatter_add_(1, index, weights), probs
            )
            if args.size in (4, 8):
                # Independent rank mapping using the logical top-k from the native pass.
                token, expert = r0.nonzero(as_tuple=True)
                dest = token.remainder(64 // args.size) * args.size + (
                    expert // 4
                ).remainder(args.size)
                mask = physical.view(4096, 64, 256 // args.size)
                assert torch.equal(
                    mask.sum(2),
                    torch.zeros_like(mask.sum(2)).scatter_add_(
                        1, dest.view(4096, 6), torch.ones_like(dest.view(4096, 6))
                    ),
                )
            loads = physical.sum(0).reshape(64, -1).sum(1)
            dist.all_reduce(loads)
            assert int(loads.sum()) == 1572864
            x, b = y.double().flatten(), native.double().flatten()
            rel = float((x - b).norm() / b.norm())
            cos = float(torch.dot(x, b) / (x.norm() * b.norm()))
            hashes = {
                k + "_sha256": digest(t)
                for k, t in dict(
                    output=y,
                    logical_route=routes,
                    prob=probs,
                    attention=block.last_attention,
                    physical_route=physical,
                    physical_prob=weights,
                    static_layout=v.layout,
                ).items()
            }
            mismatch = [k for k in expected if hashes[k] != expected[k]]
            assert rel <= 0.01 and cos >= 0.999, (rank, cid, rel, cos)
            return dict(
                relative_l2=rel,
                cosine=cos,
                maxvio=int(loads.max()) / 24576 - 1,
                hashes=hashes,
                mismatch=mismatch,
            )

        before = audit()
        for _ in range(20):
            block(fixture)
        packs = v.transport.pack_count
        gathers = v.transport.gather_count
        pushes = v.transport.pushes
        wall = []
        for _ in range(100):
            dist.barrier()
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            t = time.perf_counter()
            start.record()
            block(fixture)
            end.record()
            end.synchronize()
            wall.append((time.perf_counter() - t) * 1000)
        assert v.transport.pushes - pushes == 100
        assert v.transport.gather_count - gathers == (
            0 if args.vep_source == "resident" else 100
        )
        assert v.transport.pack_count - packs == (
            100 if args.vep_source == "pack" else 0
        )
        after = audit()
        if args.events:
            rows = timeline.measure(fixture)
            if cid == 3:
                timeline.profile(fixture, out, rank)
            assert audit() == before
            after['timeline'] = before['timeline'] = rows
        assert after == before, (rank, cid, after, before)
        assert all(g.captures == 1 and g.replays >= 100 for g in block.segments)
        diag = v.workspace.diagnostics()
        diag["ce_source"] = v.transport.source_mode
        if args.te:
            assert diag["alignment"] == args.vep_expert_alignment
            assert diag["return_parts"] == args.vep_return_parts
        if args.te:
            assert (
                diag["te_grouped"]
                and diag["direct_mxfp8"] == args.direct_mxfp8
                and diag["valid_rows"] == args.valid_rows
            )
        else:
            assert (
                diag["native_fc1_mma"]
                and diag["native_fc2_mma"]
                and diag["tma_gather4"]
            )
        assert diag["aligned_weights"] == (not args.scalar)
        if args.boundary_dir is not None:
            args.boundary_dir.mkdir(parents=True, exist_ok=True)
            boundary_path = args.boundary_dir / f"boundary_{rank}_{cid}.pt"
            current = block.last_attention.detach().clone()
            if args.record_boundary:
                if not boundary_path.exists():
                    torch.save(current.cpu(), boundary_path)
            fixed = torch.load(boundary_path, map_location="cuda", weights_only=True)
            if args.record_boundary:
                assert torch.equal(
                    current, fixed
                ), "Reference attention changed between runs"
            after["attention_matches"] = torch.equal(current, fixed)
            after["attention_rel_l2"] = float(
                (current.float() - fixed.float()).norm() / fixed.float().norm()
            )
            for _ in range(20):
                block.target_only(fixture, fixed)
            isolated = []
            for _ in range(100):
                dist.barrier()
                torch.cuda.synchronize()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                t = time.perf_counter()
                start.record()
                isolated_output = block.target_only(fixture, fixed)
                end.record()
                end.synchronize()
                isolated.append((time.perf_counter() - t) * 1000)
            ids = canonical(*v.last_routes[:2], 256)[1]
            isolated_hashes = {
                k + "_sha256": digest(x)
                for k, x in dict(
                    output=isolated_output,
                    logical_route=ids,
                    physical_route=v.last_routes[2],
                    physical_prob=v.last_routes[3],
                    static_layout=v.layout,
                ).items()
            }
            after["isolated_mismatch"] = [
                k for k in expected if isolated_hashes[k] != expected[k]
            ]
            after["isolated_wall"] = isolated
        (out / f"rank{rank:03d}_c{cid}.json").write_text(
            json.dumps(dict(**after, wall=wall, diag=diag))
        )
        if rank == 0:
            print("COHORT", cid, after["maxvio"], flush=True)
    block.verify_source_parameters(state)
    v.close()
    dist.barrier()
    dist.destroy_process_group()


def main():
    with contextlib.ExitStack() as stack:
        run(stack)


if __name__ == "__main__":
    main()
