# Virtual EP training design for DSv4 Flash

Status: a two-block fixed-parameter backward replay is available in tools/virtual_ep.
The remainder describes the target training system. The frozen forward remains a
separate regression oracle. Optimizer integration and convergence are unverified.

## Implemented scheduling experiment

Use a dedicated EP64 stage with two successive blocks, 4096 valid tokens per rank,
top-6, a 49152-row guard for VEP8 (65536 for VEP16) and 256-row TE alignment. Execution groups have
8 or 16 contiguous ranks. A weight team contains ranks with the same position in
every execution group. The team-rank-major physical slot for logical expert e is
`4 * (e // (4 * V)) + e % 4`. Dispatch permutes the token dimension before
AllToAll and intra-group AllGather. The adjoint sums the six local edge gradients,
then uses ReduceScatter and inverse AllToAll. Probability gradients keep their
edge dimension until they reach the original router. Masked input is unsupported.

Each block owns registered packed rowwise and columnwise MXFP8 sources built
independently from the same checkpoint value. A shared arena stores one direction
at a time. The forward consumes rowwise bytes. The first reverse block fetches
columnwise bytes at backward entry. The next block waits at its first expert
consumer after dY dispatch. This assumes saved activations and no recomputation.
Use TE's per-projection FP32 overwrite destinations in one shared scratch region.
ReduceScatter sums each owner's four experts into temporary buffers and adds them
to the original home main_grad exactly once per projection. The final completion
event follows both additions. Wait for it before reading home gradients or reusing
scratch. All ranks issue both projections, even for zero local counts.

| Mode | FC2 start | FC1 and prefetch policy |
|---|---|---|
| s0 | after FC1 backward | wait for both reductions before dX, gather on demand |
| s1 | TE FC2 Wgrad callback | wait after FC1 reduction, gather on demand |
| s2 | TE FC2 Wgrad callback | asynchronous FC1, gather on demand after publication |
| s3 | TE FC2 Wgrad callback | asynchronous FC1, queue next reverse gather after publication |

In s3 a single reduction stream orders FC2 before FC1. The copy stream waits for
both the previous arena reader and gradient publication. This also orders the next
writer of scratch through the consumer's readiness event. Only the final block
needs a drain. An event wait at the first consumer measures residual waiting,
not bandwidth interference. Use s0 with identical placement and dY as the
scheduling oracle. Cross-backend comparisons also change reduction order,
the grouping of low-precision operands and potentially the second block's routes.
Do not use exact scheduling parity as a convergence claim.

## 1. Ownership and invariants

Start with EP64, ETP/TP/CP/PP=1, 256 experts, four home experts per rank, hidden
4096, intermediate 2048, top-6 and equal 4096-token inputs. Extend to multiple
microbatches, EP data parallelism and pipeline schedules separately. Reuse the
existing fixed placement. The only persistent parameters, master weights, optimizer
state and checkpoint entries are Megatron's original home parameters. Respect
distributed optimizer sharding within expert data parallelism (EDP).

Let V be 8 or 16, G = 64/V, h = 4 and r = g V + j.

* Execution group g contains consecutive ranks g V through g V + V - 1.
  Source token t goes to g = t mod G, preserving source rank and top-k slot.
* Weight team j contains ranks j + a V in increasing a, for 0 <= a < G.
  Expert e has owner rank floor(e/h), owner block a = floor(e/(h V)),
  local index i = e mod h and execution position j = floor(e/h) mod V.
* On rank g V + j the local slot is i when a = g. Otherwise it is
  h + h (a - 1[a > g]) + i. The gradient reduction offset is ALWAYS a h + i.
  A rank-local home-first layout must never be reduced as-is.
* Each valid (source, token, k-slot) executes once. Masked routes contribute zero.
  All group members, including zero-work members, execute matching collectives.
  Top-k indices stay in router order. Never reconstruct them by sorting expert IDs.

Example at V=8, j=0, team [0,8,16,24,32,40,48,56]. Experts 32..35 belong
to block 1. Rank 8 holds them in slots 0..3, rank 0 in slots 4..7 and rank 16
in slots 8..11. All three write gradient positions 4..7 in the reduction input.
The SUM for those positions goes to rank 8.

## 2. Integration surface

Add a training-only opt-in at MoELayer, with an explicit EP group and a
stage-owned buffer pool. Keep default MoELayer.forward, native router, shared
experts, mHC, residual, dropout, native auxiliary losses and expert bias update
semantics. Separate training entry points from FrozenVirtualEP and its no-grad
guards. Enable compact ordered routes through a training-aware router interface.
Do not reuse the frozen router flag. Verify padding, packed metadata and router
diagnostics on the training path. Make activation and weight launches explicit in
the hybrid attention/MoE caller. Record actual parameter readiness before prefetch.

Proposed interfaces (conceptual, no new persistent nn.Parameters):

    ticket = pool.prefetch(layer, version, phase, home_params, ready_event)
    payload = exchange.start_activation(x, invocation)
    p, ids = native_router(x, ...)
    routed_y = RoutedExperts.apply(x, p, ids, ticket, payload, invocation, *home_params)
    y = native_combine(routed_y, native_shared(x))

The speculative activation copy runs under explicit stream ownership, while x and p
remain differentiable inputs to the custom Function. An eager correctness path can
start activation inside forward. Return gradients for x, p and each home parameter.
Return None for IDs, opaque metadata and non-tensor handles. No dense physical map
is required on the timed path once the training oracle is established.

## 3. Forward and backward schedule

    Forward
    source x --pack/A2A--> seed --AG--> group x --> indexed experts
    router(x) --ordered headers/A2A + AG------------^
    home W --CE AllGather / team j------------------^
    source y <--inverse A2A-- seed <--RS SUM-- partial outputs

    Backward
    source dy --pack/A2A--> seed --AG--> group dy --> expert backward
    source dx <--inverse A2A-- seed <--RS SUM-- partial dx
    source dp <--inverse A2A-- seed <--RS SUM-- partial dp[t,k]
    home dW <--RS SUM / team j-- owner-major partial dW from every group

AG means AllGather and RS means ReduceScatter. The backward of the forward
output RS is AG. The backward of input AG is SUM RS. Invert both permutations
including source-to-seed packing, chunk offsets and extraction of the local input.
Use BF16 activation gradients first and FP32 for route gradients. Start with
separate dp and dx streams or ordered collectives, then benchmark a packed form.
Avoid quantizing dp to fit an activation buffer. Use dedicated communicators or
a deterministic collective order across all ranks. Never branch on local load.

For the measured post-probability path let z_e = W2_e a_e, a_e = f(W1_e x).
Each selected edge gets

    dz_e = p_e dy
    dp_e = dot(dy, z_e)
    dW2_e += outer(dz_e, a_e)
    da_e = transpose(W2_e) dz_e
    du_e = J_f(u_e)^T da_e
    dW1_e += outer(du_e, x)
    dx_partial += transpose(W1_e) du_e

Accumulate dot products in FP32. Use unweighted z, even for zero probability.
The current FC2 stores weighted BF16 values. Retain unweighted output in the
first reference implementation or recompute it. Never divide by p. The separate
pre-probability recipe computes b = p a before FC2, db = W2^T dy,
dp = dot(db,a), da = p db and dW2 += outer(dy,b). It has different rounding
and quantization points. Gate unsupported recipes until individually validated.

Match the native clamped SwiGLU derivative, including clamp boundary convention,
gate/up interleaving, activation offset and BF16 rounding. For training MXFP8
use the same TE recipe for each fprop, dgrad and wgrad operand. Model rowwise
and columnwise representations independently. Transposing row-quantized bytes
does not implement columnwise quantization. Start with native BF16 operations and
an independent eager oracle, then validate native TE grouped MXFP8 before
introducing indexed backward kernels. For distributed weight gathers, obtain
the required orientation at the home owner using the native quantizer and master
source. Include scale tensors and layout metadata. Fail closed on incompatible
layouts or precision instead of silently changing precision.

Save only invocation-owned source x, ordered IDs/probabilities, masks, version,
layout and metadata needed to reproduce intermediates. Prefer save_for_backward
for tensors. Regather group x and weights on backward when their leases expired.
Optional retention of group activations trades memory for communication.
Recompute expert internals without rerunning router side effects. Native autograd
adds the dx paths through router, shared and routed experts. Keep native router
auxiliary losses and bias statistics on the logical population, once per actual
forward. Recompute must not double-update counts, amax history or RNG.

## 4. Replica gradient reduction and Megatron DDP

For each projection produce a contiguous [G,4,...] buffer in team owner order.
Zero all rows before use, including empty slots. Write the home contribution into
its owner block exactly once, along with all remote contributions. Use NCCL SUM
ReduceScatter on the team, no division by G. Home rank receives four gradients.
The copy-engine-only AllGather communicator is not the reduction backend.
Use a normal NCCL team with explicit CUDA event dependencies. Do not accumulate
a second local home gradient after reduction.

    for projection_or_tile in deterministic_order:
        partial = zeroed_owner_major_buffer()
        indexed_wgrad(..., out=partial, logical_slot_to_owner=permutation)
        team_stream.wait_event(wgrad_done)
        reduce_scatter_tensor(home_tmp, partial, op=SUM, group=team)
        grad_consumer.wait_event(team_done)
        publish_once(home_tmp)

Initial mode: one reduction per layer, projection and microbatch. Use ordinary
autograd home gradients of the appropriate parameter dtype and let unmodified
Megatron DDP hooks add into main_grad once. Include every home parameter as an
explicit autograd input even for empty experts. Begin with overlap_grad_reduce
and gradient accumulation fusion off. If FP32 fidelity is required beyond the
parameter-dtype cast, compare against an FP32 oracle and implement the fused
native main_grad path separately. Do not mix return-based and direct accumulation.

Optimized mode: ReduceScatter SUM into a temporary FP32 owner buffer, add to
the correct main_grad slice, fence its consumer stream and use Megatron's fused
gradient-ready contract exactly once. Under overlap_grad_reduce, satisfy the DDP
hook's grad presence and grad_added_to_main_grad rules and ensure completion
before register_grad_ready. Test zero_out_wgrad, no_sync, first/last microbatch,
gradient-buffer reuse and graph replay individually. Disable unsupported combinations
explicitly. A callback at finalize_model_grads alone can be too late.

EDP synchronizes the reduced home gradients using Megatron's existing scaling.
Keep the native loss scaler, per-token normalization, accumulation, clipping,
overflow handling, global grad norm and optimizer once per logical weight.
Do not add replica contributions to grad norm before ownership is restored.
For flat EP64 on 64 GPUs, EDP=1 does not test cross-replica EDP synchronization.
Validate EDP>1 with two physical EP groups.

## 5. Dynamic weights and lifetime

Use separate identities for a weight version and its consumer.

    weight_key = (model_chunk, layer, update_epoch, binding_generation,
                  layout_version, quantization_recipe, orientation)
    use_key = (iteration, attempt, microbatch, virtual_stage, layer, call_id,
               forward_or_recompute_or_backward)

    FREE -> FILLING -> READY -> IN_USE -> RETIRING -> FREE

A source-ready event follows optimizer writes, any distributed-optimizer
parameter gather and current data/scale publication. Enqueue CE pack and team
AllGather only after that event. Record a completion event. A consumer waits
on completion and checks the key, arena generation and geometry. Every reading
stream records a last-use event. A later writer waits on all of them. The
backward weight lifetime ends after the last dgrad or recompute read, independent
of the lifetime of activation and gradient buffers. Prevent optimizer writes
while a source upload can still read home data. On storage rebind refresh pointer
tables and invalidate captured bindings. Never alias graph outputs or mutable
scratch across outstanding microbatches.

All microbatches in an ordinary accumulation window use the same epoch. Reuse
a materialized weight only with a valid matching lease on every team rank.
Start with unconditional team collectives, since unilateral cache hits deadlock.
Backward reacquires the forward version or fails if no longer available.
With a bounded pool, prefetch layer L-1 during backward L and layer L during
its preceding attention. Start with one slot for correctness, two for overlap.
Prioritize the current consumer and guarantee schedule progress before lookahead.

Order at the update boundary:

1. Finish the required VEP reductions, native EDP sync and model gradient finalization.
2. Run native unscale, nonfinite checks, clipping and optimizer. Respect the
   global update decision. On a true skipped update retain the weight epoch,
   discard in-flight tickets and stale gradient buffers, and change attempt ID.
   If a partial update is possible, invalidate and restore consistent state first.
3. On successful update increment the logical epoch. Mark each layer usable
   only after its own gather and MXFP8 data plus scales are ready. No global
   synchronization is needed on the steady-state path.
4. Save only native state and required version metadata. On load or rebind
   invalidate all transient arenas and graphs, then reconstruct from home weights.
   For weight-stashing pipeline schedules require genuine versioned snapshots
   or reject overlapping updates until implemented.

## 6. Capacity and performance bounds

One expert has 3 x 4096 x 2048 parameters. One rowwise MXFP8 representation
with one scale byte per 32 parameters is 24.75 MiB. A BF16 gradient is 48 MiB
and an FP32 gradient is 96 MiB. All figures below are per rank per active layer.

| Quantity | VEP16 | VEP8 |
|---|---:|---:|
| Weight team size | 4 | 8 |
| Local slots including homes | 16 | 32 |
| Rowwise replica-only weights | 297 MiB | 693 MiB |
| Full weight receive arena | 396 MiB | 792 MiB |
| Full owner-major FP32 gradient input | 1536 MiB | 3072 MiB |
| Home FP32 gradient output | 384 MiB | 384 MiB |
| Ring SUM RS one-way payload per rank | 1152 MiB | 2688 MiB |

The registered transport also packs a 99 MiB home source arena. A second weight
orientation, double buffering, activations, communication scratch and optimizer
states are additional. Ring payload is a model, not measured NVLink traffic.
A full FP32 gradient reduction transfers about 3.88 times the bytes of one
rowwise weight gather at either size. This is a training risk even with perfect
forward overlap. Do not allocate the full gradient input for every layer.
Split FC2 and FC1 first, then tile within a projection. For a tile of B parameter
elements per expert, one FP32 input buffer costs 4 G h B bytes. Keep tiles
identical on all ranks. Two buffers can overlap producer and reducer, but
tiling does not reduce total bytes. Benchmark native BF16 reduction as a separate
numerical experiment. Delaying team reduction until the last microbatch requires
retained per-layer partial sums and a new DDP readiness contract.

## 7. Delivery and validation plan

| Stage | Scope | Acceptance |
|---|---|---|
| T0 | CPU oracle, BF16 eager, no graphs, TP/CP/PP=1 | All-to-all inverse, all owner positions, empty experts, repeated hot expert, masks, zero probabilities, clamp edges, full input/router/weight gradients against a nonreplicated reference |
| T1 | Single real DSv4 block with team RS and ordinary autograd | Compare unscaled dx, dp, router weights, both expert projections, shared expert, mHC, gradient norms and one optimizer update under identical loss and seed |
| T2 | Multi-layer accumulation, pool reuse and optimizer integration | Accumulation 1/4/8, changing samples and unique version tags, deliberately poisoned arenas, delayed sender and consumer, overflow skip, save/reload and rebind with fresh data and scale verification |
| T3 | Native MXFP8 training | Same-recipe oracle for dgrad and wgrad, orientation and scale changes, optimizer-state and multi-step drift, forward hash regression on the frozen benchmark |
| T4 | Overlap, tiled RS, fused accumulation, CUDA graphs | Validate each change independently, vary replay inputs, prove no early bucket readiness or delayed writes into reused storage |
| T5 | Full stack | Validate hash-routed layers, auxiliary losses, MTP, mHC/CSA, PP/virtual PP, EDP>1, recomputation and distributed optimizer in gated combinations, then train and resume on real ordered data |

Use fixed-order small FP64/FP32 references and finite differences away from
top-k and clamp boundaries. Check each owner gradient, including norms near
zero with absolute error. Calibrate BF16/MXFP8 acceptance on repeated native
runs and an independent matched-recipe baseline before promotion. The frozen
forward 1% threshold is not a backward or convergence criterion.

Report source hashes, loss and token normalization, per-step P50/P95, tokens/s/GPU,
peak allocated/reserved memory, effective AllGather and RS bandwidth, dgrad,
wgrad, dp return time, exposed waits before expert execution and bucket readiness,
optimizer stalls and post-update loss. Measure steady state without profiling,
then use traces to attribute exposed waits. Compare native, VEP16 and VEP8 under
equal global tokens and matched precision on all four skew cohorts. Separate
training-step throughput from frozen layer replay. Do not infer convergence
from identical initial routes or single-step agreement.

### Implemented frozen subset

FrozenVepPool implements one stage-owned serial receive and scratch slot.
It fences reuse after forward reads and is never a backward weight cache.
Training must additionally preserve per-invocation plans and versioned
weights, reacquire the corresponding weights for dgrad and keep replica
gradients alive through reduction. The omission of direct forward-only
gradient buffers does not apply to training. See README.md for the replay
contract and the storage that stays private.

### Optional fast arm

Use the same canonical mapping with a stable, padded-row-to-edge lookup. There
is no contended scatter to a single sentinel for invalid edges. A dedicated
activation stream can start the known VEP data movement ahead of the router.
The compute stream joins it before header exchange. Reuse a BF16 staging tensor
only for temporaries whose consumers are ordered on this stream. The narrower
VEP8 workspace has a 43008-row guard. A cohort beyond this limit must use a
larger validated budget. No tokens may be dropped. For a single microbatch
with zero initial home gradients, reduce directly into contiguous home slices
to save a publication pass. This overwrite mode cannot accumulate gradients.

### Restoring frozen forward scheduling in the fast replay

Keep the 256-row training alignment, deterministic TE operation fuser, home
mapping, CE staging, replica reduction order and checkpoint unchanged. The
following changes are cumulative and selectable per run.

1. Weighted return. The deterministic fuser uses unit activation scales. Its
   FC2 output is retained unscaled for backward. In forward, look up only valid
   rows through the inverse map, multiply in FP32, round each contribution to
   BF16, sum in fixed top-k order in FP32, then round to BF16. Reuse the
   exchange workspace once expansion has consumed the gathered activations.
   The adjoint gathers upstream gradients, multiplies each by its probability
   and computes the FP32 dot with its unscaled FC2 row. No division is needed
   for zero probabilities. Invalid edges contribute zero to both derivatives.
   The dot uses a different reduction tree from eager PyTorch.
2. Independent header exchange. Start a packed activation AllToAll and
   execution-group AllGather before routing. Separate communicators and a
   high-priority stream carry probabilities and logical IDs after the router.
   Schedule shared experts on the compute stream. Wait for headers before
   ordering and for activations before expansion. Save per-call maps and
   probabilities for backward. Do not retain views of overwritten staging
   buffers. The dispatch marker now includes shared expert compute. Compare
   router-to-GEMM as a whole across these variants.
3. Optional MXFP8 transport. Use the frozen packer and indexed dequantizing
   permute. A row occupies 4224 bytes including scales, versus 8192 in BF16.
   The TE training fuser still builds its operand layouts. Backward uses a
   straight-through approximation and Wgrad sees reconstructed inputs.
   Treat this as a separate numerical experiment.

Training uses deterministic attention and retains forward inputs for backward.
Measure the gap to frozen replay by phase, keeping these costs explicit.
Native direct training MXFP8 layouts, valid-row SwiGLU and reduced alignment
require independent forward and gradient validation before enabling them.

The default optimized VJP writes valid FP32 row products and sums the last
dimension with PyTorch to match the reference gradient reduction. The temporary
is 672 MiB at 43008 rows by 4096 elements and is needed only for backward.
The optional fused Triton dot avoids this temporary. Its different reduction
tree can perturb upstream MXFP8 training gradients even with identical outputs.
Keep the fused dot opt-in. Never infer gradient equality from route equality.

### Recorded parity check

Lyris job 4224161 used 64 GB200 GPUs with VEP8 and four layer-21 cohorts.
The matched BF16 overlap arm reduced average forward time from 16.999 to
16.128 ms per block and instrumented forward plus VJP wall time from 34.085
to 31.581 ms. Routes, outputs, dX and all home expert gradient hashes matched.
Router gradient samples matched. Matched MXFP8 transport reached 16.065 ms
forward but expert gradients differed (maximum sampled relative L2 7.72e-7).
These numbers describe a two-instance replay without an optimizer step.

### Direct grouped expert replay

This is an explicit single-microbatch DSv4 MXFP8 path. It uses the same
BF16 exchange, ownership and rowwise/columnwise weight slot protocol as
the matched overlap run. Never use this custom VJP with a general optimizer
or DDP. It writes to isolated, overwrite-only replica gradient buffers.
The direct projections use TE grouped tensor storage with device-resident
prefix offsets. They use TN for forward, NN for dgrad and NT for wgrad.
FC2 publishes its Wgrad as soon as NT completes. FC1 then differentiates
the gate and projection before the normal dispatch adjoint publishes FC1.
Keep the original probability reduction for bitwise tests.

The native gate variant saves both grouped operands. The fused gate variant
computes swizzled E4M3 rows only inside the aligned prefix. It preserves
the preactivation to reconstruct the columnwise Wgrad input with the TE
gate. Clear rows after the aligned prefix before any full-capacity activation
or gate derivative. Row maps mask all invalid return and input-gradient
reads. The 128-row trials apply only to the explicit grouped GEMM path.
Keep the 256-row operation-fuser contract unchanged.

The alternative dispatch builds per-expert tile histograms and exclusive
prefixes. Within each tile the inclusive scan fixes edge order so that
columnwise quantization sees the same token neighbors as stable sorting.
The scatter emits row, inverse and probability maps together. Overflow
is a device error. BF16 expansion can also emit rowwise MXFP8 data with
swizzled scales in one pass. Keep the original BF16 rows for columnwise
quantization. The extra stream waits for each producer and rejoins before
returning to the caller. The late schedule runs both column conversions
after FC2 during weighted reduction and return traffic.

### Persistent buffers and reverse scheduling

Allocate per-block BF16 input, FC1 preactivation and unscaled FC2 result
outside the captured step. Share rowwise E4M3 and swizzled scale scratch
between projections and blocks. The producer and both GEMMs are ordered
on the compute stream. Reuse the send and seed buffers after both input
collectives have completed. Unpack each block into its own output buffer.

With reverse preparation, issue columnwise quantization on an independent
stream from the return adjoint. It reads the original BF16 activations and
preactivation. Join it before the first grouped Wgrad. This shortens forward
but may contend with dY exchange and columnwise weight fetch. With deferred
tail clearing, only the valid-row SwiGLU and indexed reductions run before
backward. Clear unused FC1 rows before invoking the full-capacity TE gate.
This requires device-resident aligned splits and masked invalid edge loads.
No global determinism setting is changed.

### Validation of the direct forward

On Lyris jobs 4224360 and 4224486, trim reduced mean router-end to block-end
time from 3.302 to 2.343 ms. Frozen job 4212109 measured 2.296 ms.
The matched first block alone measured 2.329 ms. Across four inputs and 64
ranks each, all first-block padded row counts matched the frozen replay.
The second block uses a local rotation of FC2. Full route, output, input
gradient and expert gradient hashes matched the training overlap reference
in all four cohorts. Sampled router gradient relative L2 was zero.
Peak allocated memory increased from 13.60 to 15.65 GiB. Forward plus
VJP wall time decreased from 31.534 to 30.703 ms per block. Pool and trim
were within 0.006 ms of each other in wall time. Treat small differences
as provisional pending repeated same-allocation comparisons.

### Gradient exchange comparison in the two-block replay

The owner-major FC1 and FC2 destinations stay FP32. Keep the two Wgrad
destinations distinct, since FC2 communication can run during FC1 compute.
Both projections and both layers serialize on the stage RS stream and share a
receive allocation sized for FC1. The final completion event follows the local
sum. The next reverse fetch waits for this event in fasts3, ordering reuse of
both the send and receive windows. Close registered communicators after draining
GPU work and before releasing their tensors.

| Backend | Team operation | Local work | Additional persistent bytes at VEP8 |
|---|---|---|---:|
| rs | NCCL ReduceScatter | none | 0 |
| nvls | ReduceScatter with NVLS requested during team initialization | none | 0 |
| egtp | Megatron AllToAll helper | FP32 sum and copy | 2 GiB |
| ce | Registered zero-CTA AllToAll request | FP32 sum to owner | 2 GiB |
| ce-bounded | Same exchange | FP32 persistent Triton reduction | 2 GiB |
| ce-bf16 | Registered BF16 AllToAll request | convert FP32 input and sum into FP32 | 2 GiB |

The first two CE arms register a single contiguous 3 GiB FC1/FC2 Wgrad
allocation in place of the original scratch. BF16 keeps the Wgrad scratch
and adds two 1 GiB wire buffers. Count actual allocator peaks separately.
The bounded launch limits CTA count without assigning SM affinity. NVLS
and CE requests need profiler confirmation. Inspect the FP32 reduction
kernels separately from BF16 activation reductions and route collectives.
A BF16 wire experiment changes numerics and needs independent training
validation. The owner SUM does not apply any averaging.

For force balance, reuse two rank-local RandomSTE draws on every iteration
and neutralize the expert bias. Keep the router straight-through derivative.
Use a new reference directory for each routing regime. Compare route, dY,
output and dX hashes, active-expert norms, and sampled dW and router errors.
Require exact eager and graph replay agreement within each variant.

In the Force Balance comparison on Lyris job 4238692, start the NVLS
process with NCCL_NVLS_ENABLE=2 to allow discovery before team creation.
All other runs inherited NCCL_NVLS_ENABLE=0. The weight team requests
NVLS during eager initialization. Verify actual selection using NCCL_DEBUG
and the TUNING subsystem. The diagnostic run showed NVLS SIMPLE at
134217728 and 268435456 output bytes, despite a generic RING_LL kernel
name. Treat the process-wide discovery difference as part of the G1 recipe.

Default RS measured 30.394 ms/block. Native local FP32 sum with registered
CE AllToAll measured 29.312 and 29.369 ms in independent launches with
2 GiB additional persistent memory. Keep RS as the general default until
validation extends beyond fixed-weight force-balanced replay. The 16-CTA
setting is a stress case. Use 256 for a faster bounded comparison.

The CPU Triton interpreter truncates FP32 to BF16. The direct SwiGLU test
selects the same software nearest-even helper as the weighted reduction
before MXFP8 quantization. CUDA uses the native conversion by default.
