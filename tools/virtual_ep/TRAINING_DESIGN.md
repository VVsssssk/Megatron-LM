# Virtual EP training design for DSv4 Flash

Status: proposal for dev 44774e549. The verified implementation in this tree is a frozen
single-block forward. None of the backward, optimizer or throughput claims below are
measurements. Keep the frozen path as a regression oracle.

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
