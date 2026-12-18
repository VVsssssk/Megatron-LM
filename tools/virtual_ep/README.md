# Frozen virtual EP on main

The optional DSv4 replay path uses EP64, TP/ETP/CP/PP 1, four home experts per
rank, one chunk of 4096 real tokens, top-6, and native MXFP8 on SM100. The model
and its parameter bindings must remain fixed. This is a single-layer forward
experiment. It does not implement backward, optimizer updates or training
checkpoint conversion.

After eager warmup, install FrozenVirtualEP on the native MoELayer with the
explicit EP group, under no_grad on the owning stream. Call begin before
attention, after_attention after enqueueing attention, then run the native
target layer exactly once. Close the owner collectively before teardown.
Use a dedicated model instance and fixed input shapes. Outputs alias replay
storage. The replay
uses main's native static CSA specification and supports the recorded CP=1
fixture. It accepts the dev singleton group only for a singleton context
and rejects a nonempty CP partition route.

Token t goes to group t mod (64 / V). Each group contains V consecutive ranks.
Logical expert e executes at local position (e // 4) mod V. Every rank keeps
its four original experts followed by replicas in ascending owner order.
Teams at equal positions use a registered NCCL zero-CTA AllGather on a
dedicated stream. The ready event follows the previous consumer. The current
consumer waits before indexed execution. There is no weight-result cache.

The seed exchange and group AllGather of activations start before routing.
The real router produces the header and a physical mapping for auditing.
FC1 uses TMA gather4, the fused gated activation is requantized, and FC2
uses indexed row reduction. Weights and scales must satisfy 16-byte and
4-byte alignment for VEC. Group ReduceScatter and inverse AllToAll return
partial results. The native shared expert and mHC wrapper remain in use.

Launch tools/virtual_ep/replay.py with torch.distributed.run (16 x 4 GPUs),
the original trusted state and sample directory via --fixtures, a fresh
--output directory and --gold containing the historical tensor SHA256 maps
keyed by G{size}-{rank}-{cohort}. Use --size 4 or --size 8 with --launch post, or --size 16
--launch input. The optional --scalar switch disables the alignment hint.
Configure the same deterministic TE environment as the source experiment.

Compare native routes and probabilities exactly, output relative L2 <= 0.01
and cosine >= 0.999. Check the separate historical mismatch list per rank
before claiming bitwise equivalence. Collect 100 synchronized calls after
20 warmups, take the maximum rank time for each call, then the median and
95th order statistic per cohort. Repeat in reverse order.

The adapter requests compact int64 top-k IDs and paired probabilities from
the native router only while attached. A bool mask preserves membership but
loses top-k order. Reconstructing the order by expert ID changes finite-precision
partial sums. Check full block output hashes as well as canonical routes.

To compile the SM100 kernels offline with Triton, run
`python tools/virtual_ep/compile_sm100.py --output /tmp/vep8/compile.json --virtual-ep 8 --tma-gather --aligned-buffers --aligned-weights`.
Use a separate output directory for size 16.

## Cross-branch comparison

For a paired run, pass `--boundary-dir DIR --record-boundary` on the reference
and `--boundary-dir DIR` on the candidate. Use a fresh directory for each
model and allocation. Each rank must see its own files on subsequent launches.
The reference verifies existing tensors on repeat runs. Both runs time the
native full block first, then separately replay the same saved post-attention
inputs with weight movement enabled. The isolated window includes mHC, router,
expert execution, shared expert and exposed transfers. It cannot be subtracted
from the full block time to infer attention duration because overlap changes.
Compare `attention_matches`, `mismatch` and `isolated_mismatch` separately.
The isolated measurement never supplies an input to the full-block measurement.

## VEP4 and VEP8 on SM100

Aligned VEP4 or VEP8 with 4096 source tokens uses four warps per GEMM CTA. The
persistent FC1 grid launches one CTA per SM and FC2 launches two. For the
standard noninterleaved GLU layout, both projections read complete tiles from
the gathered weight arena using Tensor Memory Accelerator (TMA) descriptors.
The FC2 descriptor also loads the intermediate activations. Only live rows
enter the output reduction. The descriptor and slot metadata are static.
Every invocation still refreshes the arena on the CE stream and waits for
completion before reading it. Home weights use the local slice of that same
gather, so the transfer completion event also covers those reads.

Pass `--untuned-indexed` to compare with the previous aligned indirect loads and
eight warps. The scalar and VEP16 paths keep their original settings. Use
`--tuned-indexed --virtual-ep 8 --tma-gather --aligned-buffers --aligned-weights`
with compile_sm100.py to check the TMA and native block-scaled instructions.

VEP4 uses 16 teams of four execution ranks, with 60 remote experts and four
homes per rank. The transfer communicator connects 16 owners at equal group
positions. The static weight and scale footprint of the extra experts is
60 × 24.75 MiB per rank. For an initial VEP4 run with a VEP8-only reference,
use the same source model and fixtures. The tool compares the logical route
hash, verifies the independent token-to-rank mapping, checks native
probabilities and output tolerances and records the VEP4 hashes. Supply
G4 entries on subsequent runs to also enforce physical and output hashes.

## Frozen VEP4 grouped-GEMM comparison

Run the same four trusted block-20 fixtures, EP64 world and gold file for each
arm. Use distinct output directories. Leave the default indexed path enabled
for the control. Add these flags to the existing replay command with
`--size 4 --launch post`.

| Additional flags | Expert path |
| --- | --- |
| none | Original routes and indexed FC1/FC2 |
| `--te` | Original routes, permute into TE GroupedMLP |
| `--te --fuse-scale` | TE with probability scaling in the inverse permutation |
| `--force-balance --m0` | Forced native HybridEP, no scheduler or replicas |
| `--force-balance` | Forced indexed VEP4 |
| `--force-balance --te` | Forced TE VEP4 |
| `--force-balance --te --fuse-scale` | Forced TE with fused output scaling |

Keep original attention, mHC, shared experts, top-6, token striping and CE
weight refresh. VEP4 TE builds a frozen grouped MLP with 64 weight slots.
Each parameter aliases the existing rowwise data and scales. The benchmark
checks these pointers on warmup and after measurement. Source MXFP8 rows
are gathered and decoded into contiguous BF16 segments, then TE quantizes
the operands for native MXFP8 GEMMs. The layout uses 256-row alignment and
a checked 40,960-row budget for the measured fixtures. This is a workload
limit. Other inputs may exceed it. The device asserts on overflow.
The optional weighted reduction preserves the post-FC2 FP32 multiplication,
BF16 rounding, top-k order and FP32 local sum. It only applies to frozen
deterministic execution. The default TE grouped layer retains its original
probability scaling and gradients.

For paired forced runs, replay four rank-specific draws from Megatron
RandomSTE with neutral expert bias. Reuse the identical logits in the graph,
including during reference generation. Random sampling itself is outside the
timed call. The router still computes the gate, scores, top-k and probabilities.
M0 uses a 1.125x receive budget and checks all four inputs against a 5x native
reference before benchmarking. Forced samples can still have nonzero MaxVio.

Add `--events` only to separate diagnostic runs. CUDA events in the captured
graphs measure 30 calls per input on every rank. PyTorch profiler captures
three extra calls on ranks 0, 1, 21 and 53 on the fourth input. The bridge
from attention end to the expert start includes the TE permutation. The
expert interval covers indexed FC1 and FC2 or the entire TE expert module.
The tail includes inverse permutation, return traffic and residual work.
In the fused variant the tail also includes scaling. Use runs without probes
for forward wall time. Verify per-rank route, probability and attention hashes
across arms and check numerical agreement with the native reference.

### Direct MXFP8 inputs for frozen VEP4

Use the existing DSv4 Flash replay with `--size 4 --launch post --te --fuse-scale`
as the reference. Add the following flags incrementally on SM100.

* P0 adds `--direct-mxfp8`. The permutation writes the incoming 4096 E4M3
  bytes and 128 E8M0 scale bytes per token directly to TE grouped storage.
  It swizzles scales for the GEMM and writes zero data with unit scales
  for padding. FC1 uses TE's lower-level grouped GEMM to avoid expanding
  to BF16 and quantizing again. The activation and FC2 use the TE tail.
* P1 adds `--direct-mxfp8 --valid-rows`. Both permutation and the fused
  clamped SwiGLU / FC2 input quantizer stop at the last device offset.
  Round the activation through BF16 before MXFP8 block quantization.
  FC2 consumes the packed data and swizzled scales directly. Graph grids
  and buffer capacity remain fixed. The active prefix includes the 256-row
  alignment of each expert. Unused storage beyond it may contain stale
  values and must never be included in the GEMM splits or reduction.

These flags target the frozen 64-local-expert graph with hidden width 4096
and expert width 2048. They rely on TE grouped tensor storage and grouped
GEMM interfaces. They do not implement backward, modify CE weight transfers
or change the router, placement or receive capacity. Run
`pytest -q tests/unit_tests/transformer/moe/test_virtual_ep_direct.py` on
SM100 for permutation, scale layout, sentinel and clamped activation checks.
Use a paired replay with the same inputs and compare output hashes to the
reference above, in addition to checking the native numerical tolerances.

### VEP4 CE replay experiments

Start from the frozen TE path with `--size 4 --launch post --te --fuse-scale
--direct-mxfp8 --valid-rows`. Keep the layout, top-k, token rotation, row
capacity and reference checks fixed. Defaults retain the original schedule.

* `--vep-expert-alignment 256|128|64` rounds each expert's logical GEMM
  rows. For 64, retain 128-row storage boundaries for MXFP8 scales and
  pass explicit offsets to both GEMMs. Compare real, aligned and storage
  rows separately. A smaller split need not imply a faster kernel.
* `--vep-source pack|static|arena|resident` selects the home weight source.
  Pack copies the 99 MiB home payload on each invocation. Static packs once.
  Arena additionally binds the live TE rowwise tensors to the registered
  source until close, retaining the original tensors for restoration.
  Both still gather on every invocation. Resident gathers only on first
  use and estimates the cost of removing repeated transfers. This control
  holds a single layer in memory. None of these paths tracks weight updates.
* `--vep-return-parts 1|2|4` leaves both GEMMs intact. Slice the token rows
  within every source and seed, then overlap weighted reduction, group
  ReduceScatter and the global return AllToAll on separate streams. Wait for
  all slices before consuming the result. Split returns require one input
  chunk and do not support capture of the entire return collective graph.

Run `tests/unit_tests/transformer/moe/test_virtual_ep_pipeline.py` with CUDA
or TRITON_INTERPRET=1. Check native L2 and cosine, per-rank hashes, capacity
and replay counts on all four fixtures. Compare Force Balance separately.
Use separate `--events` runs for stream intervals. Timings across streams
can overlap and must not be summed to estimate layer time.

The CE communicator IDs are exchanged once during initialization on the
existing EP group. Each of the first VEP ranks contributes the ID for its
own position. All ranks must enter setup in the same order. This avoids
recreating a temporary local-synchronization process group when replaying
multiple configurations, and adds no collective to the measured forward.

### Serial cross-layer reuse (frozen forward only)

Create one explicit pool per stage, EP group, device, stream and fixed layout.
Each owner retains its own home weights, CE source registration, communication
state, route buffers, output and CUDA graphs. All owners must enter setup,
forward and collective close in the same order across EP ranks.

```python
from megatron.core.transformer.moe.virtual_ep_allgather_transport import FrozenVepPool

pool = FrozenVepPool()
with torch.no_grad():
    for block in blocks:
        block.install(pg, size, "post", True, te=True, fuse_scale=True,
                      direct_mxfp8=True, valid_rows=True, alignment=128,
                      source_mode="arena", return_parts=1, pool=pool)
    # Run the warmed blocks serially on the setup stream.
    for block in reversed(blocks):
        block.vep.close()
```

The pool shares the registered CE receive tensor and six large working
tensors (permuted FC1 input and scales, FC1 output, FC2 input and scales,
FC2 output). The weight stream waits on the preceding layer's last compute
read. The next layer cannot acquire a busy slot. Call close only after all
forwards complete. Keep graph objects alive through their last replay and
drop owners and graph references after close to free aliased storage.
Use independent pools for concurrent forwards. Resident mode is incompatible
with sharing. Arena sources remain layer-local and the original bindings
are kept for restoration. Overlap across layers beyond the single slot,
outer graph capture, backward and optimizer updates are unsupported.

The bounded TE replay allocates its index storage for 40960 rows from the
start. Exceeding this budget remains an error. The direct valid-row frozen
path uses forward-only grouped GEMM calls without provisioning replica
main_grad. Native parameter and other TE paths retain their original gradient
requirements. VEP8 uses 32 local experts and VEP4 uses 64. The terminal
offset and both grouped tensor descriptors use the actual expert count.

## Two-block VJP replay

The opt-in training probe lives in `train_replay.py` and `vep_backward.py`. Run it as a script
with the same 64-rank torchrun, vendor PYTHONPATH and trusted block-20 fixtures as the
DSv4 frozen replay. Use a fresh output directory for each mode.

```bash
torchrun "${distributed_args[@]}" tools/virtual_ep/train_replay.py \
    --fixtures "$FIXTURES" --output "$RUN/$MODE" --mode "$MODE" \
    --reference-dir "$RUN/moon-samples"
```

Use `moon` first to create reference samples, then `s0` and `s3`. Omit the reference
argument to run without cross-backend sampling. Keep the audit directory unique to a
fixture, recipe and seed. A shared directory also works when rank-to-host mapping changes.
Rank files contain per-trial two-block wall time divided by two in ms. Compute the max
across all 64 ranks for each trial before taking the median. Eager phase markers are
relative to the start of the pair in ms. A graph prefix requests full-pair capture
and exact replay checks. Use the v16 suffix for 16-way execution groups.

This is a fixed-weight, single-microbatch benchmark with native attention, mHC,
logical routing and TE expert differentiation. The two instances use different
FC2 weights to exercise slot lifetime. The second is a local cyclic permutation
of the first, not an independently restored next checkpoint layer. dY is seeded
per rank and cohort. No optimizer, distributed gradient hooks, parameter update,
recomputation or pipeline interleaving is supported. It must run on isolated modules.
See TRAINING_DESIGN.md for the reduction order and test boundaries.

For the single-microbatch fast arm use `fasts3` or `graphfasts3`. This changes
activation scheduling, workspace size and home publication together. The normal
arm supports additive publication. The fast arm requires zero initial gradients
and never accumulates multiple microbatches. Both require fixed parameters.

Use `--graph-events` with a graph mode to profile phase boundaries with external
CUDA events. This adds graph nodes. Compare uninstrumented wall time separately.
In the fast arm a Triton kernel writes the two maps from stable sorted slots
in one pass. Padded entries remain invalid. Tests can run with the Triton
interpreter for layout, placement and adjoint checks.

### Forward parity with frozen VEP

Use `train_replay.py --mode graphfasts3 --forward-path reference` with
`--reference-dir <new-shared-directory> --write-reference` on a single
64-rank cohort sweep. Then reuse that directory without the write flag for
`weighted`, `overlap` and optionally `mxfp8`. Keep the checkpoint, routing
inputs, dY seed and graph event settings identical. Reference samples include
outputs, input gradients, home gradients and router gradients. Compare route
and tensor hashes separately. A small strided sample error cannot guarantee
equality of full tensors. Use unique reference directories for separate runs.

The weighted path reuses the frozen combine kernel with a probability VJP.
Overlap additionally separates header and BF16 activation collectives.
MXFP8 is a lossy wire experiment. It dequantizes before training TE and
uses a straight-through activation derivative. Do not use it as an exact
training reference. The default forward path remains reference.

Use `--mode graphfasts3 --forward-path overlap --match-prob-sum` for
the BF16 parity candidate. The matched reduction is the default for optimized
paths. Use `--no-match-prob-sum` only for the faster dot-product ablation.
It changes the FP32 sum order and can change upstream BF16 gradients.

### Direct expert forward experiments

Use the same `--mode graphfasts3 --graph-events --match-prob-sum` settings
for all comparisons. Write a fresh `--reference-dir` with `--forward-path
overlap --write-reference` and read it without the write flag in the other runs.
Choose the following paths with `--forward-path`. They keep the BF16 wire,
fixed home mapping, stable top-k order and per-edge BF16 rounding.

| Path | Change |
| --- | --- |
| direct | Explicit TE grouped projections, native gate and manual replica VJP |
| fused | Direct with valid-row SwiGLU and rowwise FC2 quantization |
| compact | Fused with 128-row splits |
| stable | Fused with stable histogram dispatch |
| inline | Stable with direct input packing and concurrent columnwise preparation |
| inline128 | Inline with 128-row splits |
| late | Inline128 with column preparation during the return exchange |
| static | Late with persistent activation, row and projection buffers |
| reverse | Static with column preparation during the reverse dY exchange |
| pool | Reverse with return staging reuse and direct unpack |
| trim | Pool with inactive FC1 tail initialization deferred until reverse |

All paths are experimental two-block replays. Do not reuse persistent layer
buffers across multiple outstanding invocations of a layer. Timings exclude
the optimizer and do not measure full-model training. The frozen reference
has no activation retention or Wgrad work.

### Gradient backend ablation

For the two-block replay use `--mode graphfasts3 --forward-path trim
--match-prob-sum --graph-events --force-balance --grad-backend rs`.
Write a fresh reference with `--reference-dir PATH --write-reference`.
Keep that directory and omit the write flag for `nvls`, `egtp`, `ce`,
`ce-bounded` and `ce-bf16`. Use `--grad-blocks 16` to set persistent
reduction grid size for `ce-bounded`. Force balance selects fixture zero
and replays two fixed random routing draws. The default sweep still uses
four real routing cohorts. The BF16 wire changes gradient precision.
See TRAINING_DESIGN.md for stream lifetimes and memory accounting.

Pass `--profile-dir DIR` for a separate post-timing rank-zero replay.
Run `perf-analyze report --torch-trace FILE.json.gz --format html --output FILE.html`.
Count CE transfers in the GPU memcpy events, which the default communication
score does not include. Keep timings from the unprofiled trials.
