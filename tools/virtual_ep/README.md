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
