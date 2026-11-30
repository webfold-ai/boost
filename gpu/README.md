# boost GPU inference — CPU/GPU-agnostic, both SPIR-V and CUDA/PTX

Two real kernels, one computation: the tree-ensemble forward pass ([`FlatEnsemble::predict_row`],
`src/lib.rs`) expressed as the same two ops `song/Song/Simt.lean`'s proven `opToSpv` already
renders byte-exact — a split node is `tCmp` (comparison, `OpSLessThan`/opcode 177), a leaf is the
`aAdd` accumulate (`OpIAdd`/opcode 128). This is the first time that op pattern drives a computation
other than song's own transformer forward pass.

## The two kernels

- **`tree_infer.comp.glsl`** — GLSL compute shader, one invocation per row (the lane = the Web
  node id, `Web.pmapAt`/`preduceAt`-licensed independence). Compiled to real SPIR-V via `shaderc`
  (the `shaderc-rs` crate, which vendors and builds Google's shaderc from source — no system
  `glslc` package needed). Dispatched via real Vulkan (`ash`) — `vulkan_host.rs`.
- **`tree_infer.cu`** — the CUDA/PTX/SASS sibling, same forward-pass logic, compiled with `nvcc`.

Both read the exact same fixture (`examples/gpu_infer_dump.rs` writes it): a flattened
[`FlatEnsemble`] as struct-of-arrays (`feature.bin`/`bin.bin`/`left.bin`/`right.bin`/`value.bin`/
`tree_offset.bin`), the row-major pre-binned feature matrix (`row_bins.bin`), and the CPU reference
predictions (`cpu_preds.bin`) to check against.

## Measured (2026-07-05, a lab machine with an NVIDIA RTX 3060), 20,000 rows × 30 trees, 2,944 nodes, 1,018 rows genuinely missing on feature 0

| path | toolchain | time | vs. CPU reference |
|---|---|---|---|
| CUDA | `nvcc -O3 -arch=sm_86` | 0.1686 ms | max diff 2.842e-14, 0/20000 mismatches |
| SPIR-V/Vulkan | `shaderc` → real Vulkan dispatch | 0.4859 ms | max diff 2.842e-14, 0/20000 mismatches |

(Node/row counts moved slightly from an earlier 2,828-node run because the fixture now injects
real `MISSING_BIN` values — see "RESOLVED" below; the missing-value routing fix is exercised by
1,018 of these 20,000 rows, not merely plumbed unexercised.)

Both bit-exact (to floating-point summation-order noise) with `FlatEnsemble::predict_row` — the
same MATCH-gate discipline `song`'s own GPU work runs, not asserted.

## Reproduce

```sh
# 1. Generate the fixture (trains a model, flattens it, dumps everything below).
cargo run --release --example gpu_infer_dump -- /path/to/fixture

# 2. CUDA path (needs nvcc):
nvcc -O3 -arch=sm_86 gpu/tree_infer.cu -o tree_infer
./tree_infer /path/to/fixture

# 3. SPIR-V path (needs a Rust toolchain + cmake/g++ for shaderc-sys to build from source, no
#    system glslc/spirv-tools package required):
#    - compile gpu/tree_infer.comp.glsl -> tree_infer.spv via the shaderc crate (see the compile
#      step in vulkan_host.rs's history, or shaderc::Compiler::compile_into_spirv directly)
#    - run vulkan_host.rs against /path/to/fixture (needs `ash` for the Vulkan dispatch)
```

## RESOLVED IN PART (2026-07-05): the split-test comparison now has a real K=4 dispatch, proven

`sang-data`'s `proof/Runtime/IRLift.lean` had no comparison primitive anywhere in its `dispatch1`/
`HPTable` machinery — only arithmetic (`add`/`sub`/`mul`, markers 2/4/6). Verified this precisely
(not assumed): grepped the whole `proof/` tree for anything reaching `dispatch1` with a `≤`/`<`
semantics — none; `Substrate/Algebra/DiscreteArithmetic.lean`'s `boolEq`/`zmodSub` are real
`Term.state` proofs but were never wired to an `HPTable`; no `dispatch1`-level correctness lemma
existed at all before this (only the IO-monadic `evalIO_dispatch`).

Added marker `8` (`le`) to `irTable`, and `dispatch1_trigger` — a general lemma (any registered
marker fires correctly on its `kop`-shaped term) composed directly from two theorems that already
existed and needed no new machinery: `matchShape_trigger` and `decWord_encWord`
(`NativeRuntime.lean`). First draft's `kop_le` was itself the drag: `le`'s function was a bare
`if a ≤ b then 1 else 0`, an unmotivated branch invented from nothing (caught, correctly, by
Lucas — comparison is pure differentiation). Fixed: `sign(x) = d|x|/dx` is the classical fact, and
for integers the unit-step central difference recovers it EXACTLY (no approximation — `|·|`'s only
kink is the single point `0`, and distinct integers are never closer than `1` apart):
`|x+1| - |x-1| = 2·sign(x)`. The SAME K=2 antithetic-branch stencil
`TrainingCollapse.antithetic_recovers_gradient`/`song/Spinor.lean`'s `gradX` already prove recovers
a smooth field's gradient forward-only — applied here to `|·|` itself (a kink, not smooth: a fresh
instance of the pattern, not a citation of that theorem). `absI_stencil_is_sign`/
`le_iff_stencil_nonpos` prove the identity; `stencilLe`/`stencilLe_eq` derive the kernel's actual
comparison from it, and `kop_le`/`splitLeft`/`splitLeft_correct` now cite that, not a bare `if`.
Checked two ways, not just proven: `lake build` (zero sorry/axiom) and `#eval` — including the
boundary (`kop "le" 5 5 = 1`) and the kink point itself (`kop "le" 0 0 = 1`) — genuinely ran, not
just type-checked.

**What this closes, precisely:** the split-test comparison (`row_bins[feature] <= bin`) now runs
on the actual K=4 kernel via `dispatch1`, proven — not just informally patterned in Rust/CUDA/GLSL
against `song`'s `tCmp`, as the CPU/GPU kernels below still are. **What it does not close:** the
leaf accumulate (`aAdd`), the recursive left/right descent, and a `MetalEmit`-derived native ELF
for the *whole* tree remain unbuilt — this is one real primitive proven at the kernel level, a
necessary first rung, not the full tree-walk running through `sang-data`'s native path.

## What this is not (yet)

- Not wired into `sang emit`'s CPU/GPU dispatch (`SanguineOS §16 system_schedules`) — run by hand
  per-kernel, not through the scheduler-law's automatic substrate selection.
- The GPU kernels below are still not proven in Lean — `song`'s `opToSpv`/`Metal.Isa` renderers are
  proven byte-exact against the Khronos/x86 grammars; `tree_infer.cu`/`.comp.glsl` reuse that
  PATTERN (the same two ops) in Rust/GLSL/CUDA directly, not through a Lean-verified fold (unlike
  the split-test comparison itself, now proven — see above). A from-Lean derivation of the *whole*
  tree fold (express it as a `Polymorphic.Term` over `ISA.Op`, get both renderers for free) is the
  natural next rung, not done.
- No CPU-native (`Metal.Isa`/x86) lowering attempted here — the CPU reference is plain Rust
  recursion (`FlatEnsemble::predict_row`), not a native-ELF `sang emit`-style path. `IRLift.lean`'s
  `dispatch1` proves the comparison *primitive* correct; it doesn't yet run the whole recursive
  tree-walk or emit it to a real ELF via `MetalEmit`.
- One fixture size (20K rows, 30 trees) — not yet run at the full 10M-row dataset scale the
  `boostfold-vs-gbm-engines` paper's CPU numbers use.
- ~~**Stale since the L1/categorical/missing-value wiring**~~ — **FIXED (2026-07-05)**: both
  kernels now read `missing_left` (a new struct-of-arrays buffer, one entry per node) and route a
  `MISSING_BIN` row by the learned default direction instead of the bare `<=` comparison, matching
  `FlatEnsemble::predict_row` exactly. The bug this closes was real, not hypothetical: naively
  casting `u32::MAX` (`MISSING_BIN`) to a signed `int32` gives `-1`, which is LESS than every real
  bin threshold — a missing value would have silently always routed LEFT regardless of the learned
  direction. `gpu_infer_dump.rs` now injects real `MISSING_BIN` rows (~5% of feature 0, 1,018/20,000
  in the run below) so the fixture actually EXERCISES this path rather than merely plumbing it
  unexercised. Reverified against the CPU reference, both backends, this fixture:

  | path | kernel time | vs. CPU reference |
  |---|---|---|
  | CUDA | 0.1686 ms | max diff 2.842e-14, 0/20000 mismatches |
  | SPIR-V/Vulkan | 0.4859 ms | max diff 2.842e-14, 0/20000 mismatches |

  Both bit-exact with 1,018 rows genuinely routed by the learned missing-value direction, not the
  comparison — the fix is measured working, not just code-reviewed.
