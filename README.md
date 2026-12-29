# boost

[Native owner-local advisory API and self-hosting](service/README.md) (input-dependent native inference; see qualification gates).

![boost](assets/social-card.png)

The gradient-boosting leaf/split primitive as one closed-form fold, on `apeiron::map::hashtrinity`.

This is the single home of the code that used to exist twice:

- `webfold-ai/modelfold` `src/boost/{mod,quant}.rs` (the `modelfold::boost` module), and
- `webfold-ai/autofold` `boostfold/` (the `boostfold` crate).

On their default branches `lib.rs` / `mod.rs` were byte-identical (git blob `06d31c34`); only `quant.rs`
differed, by the module path (`crate::boost::LeafStat` vs `crate::LeafStat`) and one citation comment. This
repository takes autofold's crate layout and renames the crate `boostfold` to `boost`.

## What is here

- `src/lib.rs` - histogram, split-find, `grow_tree`, `train_gbm`, multiclass, `FlatEnsemble`, serialisation.
- `src/quant.rs` - the Lloyd-codebook integer histogram (`QLeafStat`).
- `examples/` - tabarena, arena, clickbench, hybrid, timeit, abtree, gpu_infer_dump, lloyd_resource_bench.
- `gpu/` - CUDA and SPIR-V tree inference.

## What is not here yet

- No build or test has been run on this tree. The first gate runs through the build box
  (`cargo test -p boost`), one package, and judges the result against the same tests in autofold's `boostfold`.
- Consumers have not been switched. `autofold` must depend on `boost` instead of its `boostfold` member, and
  `modelfold` must drop `src/boost` and use `boost`. Each is its own PR in its own repository.
- The Lean statements `Song/Boost.lean` and `Song/BoostKernel.lean` stay in `webfold-ai/autofold` under
  `proofs/`; this crate cites them and does not copy them.
