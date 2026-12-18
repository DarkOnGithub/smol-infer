# AGENTS.md

## Project goal

`smol-infer` is a learning project for understanding how LLM inference works. It is not intended to be production-ready. Keep the inference path readable and correct for supported workloads, and take performance seriously. Avoid needless allocations, copies, and CPU–GPU synchronization in hot paths. Use a focused benchmark when a performance tradeoff is unclear.

Prefer direct implementations over speculative abstractions, fallback paths, and defensive checks for states callers cannot produce. Don't add production hardening or verify rare edge cases unless they're requested or matter to a supported workload or core invariant.

## Codebase knowledge

Read and use the `codebase-knowledge` skill when investigating architecture, documenting a subsystem, or changing behavior that affects existing architectural notes. Start with the knowledge index if one exists, read only the relevant notes, and verify current behavior against the source. When mapping a subsystem or syncing affected notes, capture durable contracts, invariants, and design decisions rather than duplicating the implementation. Follow the skill's `docs/index.md` convention if there is no existing documentation structure.

## Comments and docstrings

Follow the existing style: short docstrings for purpose and tensor layout (for example, `gated_delta_rule`), and fuller docstrings where callers need to understand shape, dtype, device, ownership, or performance constraints (for example, `scatter_paged` and `gather_paged`). Add an inline comment when a local invariant, algorithm step, or performance choice would otherwise be hard to understand. Explain why it matters; don't restate the code.

## Tests

Run the focused checks for the behavior you change. Add or update tests when they protect a meaningful contract, cover a supported behavior change, or reproduce a regression. Prefer small, deterministic tests against observable behavior. Don't add tests just to cover wiring, implementation details, or unlikely inputs outside the supported scope.
