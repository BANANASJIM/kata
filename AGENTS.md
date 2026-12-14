# Working on Kata

Kata is an agent-native toolkit for game-quality anime characters. Its user is an agent. Read `README.md` for the API. Design docs live in a separate private docs repo.

## Code rules

- **English only**: code, comments, docs, commit messages and PR text. No AI attribution in commits or PRs.
- **Less code**: no defensive code, no fallbacks that cannot run, no speculative options. Delete code the current direction no longer needs.
- **Comments**: only when they carry weight, i.e. a why the code cannot show. No narration, no worked examples, no restated defaults that will drift.
- **Single responsibility**: one job per file and per function. Split a file when it grows several jobs.
- **No hardcoding**: thresholds, sizes, colors, paths, prompts and defaults come from one source (`assets/*.json`, config or data). Shared CPU/GPU constants are defined once.
- **DRY**: reuse the existing helper. If two copies exist, merge them into one home.
- **No character-specific code in the library.** Per-character scripts and data belong in the local data directory, never in this repo. Game assets and anything derived from them are never committed.

## Layout and layering

- Dependencies point down only: `kata-model` → `kata-kernel`/`kata-lib`/`kata-view` → domain crates → `kata-ops` → `kata-py`/`kata-cli`.
- **An op lives in its domain**: `crates/kata-ops/src/domain/<name>/`, as a `run_*` handler beside the domain's `DOMAIN` list (`crate::Op::new(SPEC, run_x)`). `core/` holds only what several domains share.
- **A domain never references another domain.** Move shared pieces down into `core/` or a lower crate.
- **Python functions are generated from op contracts.** Don't hand-write kata-py wrappers. Don't build a parallel Python API outside the contract. A reusable capability becomes an op. Design defaults become data or examples.
- Geometry data follows the attribute model in `assets/standard.json` (`attributes`: level and carry rule per column). Elements keep stable IDs across edits.

## Checks

- `pixi run check` must pass before anything merges: format, strict lints, types, stubs and tests. The style report it prints is advisory. Read it and fix what applies to your change.
- Regenerate stubs with `pixi run stubs`, then `pixi run ruff check --fix python/kata/_kata.pyi`.
- In a worktree, run tests with `PYTEST_ADDOPTS=--basetemp=$PWD/.cache/pytest TMPDIR=$PWD/.cache/tmp` (create both directories first). `/tmp` is shared.
- Never use `pkill -f`. Stop only processes you started, by PID.
