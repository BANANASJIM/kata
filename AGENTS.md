# Working on Kata

**The goal is a character that looks good.** Judge the finished model by what you see. Every tool, method and measurement serves that goal.

Kata is an agent-native toolkit for game-quality anime characters. Its user is an agent. Start with `README.md`; `kata.spec()` and `kata.data()` give the API and the bundled data. Design docs live in a separate private docs repo.

## Start from intent

- Before research, design, implementation or review, identify what the user wants, why it matters and how they will judge it. Start with their latest words. Consult `design/intent.md` and `design/principles.md` in the docs repo for project context. Separate requirements from suggestions and your own assumptions.
- **Visual references always come first for character work.** Study the target and mature examples before choosing a method. Where a region is hidden, seek additional references and identify what you inferred and what remains unverified.
- Mature reference models live in the separate kata-assets library (`~/Dev/kata-assets`, data on the Game disk). Read it for analysis only; it is not a Kata resource. Each model has a normalized `.glb` described in its `FORMAT.md`, and its `AGENTS.md` sets the rules for adding models.
- **Check each reference against the question it needs to answer.** Identify what it can establish and where the comparison breaks down. For visual work, consider the specific region, style, body type, pose, clothing, camera and level of detail. Use only the aspects that transfer and seek a better reference for the rest.
- **Several shapes can fit a character. The underlying structure must be correct.** Check how bones meet at joints, where muscles attach and how tissues support the surface. A matching silhouette cannot excuse a structural error. Allow variation in proportions, volume and contours wherever the design leaves room.
- Compare renders side by side in matching views, first as a whole, then by region. Judge likeness to the character and naturalness in the intended style and pose separately. Accept minor imperfections that do not detract from the result at the intended viewing scale. Use measurements to explain visible differences. A better score alone never establishes a visual improvement.
- Judge changes against the user's intent. Previous code and outputs can be wrong. Resolve disagreements with suitable references and independent checks, and spend effort where it affects the result.
- For open-ended work, state your understanding up front. Resolve ambiguity that would change direction. When the goal is clear, proceed. Revisit it when feedback changes or local improvements stop helping the result.
- Use OpenPlan by default for substantial work. Use `openplan-auto` to choose only the skills you need, such as `openplan-align` before choosing a direction and `openplan-research` to compare options. Carry the goal through testing and review. Hand off evidence, decisions, proposals and open questions separately.

## Research from first principles

- For deep research, give independent subagents the goal, context, real constraints and success criteria. Leave the search open across fields. Treat examples as starting points and invite challenges to the current approach.
- Use web search for discovery, then fetch and read the original papers, documentation, source code and visual examples. Check the relevant version and assumptions.
- Try mature libraries and frameworks before writing custom kernels or solvers. Compare alternatives against the same goal, distinguish reported results from your own tests and identify the experiment most likely to change your recommendation.

## Code rules

- **English only**: code, comments, docs, commit messages and PR text. No AI attribution in commits or PRs.
- **Less code**: no defensive code, no fallbacks that cannot run, no speculative options. Delete code the current direction no longer needs.
- **Comments**: only when they carry weight, i.e. a why the code cannot show. No narration, no worked examples, no restated defaults that will drift.
- **Single responsibility**: one job per file and per function. Split a file when it grows several jobs.
- **No hardcoding**: thresholds, sizes, colors, paths, prompts and defaults come from one source (`assets/*.json`, config or data). Shared CPU/GPU constants are defined once.
- **DRY**: reuse the existing helper. If two copies exist, merge them into one home.
- **Don't reinvent**: use mature libraries, datasets and existing ops first. GPU work goes through mature libraries such as wgpu; don't hand-write what they already provide. Python-only models (e.g. Anny) are offline data sources, not library dependencies. If you write your own, say why the existing ones don't fit.
- **No character-specific code in the library.** Per-character scripts and data belong in the local data directory, never in this repo. Game assets and anything derived from them are never committed.

## The new core (`python/kata/`)

Kata is being rebuilt on one data model: values, assets, algorithms and steps. A character is a recipe of steps over slots, recomputed by one rule. New work goes here. The op API below it is `kata.legacy` and leaves theme by theme.

- **Orchestration is Python.** Rust and C++ do numeric work only, reached through `kata/kernels/`.
- **Orchestration knows no algorithm.** `recipe`, `evaluate`, `receipt`, `character` and `store` name no algorithm and no body part or domain.
- **An algorithm knows only values and parameters.** It is one function in `kata/algorithms/<theme>.py`, registered with `kata.algorithm.register`. It imports `kata.value` and `kata.kernels` only, never another algorithm file. Its spec is its signature and docstring: no contract file, no stub. To combine algorithms, write a shared recipe or leave it to the caller.
- **A kernel knows no Kata type.** Arrays and plain data in, the same out. One library per file in `kata/kernels/`.
- **A component imports only what `tests/architecture/test_architecture.py` allows.** Adding a component means adding it there.
- Rust the new core calls is exported from `crates/kata-py/src/kernel/` as `kernel_*` functions over `Part` and plain data, with no `Character`, op or recipe.

## Layout and layering (`kata.legacy`)

- Dependencies point down only: `kata-model`/`kata-gpu` → `kata-kernel`/`kata-lib`/`kata-view`/`kata-stark`/`kata-geodesic` → `kata-connections` → domain crates → `kata-ops` → `kata-py`.
- **An op lives in its domain**: `crates/kata-ops/src/domain/<name>/`, as a `run_*` handler beside the domain's `DOMAIN` list (`crate::Op::new(SPEC, run_x)`). `core/` holds only what several domains share.
- **A domain never references another domain.** Move shared pieces down into `core/` or a lower crate.
- **Python functions are generated from op contracts.** Don't hand-write kata-py wrappers. Don't build a parallel Python API outside the contract. Before adding a capability, ask whether an agent can do it well with a script and ordinary libraries. If so, leave it to the agent. Otherwise a reusable capability becomes an op. Design defaults become data or examples.
- Geometry data follows the attribute model in `assets/standard.json` (`attributes`: level and carry rule per column). Elements keep stable IDs across edits.

## Checks

- `pixi run check` must pass before anything merges: format, strict lints, types, stubs, tests, and the TOML, Markdown, JSON, workflow and spelling checks (`pixi run lint-extra`). The style report it prints is advisory. Read it and fix what applies to your change.
- `pixi run deny` (part of `check-static`) downloads the RustSec advisory database, so the checks need network.
- **Documentation-only changes are the one exception.** A change that touches only documentation text needs no `pixi run check`, only `pixi run lint-extra`, and the PR says so. Code, comments in code, config, stubs, schemas and tests still need it.
- **Land changes through a pull request.** `main` is protected and refuses direct pushes, admins included. Work on a branch in its own worktree, sync with `origin/main` and run the full `pixi run check` on that exact commit. Open a PR that says what changed, how it was checked and what was not.
- **Merge a PR only after the user has agreed to that merge.** You may then merge it yourself. One approval covers that PR only.
- The local `pixi run check` is the gate. CI runs the no-GPU checks (`pixi run check-static` and `pixi run test-fast`) once enabled on GitHub.
- Install the pre-commit hook once, from the main clone: `pixi run prek install`. It runs the fast format and lint checks on the files being committed; `pixi run check` stays the gate.
- Regenerate stubs with `pixi run stubs`, then `pixi run ruff check --fix python/kata/_kata.pyi`.
- In a worktree, run tests with `PYTEST_ADDOPTS=--basetemp=$PWD/.cache/pytest TMPDIR=$PWD/.cache/tmp` (create both directories first). `/tmp` is shared. Keep both on a filesystem with symbolic links (not NTFS or FAT): some tests make them.
- Never use `pkill -f`. Stop only processes you started, by PID.
