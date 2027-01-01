# Working on Kata

**The goal is a character that looks good.** Judge the finished model by what you see. Every tool, method and measurement serves that goal.

Kata is an agent-native toolkit for game-quality anime characters. Its user is an agent.

## Read first

| To | Read |
| --- | --- |
| Use Kata | [README.md](README.md). `kata.spec(search="...")` finds a tool by what you want to do, `kata.spec()` lists all of them by module. |
| Understand what it is for and what it leaves out | [docs/overview.md](docs/overview.md) |
| Look up a term or the recompute rule | [docs/data-model.md](docs/data-model.md) |
| **Write or move any code** | [docs/architecture.md](docs/architecture.md): layers, where new code goes, rules that must hold |
| Check, commit, or open an issue or a pull request | [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) |

Each fact has one home. Link to it instead of repeating it, and update it in the same change as the code.

## Start from intent

- Before research, design, implementation or review, identify what the user wants, why it matters and how they will judge it. Start with their latest words. Separate requirements from suggestions and your own assumptions.
- **Visual references always come first for character work.** Study the target and mature examples before choosing a method. Where a region is hidden, seek additional references and identify what you inferred and what remains unverified.
- **Check each reference against the question it needs to answer.** Identify what it can establish and where the comparison breaks down. For visual work, consider the specific region, style, body type, pose, clothing, camera and level of detail. Use only the aspects that transfer and seek a better reference for the rest.
- **Several shapes can fit a character. The underlying structure must be correct.** Check how bones meet at joints, where muscles attach and how tissues support the surface. A matching silhouette cannot excuse a structural error. Allow variation in proportions, volume and contours wherever the design leaves room.
- Compare renders side by side in matching views, first as a whole, then by region. Judge likeness to the character and naturalness in the intended style and pose separately. Accept minor imperfections that do not detract from the result at the intended viewing scale. Use measurements to explain visible differences. A better score alone never establishes a visual improvement.
- Judge changes against the user's intent. Previous code and outputs can be wrong. Resolve disagreements with suitable references and independent checks, and spend effort where it affects the result.
- For open-ended work, state your understanding up front. Resolve ambiguity that would change direction. When the goal is clear, proceed. Revisit it when feedback changes or local improvements stop helping the result.
- Hand off evidence, decisions, proposals and open questions separately.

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
- **Don't reinvent**: use mature libraries, datasets and existing algorithms first. GPU work goes through mature libraries such as wgpu; don't hand-write what they already provide. Python-only models (e.g. Anny) are offline data sources, not library dependencies. If you write your own, say why the existing ones don't fit.
- **No character-specific code in the library.** Per-character scripts and data belong in your own project, never in this repo. The base models in [`library/`](library/README.md) are the only recipes here that follow a character.
- **Nothing of a game is committed**: no models, textures, points or weights. You may measure a game model, and commit curves that are drawn on our own mesh.

## Working safely

- **Merge a pull request only after the user has agreed to that merge.** You may then merge it yourself. One approval covers that pull request only.
- Never use `pkill -f`. Stop only processes you started, by PID.
