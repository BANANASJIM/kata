# Checking and landing a change

Read [architecture.md](architecture.md) before writing code. Style and the rules for agents are in [AGENTS.md](../AGENTS.md). [README.md](../README.md) explains how to build. Everyone who takes part follows the [code of conduct](../CODE_OF_CONDUCT.md).

## What done means

- **It serves its purpose.** For anything visible, compare renders with a suitable reference from the same camera. A better number or a passing test does not show that a character looks better.
- **The code is in its one home**, and the copies it replaces are gone.
- **What describes it changed with it**: callers, tests, examples and docstrings, and `docs/` if a layer, rule or check changed.
- **The full check passed** on the exact commit to be merged.
- **What was not checked is written down.**

## Checks

`pixi run check` is the gate: format, strict lints, types, stubs, tests, and the checks of other file types. `pixi.toml` defines every task.

| You changed | Also do |
| --- | --- |
| A native signature | Update `python/kata/_kata.pyi`, then run `pixi run develop` and `pixi run stubtest` |
| A public function, or the signature or docstring of an algorithm | Run `pixi run generate-skill` and commit `.agents/skills/kata/SKILL.md`, which it writes. Do not edit that file by hand. |
| Added a public function, or cannot find one | Add how one would ask for it to `tests/core/tool_asks.json`, then word the first line of its docstring so that `kata.spec(search=...)` finds it. If `absent` in `assets/search_words.json` says that Kata does not do it, take that out. Only if two words really mean the same, add them to `assets/search_words.json`. |
| The README, a page in `docs/`, a skill or a docstring | Run `pixi run site`. The documentation site is made from these, and a link that leads nowhere fails. `pixi run site-serve` shows it. |
| Only documentation text | Run `pixi run lint-extra` instead of the full check, and say so in the pull request. Comments in code, config, stubs, schemas and tests still need the full check. |

- The full check needs a GPU or a software Vulkan driver, and network access for the advisory database. `pixi run check-static` and `pixi run test-fast` need no GPU. Passing those two, on your machine or anywhere else, does not replace the full check.
- GitHub Actions runs those two on every pull request and on `main`. Wait for it to pass. It leaves out the GPU, solver, external-tool and Rust unit tests, which only the full check runs.
- If only documentation changed (`*.md`, `docs/`, `tools/site/`, templates), GitHub compiles nothing and runs no tests: only the format checks and the build of the site. Python in the README or in a skill is then not run either, so run it yourself if you changed it.
- The style report at the end is advisory. Read it and fix what applies to your change.
- A test goes in the folder under `tests/` named after the component it tests. Mark special needs with a marker from `pyproject.toml`. Build small meshes in the test. Game assets, and anything derived from them, are never committed.
- In a worktree, run tests with `PYTEST_ADDOPTS=--basetemp=$PWD/.cache/pytest TMPDIR=$PWD/.cache/tmp`, and create both directories first. `/tmp` is shared. Keep both on a filesystem with symbolic links (not NTFS or FAT), because some tests make them.
- `pixi run prek install`, once in the main clone, runs the fast format and lint checks on every commit.

## Pull requests

- `main` changes only through a pull request, for maintainers too. Without write access, fork the repository first and open the pull request from your fork. Work on a branch, in a worktree of its own if you have several.
- Sync with `origin/main` and run the full check on that commit. Two changes that each passed can still break together.
- Fill in `.github/pull_request_template.md`: what changed and why, a diagram and before/after pictures where they help, how it was checked and what was not. It also asks for an independent review, by someone who did not write the change.
- Write commits and pull requests in English, without AI attribution.
- A maintainer approves each merge.
