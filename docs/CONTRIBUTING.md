# Checking and landing a change

Read [architecture.md](architecture.md) before writing code. Style and the rules for agents are in [AGENTS.md](../AGENTS.md). [README.md](../README.md) explains how to build. Everyone who takes part follows the [code of conduct](../CODE_OF_CONDUCT.md).

## What done means

- **It serves its purpose.** For anything visible, compare renders with a suitable reference from the same camera. A better number or a passing test does not show that a character looks better.
- **The code is in its one home**, and the copies it replaces are gone.
- **What describes it changed with it**: callers, tests, examples and docstrings, and `docs/` if a layer, rule or check changed.
- **The checks for the change passed** on the exact commit to be merged.
- **What was not checked is written down.**

## Checks

| When | What runs |
| --- | --- |
| Before the merge, on a machine of your own | `pixi run check-changed`: every static check, and the tests that the change can affect, with those for the GPU and the solver |
| On the pull request, on GitHub | The same without the GPU, solver, external-tool and Rust unit tests |
| On `main`, on GitHub | Every fast test, for each commit that changes more than documentation |
| On `main` and `windows`, on GitHub | Kata built on Windows, and the tests of the core there. It is not required. A pull request runs it only if it changes what differs between systems. |
| On `main`, on a machine of your own | `pixi run check`, the full check, after a merge or after a few of them |

`pixi.toml` defines every task. [tools/dev/affected_tests.py](../tools/dev/affected_tests.py) picks the tests by following imports, and for a page or a tool those that name it. For Rust, build files, data, and the parts of `kata` that everything uses, it picks all of them.

**If the full check fails on `main`**, fix it or revert the change that broke it before anything else is merged.

| You changed | Also do |
| --- | --- |
| A native signature | Update `python/kata/_kata.pyi`, then run `pixi run develop` and `pixi run stubtest` |
| A public function, or the signature or docstring of an algorithm | Run `pixi run generate-skill` and commit `.agents/skills/kata/SKILL.md`, which it writes. Do not edit that file by hand. |
| Added a public function, or cannot find one | Add how one would ask for it to `tests/core/tool_asks.json`, then word the first line of its docstring so that `kata.spec(search=...)` finds it. If `absent` in `assets/search_words.json` says that Kata does not do it, take that out. Only if two words really mean the same, add them to `assets/search_words.json`. |
| The README, a page in `docs/`, a skill or a docstring | Run `pixi run site`. The documentation site is made from these, and a link that leads nowhere fails. `pixi run site-serve` shows it. |
| Only documentation text | Run `pixi run lint-extra` instead of `check-changed`, and say so in the pull request. Tests run the Python in the README and read each `SKILL.md`: if you changed one of these, run `pixi run test-changed` too. Comments in code, config, stubs, schemas and tests count as code. |

- Both checks need a GPU or a software Vulkan driver, and network access for the advisory database. `pixi run check-static` and `pixi run test-fast` need no GPU. Tests run in as many processes as there are cores. Set `PYTEST_XDIST_AUTO_NUM_WORKERS` if that is too many.
- If only documentation changed (`*.md`, `docs/`, `tools/site/`, templates), GitHub compiles nothing and runs no tests: only the format checks and the build of the site. That leaves out the tests that read the README or a skill, so run `pixi run test-changed` yourself if you changed one of these.
- The style report at the end is advisory. Read it and fix what applies to your change.
- A test goes in the folder under `tests/` named after the component it tests. Mark special needs with a marker from `pyproject.toml`. Build small meshes in the test, or open one from `library/`. What may not come from a game is in [AGENTS.md](../AGENTS.md#code-rules).
- In a worktree, run tests with `PYTEST_ADDOPTS=--basetemp=$PWD/.cache/pytest TMPDIR=$PWD/.cache/tmp`, and create both directories first. `/tmp` is shared. Keep both on a filesystem with symbolic links (not NTFS or FAT), because some tests make them.
- `pixi run prek install`, once in the main clone, runs the fast format and lint checks on every commit.

## Pull requests

- `main` changes only through a pull request, for maintainers too. Without write access, fork the repository first and open the pull request from your fork. Work on a branch, in a worktree of its own if you have several.
- Sync with `origin/main` and run `pixi run check-changed` on that commit. Two changes that each passed can still break together.
- Write the description after [the template](../.github/pull_request_template.md), for someone who has not seen the code. [#463](https://github.com/BANANASJIM/kata/pull/463) is an example. Every section stays:
  - **What changed and why**, not a list of commits, and the issue it belongs to.
  - **Pictures**: before and after from the same camera for anything one can see, the result of one real call for a tool.
  - **Diagram**: mermaid, if data flow, structure or who calls what changed.
  - **Checks**: what was not checked as well.
  - **Review**, by someone who did not write the change.
- Where a picture or a diagram has nothing to show, write `None:` and the reason. The `Description` job fails if a section is empty.
- Do not commit these pictures. In the browser, drag them into the description. On the command line, put them beside the body file, name them in it and let a recent `gh` upload them. Renders and screenshots are fine, models and textures from games are not.

  ```sh
  python tools/dev/pr_body.py body.md  # the same check as on GitHub
  gh pr create --title "..." --body-file body.md --attach before.png --attach after.png  # body.md has ![...](before.png)
  ```

- Write commits and pull requests in English, without AI attribution.
- A maintainer approves each merge.

## Issues

- The title says what is wrong or what is wanted, in plain words, without a prefix: "subd_fit mixes the front and the back of a thin ear".
- Use the sections of the forms, on the command line too. A bug has **What happens**, **Picture**, **Smallest script** and **Done when**. A proposal has **What happens**, **Why it matters**, **Proposal** and **Done when**, which lists what one can check. [#413](https://github.com/BANANASJIM/kata/issues/413) and [#370](https://github.com/BANANASJIM/kata/issues/370) are good examples. `gh issue create` takes `--attach` as well.
- Maintainers give each issue a type (`bug`, `enhancement`, `maintenance` or `documentation`), an `area:` and a `size:`. `needs decision` means: agree on the direction before starting. `paused`: wanted, but not now. `help wanted`: free to take.
- A pull request that finishes an issue says `Closes #123`. One that does a part says `Part of #123`. After the merge, tick that part in the issue and leave a comment on what is left.
