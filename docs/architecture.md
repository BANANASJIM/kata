# How the code is divided

Read this before writing code here. It says what each part does, which part may import which, where new code goes and which rules must hold. [data-model.md](data-model.md) explains the terms.

The exact lists live in tests: `ALLOWED` in `tests/architecture/test_architecture.py` for Python imports, `LAYERS` and `ADAPTER_ALLOWLIST` in `tests/architecture/test_crate_layers.py` for crates and external libraries. If this page and a test disagree, the test is right and this page needs a fix.

## Layers

Imports point down. An arrow between two boxes means that some file in the first may import some file in the second. The public API may import all of them.

```mermaid
flowchart TB
  API["kata: the public API"] --> CH & INS & VW & ALG & IO
  CH["kata/core<br/>character, evaluate, receipt"] --> AL & REC & VAL & EV
  ALG["kata/algorithms"] --> AL & GEO & VAL & KER
  INS["kata/sheets/, kata/inspect.py"] --> VW & REC & EV & VAL & KER
  IO["kata/io"] --> REC & EV & VAL & KER
  VW["kata/view, kata/record.py"] --> EV & VAL & KER
  AL["kata/core<br/>algorithm, arguments, asset"] --> VAL
  REC["kata/core<br/>recipe, store"] --> VAL
  GEO["kata/geometry"] --> VAL & KER
  EV["kata/core<br/>events"]
  VAL["kata/core<br/>value, standard, packing, selection"]
  KER["kata/kernels"] --> PY["crates/kata-py"] --> RS["Rust crates and C++ solvers"]
```

Small modules that import no other part of Kata, such as errors, the material schema and `kata/system.py`, are left out.

| Place | Its one job |
| --- | --- |
| `kata/core/` | Values, assets, recipes, evaluation, receipts and the character. It calls no kernel. |
| `kata/algorithms/` | Steps, and queries: read-only functions that measure or look something up and are not part of a recipe. One file per theme. |
| `kata/geometry/` | What several algorithm files do to a `Geometry` with a kernel. |
| `kata/kernels/` | Numeric work on arrays and plain data. `native/` is the only caller of the Rust extension. |
| `kata/io/` | The native format (recipe and store), images, import and export. |
| `kata/view/`, `kata/inspect.py` | Pictures of values. Orbit cameras and visual comparison. |
| `kata/sheets/` | Several models from several views in one picture, with the step cache for what was drawn before. |
| `kata/search.py` | Finds tools for `kata.spec(search=...)` by their names, the first line of their docstrings and the passages below it. Words that mean the same, and what Kata leaves out, are in `assets/search_words.json`. |
| `kata/system.py`, `crates/kata-system` | All that knows the operating system: where the cache and temporary files go, how a program is started and stopped, what programs and libraries are called. One for Python, one for Rust. |
| `kata/record.py`, `board/` | Writing down what happens, and a separate viewer. They share only the files described in [the protocol](../protocol/README.md), and `board/` does not import Kata. |

Rust crates depend only on lower ones as well. From the bottom up:

1. `kata-system`, the operating system.
2. The data model, the GPU device, image codecs, and physics types that name no solver.
3. `kata-lib`, which wraps mature geometry and format libraries. Beside it are the renderer, and one crate for each outside solver: Stark, libuipc, geometry-central and Dem Bones.
4. `kata-kernel`: numeric algorithms shared by several domains, built on `kata-lib`.
5. Connections between surfaces, and simulation. Only `kata-simulate` chooses a soft-body solver.
6. Domain crates (anatomy, face, hair, garment, rig), `kata-annotate`, which finds the joints, parts and landmarks of a loaded model, export and recording. They do not depend on each other.
7. `kata-py`, which only exposes `kernel_*` functions and a few containers.

The `description` in each `Cargo.toml` says what that crate is for.

## Where new code goes

First look for what exists: `kata.spec(search="...")` for steps and queries, then `kata/kernels/`, `kata/geometry/` and the crates. Extend that code before writing a second version of it.

| You are adding | Put it in |
| --- | --- |
| A step or a read-only query | One function in `kata/algorithms/<theme>.py`, with `@register` or `@query` and a runnable docstring example. Its first line says what one would want it for, in the words of someone who does not know it, and an ask in `tests/core/tool_asks.json` finds it. |
| A combination of existing steps | A shared recipe or the caller's Python, not an algorithm that calls another |
| A helper that one algorithm file uses | That file |
| A helper that several algorithm files use | The home named in the docstring of `python/kata/geometry/__init__.py` |
| A geometry column, or a change to how one behaves under edits | `python/kata/core/attributes.json` |
| A mesh edit | A step as above that carries columns by that table, plus an entry in `EDITS` of `tests/algorithms/test_attribute_table.py` |
| A mature Python library | One adapter in `kata/kernels/`, listed in `test_kernel_import_owners` |
| A mature Rust or C++ library | `kata-lib` or an adapter crate, listed in `ADAPTER_ALLOWLIST` |
| Numeric Rust code | The lowest crate whose job covers it. Code that two domain crates need goes below both. |
| A native function | A `kernel_*` binding in `crates/kata-py/src/kernel/`, its signature in `python/kata/_kata.pyi`, and a wrapper in `kata/kernels/native/` |
| Anything that differs between Linux, Windows and macOS, starts a program, or finds a folder of the user or the system | `kata/system.py` or `crates/kata-system`. Use a mature library for it there, before a branch for each system. |
| A threshold, size, color or default | The data file that owns it, under `assets/` or beside its component |
| A look for one body part, such as an eye or hair | A shader or a material, not a branch in `kata/view/` or `kata-view` |
| A component or crate | Its folder, plus an entry in `ALLOWED` or `LAYERS` |
| A base model that everyone starts from | A recipe in [`library/`](../library/README.md), with the assets it is rebuilt from and no drafts. The skills use it, and no code in `python/` or `crates/` does. Other presets go to [kata-presets](https://github.com/BANANASJIM/kata-presets). |
| Something for one character | Outside this repository |
| How to make a part after a reference | A skill in `.agents/skills/<name>/`: a `SKILL.md` that begins with an example, and its `scripts/`. The example needs no files and runs in `tests/integration/test_skills.py`. Add the scripts folder to mypy and pytest in `pyproject.toml`. What two skills share goes to `.agents/skills/kata/`. |

An algorithm takes values as inputs. Everything else it depends on is a parameter that can be written as JSON, including thresholds, random seeds and the backend. Its spec is read from its signature and docstring, so do not describe it a second time elsewhere.

Declare scalar limits in the signature with `Annotated[float, Range(gt=0)]` or the aliases in [core/arguments.py](../python/kata/core/arguments.py). Use `Literal` for choices. Registered steps and queries check these arguments and expose their ranges and options through `kata.spec(id)["parameters"]`. A checked float must be finite, and an int requires an integer type. NumPy scalars work like their Python equivalents. Booleans are distinct from numbers. Keep checks that depend on geometry or relationships between arguments in the algorithm.

A single `Range` applies to every number in a parameter, including sequence items and mapping values. For example, `Annotated[float | Sequence[float], Range(gt=0)]` takes one positive number or a sequence of them. A string `Literal` alternative such as `"auto"` remains a choice. Registration rejects unsupported placements (including variadic parameters), conflicting bounds and invalid defaults. Other `Annotated` metadata leaves the underlying input type and choices intact. Use `Vec3` for a three-component vector. A fixed tuple of checked numbers or `Length` on a numeric `Sequence` declares the number of components. Both accept lists. With `Length` alone, integers and finite floats are checked by their declared type. Put field ranges on the `TypedDict` that owns them. They apply to supplied fields, including those in recursive records, and appear under `schemas` in the spec, or under the name of the type, as `kata.spec("SubdStageSpec")`, if another record holds it. A `Literal` alternative to a record remains a choice. Generic aliases are expanded before checking their limits. A saved library step with an invalid signature stays pending with its registration error.

## Rules that must hold

| Rule | Why | Held by |
| --- | --- | --- |
| **Orchestration names no algorithm and no body part** (recipe, evaluate, receipt, character, store, events). | Adding an algorithm is then adding one function, and an agent's own gets the same caching, tracing and reports as a built-in. | Test |
| **An algorithm knows only values and parameters**: no recipe, character, `Library` or other algorithm, no environment variable, no hidden settings. | It can be called and tested alone, and its fingerprint covers all it depends on. A hidden input gives stale results. | Test for imports, review for hidden inputs |
| **A kernel knows no Kata type.** | Replacing a library then changes its adapter and nothing above it. | Test |
| **One library has one adapter.** | Two connections to the same library drift apart. | Tests, for the libraries they list |
| **The core does not know the operating system.** No `sys.platform`, `cfg(windows)`, `XDG_*`, `/tmp` or started program outside the two homes above. | Supporting another system then changes one place, and a recipe gives the same character on each. | Test |
| **A solver is optional.** Without Stark (`--no-default-features`), Kata builds, imports and does all but simulate. A step that needs a solver says which are missing and what to do. Where Stark is asked for and does not compile, the build fails. | Stark compiles on fewer systems than the rest of Kata. A build that left it out by itself would look like a bug in the recipe. | Test for the message, `pixi run clippy` for the build |
| **Orchestration is Python.** Rust and C++ do numeric work, rendering, and reading and writing file formats. | Built-in algorithms and an agent's own are then really the same thing, and an agent can read both. | Review |
| **One table says how attributes behave.** An edit never lists columns by hand. | A hand-written list silently drops or damages the next column someone adds. | `test_attribute_table.py` runs each edit in its `EDITS` over the whole table. An edit missing there is not checked, so add yours. |
| **One recompute rule and one registry.** No second mechanism for making one part follow another, for preview, or for the steps of one kind of part. | Two mechanisms disagree, and every later feature has to handle both. | Review |
| **One home for shared code.** | A copy gets fixed in one place and stays broken in the others. | A test finds exact copies of functions between algorithm files. Near copies, kernels and Rust are up to you. |
| **No compatibility layers.** Change an interface together with its callers, tests, examples and docs, and delete the old way. An old file whose algorithm is gone still opens, with that step pending, so it needs no upgrade code. | An agent that finds an old way uses it. | Review |

A rule in the way usually means the code is in the wrong place, so go back to the table above. If it still does not fit, raise the design question. Widening `ALLOWED` or `LAYERS` only to make a test pass hides it.
