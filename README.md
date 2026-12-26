# Kata

Agent-native, headless toolkit for 3D anime-style humanoid characters: modeling, rig and skin, no animation. A Rust kernel with a Python API. Its user is an agent writing Python.

## Build

```sh
git submodule update --init --recursive   # third_party/stark (soft bodies), third_party/geometry-central (sliding points), third_party/dem-bones (SSDR), and theirs
pixi run develop   # build the extension into the pixi environment
pixi run check     # every gate: format, lints, types, stubs, tests
pixi run wheel     # the Python wheel
```

`soft_solve` runs Stark as a separate program built with the extension. Stark compiles its energy code with a C++ compiler on first use (cached under `~/.cache/kata/stark`); the pixi environment has one. An optional `uipc` CUDA backend (`crates/kata-uipc`) is also available through the `pixi.toml` `[feature.cuda]` environment.

## The new core

A character is a recipe of ordered steps. Each step calls an algorithm and writes one or more named slots. A slot holds a `Geometry`, `Skeleton`, `Image` or `Data` value. The library stores versioned assets, including the inputs to a recipe.

In this example the muscle binds to the original bone. Changing the bone length runs the follow step again. The binding stays anchored to the shapes at the bind step. Each edit returns a new character with a receipt.

```python
import kata
from kata.algorithms import connect, shape, source

lib = kata.Library("library")  # assets by id and version
quad = kata.Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], [[0, 1, 2], [2, 1, 3]])
bone = lib.add("bone", quad, kind="geometry", source="example", author="example", license="MIT")
lib.add("muscle", quad, kind="geometry", source="example", author="example", license="MIT")
c = kata.Character(lib).apply(source.load, "body/bone", value=bone)
c = c.apply(source.load, "body/muscle", value=lib.get("muscle"))
c = c.apply(connect.bind, "bind/muscle", id="bind", driven="body/muscle", bone="body/bone")
c = c.apply(connect.follow, "body/muscle", binding=kata.At("bind/muscle", "bind"), bone="body/bone")
longer = [[1, 0, 0, 0], [0, 1.2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
c = c.apply(shape.transform, "body/bone", id="longer", matrix=longer)  # the muscle follows
print(c.receipt.recomputed)  # ('longer', 'follow')
other = [[1, 0, 0, 0], [0, 1.4, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
print(c.plan(c.recipe.revise("longer", parameters={"matrix": other})))  # ['follow', 'longer']
kata.render(c, [20, 0]).save("look.png")
kata.save(c, "arm.kata")
```

The recipe and value model live in `python/kata/core/`. Use `kata.io.external.read(path)` to read an external model into a mapping of values and an import report.

## Working with a recipe

- Discover capabilities in one call: `kata.spec("api")` for top-level and `Character` signatures, `kata.spec(summary=True)` for all step algorithms and read-only queries with module paths and 1-line summaries, or filter with `kata.spec(module="shading")`, `kata.spec(search="clothes clip through skin")`, or `kata.spec(input_type="Skeleton")`. Call `kata.spec(id)` for full parameter details. For a custom step, put its function in a file of its own and call `kata.algorithm.publish(lib, function, id=..., source=..., author=..., license=...)`. Include sibling helpers with `modules=["helper.py"]` so the saved step replays with the same code.
- Use `kata.At(slot, step)` for the value at a particular step and `kata.Live(slot)` for the latest value. Before applying a revised recipe, call `c.plan(recipe)` to see which steps would run. A step can reuse its cached result when its input fingerprint matches.
- A step whose algorithm or asset is not here is pending: its slot keeps the earlier value, and `c.warnings` says what is missing. Add a Library folder that holds it, or give the step a value with `c.freeze(id, value)`, which stays until `c.unfreeze(id)`.
- Compare renders from the same camera. Pass a previous picture's `camera` to `kata.render` and use `picture.pick` to inspect a pixel.
- Read a picture and write what you read: `look={"cage": slot}` draws a cage with the IDs of its points, `look={"grid": True}` a millimetre grid whose places `picture.points_at` turns into points: on the surface, on the edge you mean with `edge=True`, or where two pictures meet with `also=`. `mesh.locate` tells where faces named in a report are, and `skin.closest_points` tells how far in or out of a reference each point is.
- Reopen the saved recipe and store with `kata.open("arm.kata", lib)`. For delivery, `kata.export_glb(c)` and `kata.export_vrm(c, meta=...)` take the finished parts and return bytes and a report of what left, what stayed and why.

The [anatomy inventory](examples/anatomy/atlas.md) shows how to check a local source model before fitting.

## Core & IO quick reference

| API | Purpose |
| --- | --- |
| `kata.spec(...)` | Inspect `api`, filter built-ins by `module`/`search`/`input_type`, or inspect one step/query |
| `kata.Character(lib)` | Immutable recipe DAG: `apply`, `apply_steps`, `revise`, `remove`, `move`, `at`, `trace`, `plan`, `to_dot`, `freeze`, `unfreeze`, `share`, `use`, `writers` |
| `kata.save(c, dir)` / `kata.open(dir, lib)` | Persist and reopen recipe + content-addressed store |
| `kata.io.external.read(path)` | Read external OpenUSD, GLB/glTF, VRM, FBX, or PMX into plain values + loss report |
| `kata.read_image(path)` / `kata.write_image(img, path)` | Read and write standalone image files (8/16-bit PNG, JPEG) as `Image` values |
| `kata.render(c, camera, look=...)` | Headless render returning `Picture` (`images`, `camera`, `pick`, `points_at`, `save`) |
| `kata.export` / `export_glb` / `export_vrm` / `export_mtlx` / `export_usd` | Export to glTF/GLB, VRM 1.0, MaterialX, or OpenUSD with loss reports |
| `kata.map_for_export(c, format)` | Preview target-format material/texture approximations via `kata.render` |

## Algorithm modules

| Module (`kata.algorithms.<mod>`) | Scope |
| --- | --- |
| `anatomy` | Read anatomy and standardize imported parts |
| `body` | Fit segment anatomy and edit body proportions |
| `connect` | Make one geometry follow supports (`bind`, `follow`) |
| `curve` | Directed-tree curve resampling, fairing, braids, helices, clumping, field deformation, overlap resolution, and curvature queries |
| `deform` | Deformation fields, volumetric/surface cages, contact conform, multi-obstacle clearance, displacement |
| `expression` | Bake expression controls, compose named poses, audit surface motion |
| `face` | Eye fitting and facial measurements |
| `garment` | Pattern assembly, membrane soft setup, alignment, folds, shells, and inspection |
| `hair` | Editable hair guides, cards, and sheet builds |
| `layer` | Build, seat, and transfer motion to surface layers |
| `mesh` | Welding, combining, mirroring, face extraction, hole capping, region tagging, and geometric queries |
| `rig` | Skeleton construction, refit, pruning, renaming, retargeting, and posing |
| `sculpt` | Soft selection, sculpt brushes, and partial point holds |
| `shading` | OpenPBR/toon/draw materials, face material assignment, corner/proxy/outline normals |
| `shape` | Transforms, surface-frame offsets, fairing, and symmetrization |
| `simulate` | Soft-body material setup and physics solvers (Stark and optional `uipc` CUDA backend) |
| `skin` | Skin weights, painting, smoothing, transfer, SSDR bone-transform fitting, and correctives |
| `source` | Ingest assets into character slots (`load`) |
| `surface` | Curves, subdivision cages, lofts/sweeps, panels, offsets/shells, clearance, and settle |
| `texture` | Solid fills, SVG rasterization, 2D noise, compositing, channel packing, and UV tools |
| `topology` | Polygon cage queries and edits by stable point and face IDs |
| `volume` | Tetrahedral meshing, explicit volumes, interior updates, enclosing cages, and quality queries |

## Watching work as it happens

`pixi run watch` serves a read-only page at `http://localhost:8730`: the tasks agents have under way, the current model in 3D, and a timeline to play back. Opening it once creates the record directory; from then on scripts that import Kata record character changes, saves, opens and renders there. `kata.note("text", images=[...], ask=True)` adds a step in your own words. The page is the separate package in `board/` and reads the files described in `protocol/README.md`. Set `KATA_RECORD_ROOT` to a directory without a `v1` folder to record nothing.
