# Kata

Agent-native, headless toolkit for 3D anime-style humanoid characters: modeling, rig and skin, no animation. A Rust kernel with a Python API. Its user is an agent writing Python.

## Build

```sh
git submodule update --init --recursive   # third_party: Stark (soft bodies), geometry-central (sliding points), and theirs
pixi run develop   # build the extension into the pixi environment
pixi run check     # every gate: format, lints, types, stubs, tests
pixi run wheel     # the Python wheel
```

`soft_solve` runs Stark as a separate program built with the extension. Stark compiles its energy code with a C++ compiler on first use (cached under `~/.cache/kata/stark`); the pixi environment has one.

## The new core

Kata is being rebuilt on one data model; `import kata` is the new core and the op API it replaces is `kata.legacy` until each theme has moved. A character is a recipe: ordered steps, each a call of an algorithm that writes a slot. Every change returns a new character with a receipt.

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
kata.render(c.values, [20, 0]).save("look.png")
kata.save(c, "arm.kata")
```

`kata.spec()` lists the algorithms and `kata.spec(id)` describes one; each is also a plain function. An agent's own function becomes an algorithm with `kata.algorithm.publish(lib, function, id=...)` and is applied like a built-in one.

## Quick start (`kata.legacy`)

```python
from kata import legacy as kata

ch, report = kata.load("in.glb")  # report.losses: what the file had that Kata does not keep
print(ch.parts("hair"))  # ['hair.bangs', 'hair.tail']
bangs = ch.part("hair.bangs")
lifted = bangs.replace(positions=bangs.positions + [0.0, 0.01, 0.0])
edited = ch.with_part("hair.bangs", lifted)
print(kata.diff(ch, edited).changed)  # ['hair.bangs/positions']
edited.save("out.glb")
```

A character is a value. Every edit returns a new one, so keep the original until you decide which to adopt. Modeling ops return an `Edit` that passes wherever a `Character` does: `edit.value` is the character and `edit.receipt` says what changed and what to look at (`edit.receipt.summary()` reads at a glance). `Character.with_*` and `without_*` return a `Character` directly; `kata.diff(before, after)` compares any two. A call Kata cannot carry out raises `kata.KataError` (a `ValueError`) saying what to change.

```python
kata.render(ch, [30, -10]).save("look.png")  # [yaw, pitch] in degrees frames the whole character
cam = kata.frame(ch, [0, 0], part="head.face")  # or bone=, or at= with radius=
face = kata.render(ch, cam)
hit = kata.pick(face, [(512, 300)])["hits"][0]  # what that pixel shows
sheet, report = kata.review(edited, ch)  # the candidate beside the original, from the same cameras

start = kata.data("head_presets")["heads/start"]["design"]  # a preset is data: pass it, edited or whole
head = kata.head_surface(kata.Character(), "head.face", design=start)
steps = kata.recipe(head, "head.face")["steps"]  # the steps that made the part, with their parameters
change = {"design": {"controls": {"nose.tip": 2}}}
plan = kata.revise(head, "head.face", "head_surface#0", change, dry_run=True)
longer = kata.revise(head, "head.face", "head_surface#0", change)
```

Judge a result by its pictures: render the candidate and the original from the same cameras, from every side, and posed where it moves.

## Finding your way

- `kata.spec()` lists every op in one line, by domain, with the coordinate convention and the error codes. `kata.spec("deform")` gives one op's contract: signature, input and output schema with units and defaults, errors and examples. Docstrings and `kata/_kata.pyi` come from the same contract.
- `kata.data()` lists the bundled data by name: the Kata standard (joint names, part paths, regions, landmarks, expressions, materials, anatomy), source maps for VRM, VRoid, MMD and Mixamo, poses, deform controls, the head surface, eye presets, the face rig, shading programs and render defaults. `kata.data("standard")` returns one as plain values to read, change and pass back.
- `kata.resources(kind)` lists local bases, component libraries and reference characters from the JSON index that `KATA_LOCAL_INDEX` names. The index and its files stay with the local assets, not in this repository.
- Each part keeps the steps that made it. `kata.recipe` shows them and `kata.revise` changes one step and replays what follows; hand edits are kept as an edit layer and follow the replay. `dry_run=True` plans, `dry_run="exact"` measures, and neither changes the character.
- `kata.asset(ch, path, asset_id, version, source_path=...)` installs one part of a versioned asset file from that index. The index entry gives its `id`, `version` and `sha256`. The step records only which asset it used, and every replay checks the file again.
- `save("character.json")` writes the recipe file: each part's steps from its assets or generators, with their parameters and bindings, and no geometry the steps compute. Save reads the written file back, rebuilds it from nothing and refuses unless every column of every part, and the skeleton, materials, images, relations and mapping, come out the same. The file's `kept` list names, per step, what a rebuild cannot recompute and keeps it, such as a caller's samples or weights set outside the recipe. A cache, `character.cache.glb`, is written beside it. `kata.load("character.json")` opens the cache while every input in the file still matches, and otherwise rebuilds from the assets and says which inputs changed.
- A binding keeps the shapes it was made on. `kata.revise` of a step it read is an adjustment the bound part follows; the binding records the earlier value in `bound`, so a rebuild equals the edits made one after another. Editing a value in the file directly changes the recipe itself: a rebuild binds on the new value, as if it had been there from the start.
- `kata.load` reads glTF, GLB, VRM, FBX and PMX 2.0/2.1, told apart by content. `save` writes GLB with Kata's extras and round-trips bit for bit. `kata.export(character, "vrm1", meta=meta)` writes VRM 1.0 and lists what the file loses.

## Examples

- [examples/shading](examples/shading/README.md): the default hybrid program, eye layers, light studies, display effects and export comparisons.
- [examples/rig](examples/rig/README.md): from solved poses to a runtime skin, correctives and delivery.
- [examples/features](examples/features/README.md): feature recipes combining a rest sculpt, expression drivers, eyelash strips and paint.
- `examples/*.py`: eyes, face fitting, hair, cloth motion, contacts and sections, as scripts the tests run.

## Watching work as it happens

`pixi run watch` serves a read-only page at `http://localhost:8730`: the tasks agents have under way, the current model in 3D, and a timeline to play back. Opening it once creates the record directory; from then on every script that uses the Python package records its calls, models and pictures there. `kata.note("text", images=[...], ask=True)` adds a step in your own words. The page is the separate package in `board/` and reads the files described in `protocol/README.md`. Set `KATA_RECORD_ROOT` to a directory without a `v1` folder to record nothing.
