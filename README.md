# Kata

**A modeling library for 3D anime characters, made for AI agents instead of people.**
Python on the outside, Rust inside, no window to click in.

[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![Status: experimental](https://img.shields.io/badge/status-experimental-orange)](#where-it-stands)

![One head seen three ways: each part in its own color, the finished toon look, and plain clay](docs/images/hero.webp)

*Built in code with Kata and drawn by its own renderer: the shape, eyes, lashes, painted textures and hair. The face is a study of Munin from Silver Palace and the hair follows a separate concept sheet. It is a work in progress, not a finished character.*

## Why

Language models can reason about space and write code, but modeling software is built for a person who looks at a viewport and moves a mouse. An agent that scripts it cannot read all of the model and does not see what each step did.

Kata is the opposite: modeling software whose only user writes code.

- **A character is a list of steps, not a mesh.** Change a step from an hour ago, and only the steps that depend on it run again. Edits made by hand are steps too, so they survive.
- **Every change answers.** You get a receipt of what changed, what ran and what looks wrong, and a picture if you ask for one. `kata.spec()` tells an agent what exists and how to call it.
- **The picture decides.** Measurements help find the cause of a problem. Whether a character looks good is judged by eye, beside finished work, under the same camera.
- **It is a library, not a pipeline.** There is no fixed way to make a character. The agent picks the tools and combines them in Python.
- **Tools do not know the character.** Nothing in the library is written for one face. What belongs to a character stays in its recipe.

[docs/overview.md](docs/overview.md) explains the reasons and what we leave out on purpose.

## What it looks like in use

### Pull one curve, and only that place moves

The shape of this head is held by named curves. Each column moves one of them. The rest stays where it was.

![A head, then the same head with the upper eyelid, the jaw or the nose moved, and the distance each point moved below](docs/images/edit.webp)

### Compare with a reference from the same camera

The top row is the original model of Nelly from Neverness to Everness, without the parts hidden behind the eyes and lips. The bottom row was made with Kata: a shared start head, pulled into this shape by 132 curves. The curves were measured on the game model, but no part of its mesh is in the result.

![Four views of the game model above the same four views of the Kata head](docs/images/compare.webp)

### See what a person would click on

An agent cannot select a point with a mouse, so pictures carry names. The last panel shows the ID of every control point, ready to use in the next call. `picture.pick(x, y)` goes the other way, from a pixel to the part, the points and the step that made them.

![Toon, parts in color, UV checker, wireframe, matcap, and a close view with point IDs](docs/images/looks.webp)

### Give it expressions

Blinks, brows, gaze and mouth shapes are part of the same recipe and leave with the model as VRM or glTF.

![Six expressions of the same face: neutral, blink, happy, surprised, angry and an open mouth](docs/images/expressions.webp)

## Try it

You need Linux on x86-64, Git and [Pixi](https://pixi.sh), which brings the Python, Rust and C++ tools. A GPU helps, but the environment includes a software renderer.

```sh
git clone --recursive https://github.com/BANANASJIM/kata.git
cd kata
pixi run develop          # compiles Rust and C++, so the first time takes a while
pixi run python braid.py  # the file below
```

Save this as `braid.py`. It needs no other files.

```python
import kata
from kata.algorithms import curve, hair

line = [[0, 0.5, 0], [0.01, 0.35, 0.02], [-0.01, 0.18, 0.02], [0, 0, 0]]
c = kata.Character(kata.Library("library"))
c = c.apply(hair.hair_guides, "guide", id="guide", guides={"tail": {"points": line, "width": 0.055}})
c = c.apply(curve.curve_braid, "strands", id="weave", curves=kata.Live("guide"))
c = c.apply(hair.hair_cards, "hair/tail", id="mesh", guides=kata.Live("strands"), section="m_ridge")
kata.render(c, [20, 0], look={"shader": "clay", "only": ["hair/*"]}).save("braid.png")

fishtail = c.revise("weave", pattern="fishtail")
print(fishtail.receipt.recomputed)  # ('weave', 'mesh'): the guide was reused

line = [[0, 0.5, 0], [0.09, 0.38, 0.04], [-0.07, 0.16, 0.06], [0.1, 0.02, 0.02]]
swung = fishtail.revise("guide", guides={"tail": {"points": line, "width": 0.055}})
kata.render(swung, [20, 0], look={"shader": "clay", "only": ["hair/*"]}).save("swung.png")
kata.save(swung, "braid.kata")  # the steps and their data, to open and change later
```

A step reads some named slots and writes others. `Live("guide")` means "whatever is in that slot now", which is how the braid follows its guide. This is what the slots hold after each line of the example:

![Guide, strands and mesh in three rows: the first braid, the fishtail with the same guide, and the fishtail on a new guide](docs/images/recipe.webp)

### Give it to an agent

Point your agent at [.agents/skills/kata/SKILL.md](.agents/skills/kata/SKILL.md). It holds the signatures and common workflows, and is generated from the code. From Python, `kata.spec(search="insert an edge loop")` finds a tool by what it does, and `kata.spec("curve_braid")` explains one.

`pixi run watch` opens a read-only page at `http://localhost:8730` where you can follow what an agent is making.

## Where it stands

Kata is young and changes quickly.

| | |
| --- | --- |
| **Works** | Shaping subdivision surfaces with curves, hair, layered eyes and lashes, expressions, garment patterns, soft-body simulation, skeletons and skin weights, toon and PBR materials. Reads glTF, VRM, FBX, PMX and OpenUSD. Writes glTF, VRM 1.0, OpenUSD and MaterialX. |
| **Not there yet** | No character is finished to the standard we aim for, a shipped game. The heads on this page are studies. |
| **Not included** | Ready-made heads or bodies. You start from your own mesh or from curves. |
| **Will break** | Function names, parameters and the saved format change without a transition. A recipe saved today may not open next month. |
| **Untested** | macOS and Windows. Exported VRM files pass the validator but have not been checked systematically in other viewers. |
| **Out of scope** | Animation, game optimization such as LODs, a modeling interface for people, and anything but anime-style humanoids. |

There is no release on PyPI. Build from source, and pin a commit if you depend on it.

## Learn more

- [Overview](docs/overview.md): who it is for, why it works this way, what it leaves out
- [Data model](docs/data-model.md): values, assets, algorithms and steps, and what runs again after a change
- [Architecture](docs/architecture.md): how the code is divided and where new code goes
- [Contributing](docs/CONTRIBUTING.md): what a good change is, how to check it and how it lands

Bug reports with a small script and a picture are the most useful contribution right now. For anything larger than a fix, open an issue first.

## Credits and license

The heads on this page started from [Anime Head Base Mesh](https://sketchfab.com/3d-models/anime-head-base-mesh-58e291934379438584012d09faefedf6) by MarFab (credited as Coniser in the download), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with changed topology and proportions. Neverness to Everness and Silver Palace belong to their owners, who have no connection to this project. Their models appear here only as pictures for comparison and are not in this repository.

Soft bodies are solved by [Stark](https://github.com/InteractiveComputerGraphics/stark). Surface distances and fields come from [geometry-central](https://github.com/nmwsharp/geometry-central), skinning decomposition from [Dem Bones](https://github.com/electronicarts/dem-bones), and rendering runs on [wgpu](https://wgpu.rs).

Kata is free software under the [GNU GPL, version 3 or later](LICENSE). The projects in `third_party/` keep their own licenses.
