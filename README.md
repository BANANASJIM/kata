# Kata

**Let an AI agent sculpt anime characters by writing Python.**

[![CI](https://github.com/BANANASJIM/kata/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BANANASJIM/kata/actions/workflows/ci.yml)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![Status: early](https://img.shields.io/badge/status-early-orange)](#where-it-stands)

**[Documentation](https://bananasjim.github.io/kata/) · [Presets](https://github.com/BANANASJIM/kata-presets) · [Skills](.agents/skills) · [Contributing](docs/CONTRIBUTING.md)**

![A grey head with orange lines, an arrow, and six differently shaped heads in six colors with the same lines](docs/images/hero.webp)

One starting head, pulled into six different faces. Nobody touched a mouse: code moved the lines, and the surface followed. Eyes and hair come after.

Tell a coding agent what you want. It writes a few lines of Python, looks at the picture that comes back, and fixes what looks off. Kata is the library that makes this work. It shapes, it draws, and it tells the agent what each change did.

Kata is young. It makes good parts today, not finished characters yet.

## Try it

You need Linux on a 64-bit PC, Git and [Pixi](https://pixi.sh). Pixi brings everything else. You do not need a graphics card.

```sh
git clone --recursive https://github.com/BANANASJIM/kata.git
cd kata
pixi run develop   # builds Kata, which takes a while the first time
```

Put this in `braid.py`, then run `pixi run python braid.py`:

```python
import kata
from kata.algorithms import curve, hair

points = [[0, 0.5, 0], [0.04, 0.3, 0], [0, 0, 0]]  # top, middle, bottom
line = hair.hair_guides(guides={"tail": {"points": points, "width": 0.06}})
strands, _ = curve.curve_braid(line)  # weave strands along the line
braid, _ = hair.hair_cards(strands, section="m_ridge")  # give them a ridged surface
kata.render({"braid": braid}, look={"shader": "clay"}).save("braid.png")
```

![A braid of hair, slightly bent, in plain grey](docs/images/braid.webp)

Three points became a braid. Move one and run it again.

**Or let your agent do it.** Open the folder in your coding agent and say:

> Read .agents/skills/kata/SKILL.md, then make me a fishtail braid that swings to the left. Look at your renders and keep going until it looks good.

To make a part after a reference of your own, point your agent at the skill for a [head](.agents/skills/kata-head/SKILL.md), a [body, hand or foot](.agents/skills/kata-body/SKILL.md), [clothes](.agents/skills/kata-garment/SKILL.md) or [hair](.agents/skills/kata-hair/SKILL.md). Each begins with an example that runs as it is.

## What it can do

### Change one thing, and the rest stays put

Lower an eyelid or widen the jaw by moving one line. Yellow shows what moved. Purple did not.

![A head, the same head with a lower eyelid and with a wider jaw, and below them the parts that moved](docs/images/edit.webp)

### Match a reference

Put a model next to your own, seen from the same place, and the differences jump out. Above is Nelly from the game Neverness to Everness, without her hair and eyes. Below is a head shaped in Kata to match her.

One call draws such a comparison: `kata.sheet({"reference": reference, "mine": head}).save("compare.png")`.

![Front, three-quarter and side view of the game model, above the same views of the Kata head](docs/images/compare.webp)

### Show an agent what a person would click on

An agent cannot point at a corner of an eye. So Kata can write a number on every point, and the agent uses that number in its next line of code.

![A plain head, the same head as a wire mesh, and a close view of an eye with numbered points](docs/images/looks.webp)

### Start from something that looks right

You do not have to begin with nothing. [kata-presets](https://github.com/BANANASJIM/kata-presets) holds recipes for heads, hands, feet, bodies, hair and clothes that you can open and reshape. Clone it beside Kata. You need [Git LFS](https://git-lfs.com) for that:

```sh
git lfs install
git clone https://github.com/BANANASJIM/kata-presets.git ../kata-presets
```

Then give Kata its folder `library`, and ask for a recipe by name. Your own folder comes first, because new things are saved there:

```python
library = kata.Library("library", "../kata-presets/library")
head = kata.Character(library).use(library.get("head.start_nelly"), id="start")
```

Each name is also a folder: this recipe is in `library/head.start_nelly`. The README over there shows all of them.

### Add eyes, lashes and color

Even the painting inside the eye is written in code.

![A close view of two painted blue anime eyes with dark lashes](docs/images/eyes.webp)

There is more: hair, clothes cut from patterns, soft bodies and skeletons. When you are done, save the model as glTF, VRM or OpenUSD and take it to another program.

## Change your mind later

In most modeling software, going back to an early decision means redoing what came after it. Kata can remember how something was made, as a list of steps. Add this to the script above:

```python
c = kata.Character(kata.Library("library"))
c = c.apply(hair.hair_guides, "line", id="draw", guides={"tail": {"points": points, "width": 0.06}})
c = c.apply(curve.curve_braid, "strands", id="weave", curves=kata.Live("line"))
c = c.apply(hair.hair_cards, "hair", id="mesh", guides=kata.Live("strands"), section="m_ridge")
```

Each step has a name (`"weave"`) and a place to put its result (`"strands"`). `Live("line")` means "whatever the line is now". So you can go back and change any step, and only what depends on it is made again:

```python
fishtail = c.revise("weave", pattern="fishtail")

points = [[0, 0.5, 0], [0.09, 0.36, 0], [-0.03, 0.16, 0], [0.08, 0, 0]]
bent = fishtail.revise("draw", guides={"tail": {"points": points, "width": 0.06}})
print(bent.receipt)  # what changed, what was made again, and what looks wrong
```

![Three rows of line, strands and hair: the first braid, a fishtail that kept the line, and a bent fishtail](docs/images/recipe.webp)

The older versions are still there. `c` is the first braid, `bent` is the last.

## Why not just script Blender?

You can, and agents do. But software made for a person at a screen does not tell a script much. It does not say what the last command changed, or that a surface now folds through itself.

Kata has no window, so everything it knows goes to the agent: the data, a short report after each change, and a picture when asked. It does not decide what looks good. The agent looks, and you have the last word.

Kata is not a replacement for Blender. Render the final picture there, or in a game engine.

## Where it stands

- **Works today:** Shaping heads with curves, hair, eyes, clothes, soft bodies, skeletons, materials. Opens glTF, VRM, FBX, PMX and OpenUSD. Saves glTF, VRM 1.0, OpenUSD and MaterialX.
- **Not there yet:** A finished character. We aim for the quality of a shipped game and have not reached it.
- **Good to know:** A smooth neutral body with hands and feet comes with Kata. The heads in these pictures are in [kata-presets](https://github.com/BANANASJIM/kata-presets), without hair and eyes.
- **Will change:** Names and the save format, often and without warning. There is no package to install yet. If you build on Kata, stay on one commit.
- **Not tested:** macOS and Windows. VRM files pass the format's checker, but we have not tried them in many apps.
- **Not planned:** Animation, a window with buttons, realistic people.

## Read more, or join in

- [Overview](docs/overview.md): the ideas behind Kata
- [Data model](docs/data-model.md): steps, values, and what is made again after a change
- [Architecture](docs/architecture.md): how the code is divided
- [Contributing](docs/CONTRIBUTING.md): how to check a change and send it in

Did something come out wrong? [Open an issue](https://github.com/BANANASJIM/kata/issues) with a small script and a picture. That helps the most right now.

`kata.spec(search="...")` finds a tool by what it does, and `pixi run watch` opens a page where you can follow an agent at work. Before you commit, `pixi run fmt` formats the code.

## Credits

**The heads.** All of them started from [Anime Head Base Mesh](https://sketchfab.com/3d-models/anime-head-base-mesh-58e291934379438584012d09faefedf6) by MarFab (Coniser in the download), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We changed its mesh and its shape.

**The faces.** They are studies of game characters, shaped to match by measuring the game models. They are bare heads that do not move, not finished characters. In the first picture:

| | Character | Game | Borrowed where hair hides the original |
| --- | --- | --- | --- |
| Coral | Nelly | Neverness to Everness | |
| Blue | Haniel | Neverness to Everness | |
| Yellow | Ashley | Silver Palace | Skull from Lacrimosa, Neverness to Everness |
| Green | Perlica | Arknights: Endfield | Top of the skull from Haniel |
| Purple | Terara | Azur Promilia | Skull from Lacrimosa, ears from Lily, Azur Promilia |
| Pink | Changli | Wuthering Waves | Skull from Lacrimosa |

The painted eyes are from an older study of Munin from Silver Palace.

Neverness to Everness is by Hotta Studio, Silver Palace by Elementa, Arknights: Endfield by Hypergryph, Azur Promilia by Manjuu and Wuthering Waves by Kuro Games. The characters are theirs, and none of these companies is connected to Kata. No game model or texture is in this repository. One game model appears in a picture, for comparison.

**The neutral body.** The body, hand and foot in the kata-body skill come from Body Female - Realistic by Dan Ulrich, in the [Human Base Meshes](https://download.blender.org/demo/asset-bundles/human-base-meshes/) of Blender Studio ([CC0](https://creativecommons.org/publicdomain/zero/1.0/)).

**The way hair is drawn.** The kata-hair skill follows [three-line-hair](https://github.com/YILING0013/three-line-hair) by YILING0013 (MIT).

**The code.** Kata stands on [Stark](https://github.com/InteractiveComputerGraphics/stark) for soft bodies, [geometry-central](https://github.com/nmwsharp/geometry-central) for work on surfaces, [Dem Bones](https://github.com/electronicarts/dem-bones) for skinning and [wgpu](https://wgpu.rs) for drawing. The projects in `third_party/` keep their own licenses.

Kata is free software under the [GNU GPL, version 3 or later](LICENSE).
