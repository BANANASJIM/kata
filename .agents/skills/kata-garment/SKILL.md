---
name: kata-garment
description: Make static clothes with Kata from panels of named curves, by recreating a finished garment or from your own draft. Use for skirts, tops and sleeves with pleats, slits, sewn edges, thickness and rolled hems, and to refit them to another body.
---

# Make clothes

| You have | Do |
| --- | --- |
| A finished garment as a model | This page: draft panels after it, sew them, bring them onto its surface and read them back as curves. No cloth simulation is needed for a garment that stands still |
| Only a picture or an idea | A pattern: `kata.spec(search="sew clothes from a pattern")`, let the cloth fall with `kata.spec(search="drape a garment")`, and read the panels back with `garment.panel_curves` |

Either way you end with panels of named curves, and change one line at a time.

## Run this first

It needs no files of yours. Let `KATA` be the folder of your clone. Run it in an empty folder:

```sh
pixi run --manifest-path "$KATA/pixi.toml" python "$KATA/.agents/skills/kata-garment/scripts/cloth_demo.py" out
```

`out/skirt.png` shows the reference, the skirt and both outlines. `out/pleat.png` shows the same skirt after one pleat was moved at the hem. `out/worn.png` shows it on [the body that comes with Kata](../../../library/README.md). `out/skirt.json` and `out/pleat.json` are the recipes.

## Do it with your own reference

Copy [cloth_demo.py](scripts/cloth_demo.py) into your project, import [cloth.py](scripts/cloth.py), and go through these steps.

1. **Look.** One garment at a time, only its outside, from the front, 45°, the side, behind and below. Note the openings, the hem and the strongest folds.
2. **Draft.** Write down the numbers you read off a picture with `look={"grid": True}`: at the waist, the hip, the root of the folds and the hem, how wide and how deep it is, and where folds stand out and go in. Make rows of points from them, top to bottom, with a column on each fold and each valley. `half` in the example does this. You may also compute the places on the surface of the reference: cut it with planes, or cast rays at it, along each fold and each valley, as densely as the form needs. Lay out the panels yourself, and do not take over its points, edges, cuts or UVs. **The draft has to be a garment without the reference**, which never goes into the recipe.
3. **Sew.** `g, ids = panels(rows, rules)`. Two edges become one. What you leave unsewn is a [slit](#leave-a-slit).
4. **Approach.** `g = approach(g, ref)` moves your own sheet a little at a time, neighbours together. Hold the points where the nearest surface is the wrong one: `approach(g, ref, hold=ids["front"][-1])` for a hem, an opening, or folds that lie close together. Move those by hand.
5. **Read back.** `encode(g, ids, rules)` turns the columns of your sheet into curves. From here on the recipe is enough.
6. **Build and look.** `build(recipe, body)` makes the cloth and refuses it if it cuts through itself or the body. `base_body()` in the example gives the body of Kata.

An edge that is too short stays too short: the nearest place on the reference is straight beside it. Correct lengths in the draft.

The docstring of `cloth.py` explains the recipe: how to name a pleat and sharpen it, close a sleeve (`wrap`), cut out an armhole (`cuts`), and set thickness, hem and seams.

## Leave a slit

Sew the side only down to a row, and draw the two free edges a few millimetres apart. If they lie on each other, the cloth has no room for its thickness and cuts through itself.

<!-- slit -->

```python
import numpy as np
from cloth import build, encode, panels
from cloth_demo import COLUMNS, ROWS, half

angles = np.linspace(-np.pi / 2, np.pi / 2, COLUMNS)
front, back = half(angles), half(np.pi - angles)
last = 8  # the last sewn row
apart = np.clip(np.linspace(-last, ROWS - 1 - last, ROWS) / (ROWS - 1 - last), 0, 1)
front[:, -1, 2] += 0.006 * apart  # the free edges, further apart towards the hem
back[:, -1, 2] -= 0.006 * apart
sewn = ["c", -1, 0, last + 1]  # the last column, rows 0 to 8
rules = {"front": {"reverse": True}, "back": {"sew": [[["c", 0], "front", ["c", 0]], [sewn, "front", sewn]]}}
g, ids = panels({"front": front, "back": back}, rules)
skirt = build({"panels": encode(g, ids, rules), "thickness_mm": 0.8, "trim": {"roll_mm": 1.0}})
```

With a reference, `hold` the free edges in `approach`: the other side of the slit is close, and a point can jump to it.

## Two garments to open

[kata-presets](https://github.com/BANANASJIM/kata-presets) has a short jacket and a pleated skirt, the recipes `library/garment.start_jacket` and `library/garment.start_skirt`. They need no large files:

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/BANANASJIM/kata-presets.git "$KATA/../kata-presets"
```

```python
library = kata.Library("library", "path/to/kata-presets/library")
c = kata.Character(library).use(library.get("garment.start_jacket"), id="jacket")  # the cloth is c["garment/shell"]
```

Its `docs/editing.md` shows how to move a fold.

## Put it on a character

Build each garment, put it into your library, and add them all in one call:

```python
from kata.algorithms import source

steps = []
for name, recipe in recipes.items():
    made = library.add(
        f"clothes.{name}", build(recipe), kind="geometry", source=f"{name}.json", author="me", license="CC0-1.0"
    )
    steps.append((source.load, f"clothes/{name}", {"id": name, "value": made}))
character = character.apply_steps(steps)
```

`apply` works everything out again after each step. With many parts that is slow: 30 steps took 159 seconds one by one and about 7 seconds in one call of `apply_steps`.

## Change it

- **A line:** `recipe["panels"]["front"]["lines"]["pleat"]["curve"]["controls"]`, as at the end of the example. Keep the order and the number of points.
- **A shared edge:** change it in the panel it is sewn to. The other side follows.
- **Thickness:** `thickness_mm`. Begin with 0.5 to 1.5 mm, and with a rolled hem of about the same.
- **Another body:** `refit(cage(recipe), old_body, new_body, thickness_mm=..., half_width_mm=...)`, then `finish`. Both bodies need the same points. Two bodies from [kata-body](../kata-body/SKILL.md) have them.
- **A lining or a second layer:** make it a recipe of its own, then check `mesh.intersecting_pairs`. `deform.resolve_clearance` keeps a layer off the body or off another layer.

## Judge it

Read [how to compare](../kata/references/compare.md). On clothes, look at these:

- The outline of each side, and the hem from below. Draw with `look={"cull": "none"}` if the reference is a single sheet.
- Folds run from a cause: a waistband, a bent elbow, a button. Each begins somewhere and ends somewhere. If all are equally deep and wide, it looks like a curtain.
- Openings from 45° and from below. Look for skin or background between collar and shoulder, or under a pleat.
- Buttons and bows from the side: they often float off the cloth.

| You see | Try |
| --- | --- |
| The cloth cuts through itself along a slit | Draw the free edges further apart, as above |
| Pleats flatten after `approach` | Put a column on each fold and each valley, use `soft=1`, or fewer `steps` |
| Part of the sheet jumps to another layer | Give only the outside as `ref`, and `hold` the points near the opening |
| The cloth meets itself only once it is smooth | Build once with `roll_mm` 0. If that is fine, the hem is too thick for the fold |
| `surface_panels` complains about winding | The columns run the wrong way: set or remove `reverse` in the rules of that panel |

For a tight garment from a pattern use `garment.draft_from_body`. For cloth that falls use `kata.spec(search="drape a garment")`. When you hand over, say what was drafted by hand, which layers are missing and where the largest difference is.
