---
name: kata-head
description: Shape the head and face of an anime character with Kata by pulling a start head onto a reference with named curves, then correcting single places. Use for face shape, where eyes, nose, mouth and ears sit, jaw, chin and neck, without expressions or eyeballs.
---

# Make a head

Start from a head that already looks right, pull it onto your reference, then move single places. Kata comes with three: [`head.start_nelly`, `head.start_haniel` and `head.start_changli`](../../../library/README.md). They are bare, the same on both sides, and have eye openings, lips, nose and ears. Nelly is the one that is used if you name none.

## Run this first

It needs no files of yours. Let `KATA` be the folder of your clone. Run it in an empty folder:

```sh
pixi run --manifest-path "$KATA/pixi.toml" python "$KATA/.agents/skills/kata-head/scripts/head_demo.py" out
```

It takes about a minute. Open `out/match.png`: the head of Nelly, the head of Changli as the goal, the result, and the outlines of the last two on each other. `out/chin.png` shows one place changed afterwards. `out/head.kata` is the recipe, which holds only curves.

Nelly keeps the folds of her ears, because those of Changli are plain and stand at another angle. `free=("ear.L", "ear_back.L")` does that. Pulled along, they would leave a dent above the ear. Kata prints warnings on the way, most of them about the closed lips and the lining of the mouth. In your own work look at the place a warning names.

## Pull it onto your own reference

[head_match.py](scripts/head_match.py) finds the eye openings, lips, nose, chin and ears by itself and pulls them all at once:

```python
import sys
from pathlib import Path

KATA = Path("path/to/kata")
sys.path += [str(KATA / ".agents/skills" / name / "scripts") for name in ("kata", "kata-head")]
import kata
from head_kit import SKIN, THREE, adjust, near, reference
from head_match import match
from model_parts import list_pieces, load

library = kata.Library(KATA / "library")
model = load("my-reference.glb")
list_pieces(model)  # its parts, in mm
list_pieces(model, "part/face", seams=True, picture="pieces.png")
ref = reference(model, {"part/face": ["s0", "s2"]})  # the skin of the face, then ears and neck

head = match(ref, library)
kata.save(head, "Mine.kata", cache="none")
kata.sheet({"ref": ref, "mine": head[SKIN]}, THREE, overlay=("ref", "mine")).save("compare.png")
```

- Pieces are chosen as `{part: pieces}`: numbers of `list_pieces`, "s0" and so on if you asked for `seams`, or `None` for the whole part.
- **Take** all skin of the face, both sides of the ears, and the neck. **Leave out** lashes, brows, eyeballs, the cup behind the lids, teeth and the lining of the mouth. The eyes and the mouth have to be holes: `match` goes by their rims.
- Put the face first, because the nose and chin are looked for there. Anything more than 45 mm below the chin is dropped.
- Small differences go away, another kind of head does not. Choose the start by the shape of the face and the skull: `match(ref, library, "head.start_haniel")` is round and young with large eyes, `"head.start_changli"` small and grown-up with narrow eyes. [There are more](#start-closer-to-your-character).
- A collar in place of a neck: `match(..., free=("neck",))`. Eye openings that are not clean: draw both lids and give them as `lids`. See [one line after the reference](references/shape.md#one-line-after-the-reference).

## Start closer to your character

Three more heads are in [kata-presets](https://github.com/BANANASJIM/kata-presets), as recipes in `library/head.start_<name>`. Its README shows them and tells what each is good for. They need none of its large files:

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/BANANASJIM/kata-presets.git "$KATA/../kata-presets"
```

```python
library = kata.Library(KATA / "library", KATA.parent / "kata-presets/library")
head = match(ref, library, "head.start_ashley")
```

A start head is a recipe asset that fills the slot `start/cage`, with one `subd_fit` step at the top. Its lines need the names that `head_match.py` uses. Without a reference, `reshape(start(library), move)` from `head_kit` gives the head of Nelly with its lines moved.

## With a head of your own

Any all-quad head that is the same on both sides will do, for example one you modeled or one with a free license. Put it into a library and into the slot `start/cage` with `source.load`, and name its main lines with `mesh.tag_region(cage, "jaw.L", line=point_ids)`. Loops round the eyes and the mouth matter most. `surface.subd_fit(cage, ref)` lays it on the reference, in memory. `keep_curves` from `head_kit` reads the lines back from the surface of **your** head and puts those into the recipe.

If the rim of an eye or the mouth has to land exactly, draw that line on a picture of the reference with `Picture.points_at` and `surface.curve_trace`, and give it to `subd_fit` in `settings["curves"]`.

## Correct what still looks wrong

```python
def move(x):  # (n, 3) places in metres, returns where they go
    x = x + near(x, (0.08, 0.08, -0.03), (0.014, 0.014, 0.02)) * [-0.004, 0, 0]  # top of the ear 4 mm in
    return x + near(x, (0, 0.02, 0.045), (0.012, 0.006, 0.02)) * [0, 0, 0.0005]  # lower lip 0.5 mm out


head = adjust(head, move)
```

Read the places off a picture with `look={"shader": "clay", "grid": True}`, which is in millimetres. `near` is 1 at its middle and fades over its reach. Keep the reach several times larger than the move, or the face folds. Calls add up, and the recipe stays short. More ready moves are in [shape.md](references/shape.md).

## Carry shading normals from a reference

Do this after the shape is settled, while the head is still in the same position and rest pose where the field is fitted (before moving, placing, or posing it). Geometric normals stay untouched in `corner["normal"]`; smooth anime lighting lives separately in `corner["shading_normal"]` and replays across subdivision levels without keeping the reference mesh or per-vertex arrays.

`head` here is a character that already has the subdivided `head/skin` slot from `match(ref, library)` or `start(library)` (from `head_kit`; opening `head.start_nelly` alone only fills `start/cage`). Fit a compact spatial field offline, excluding `mouth_inside`, `neck` and `cranium` so their geometric directions do not pull the facial field, inspect `holdout_error_deg`, `region_errors_deg` and `warnings`, then keep only `fit["field"]` in the recipe with `fade_m` to blend back to the base normals across those borders (`0.0` stops hard at the lip seam without bleeding onto the lips):

```python
from head_kit import SKIN, start
from kata.algorithms import shading

head = start(library)  # or the character returned by match(ref, library)
fit = shading.fit_normal_field(
    head[SKIN],
    ref,
    faces={"exclude": ["mouth_inside", "neck", "cranium"]},
    mirror=True,
    max_distance_m=0.003,
)
print(fit["holdout_error_deg"], fit["region_errors_deg"], fit["warnings"])
head = head.apply(
    shading.transfer_proxy_normals,
    SKIN,
    id="shading",
    field=fit["field"],
    fade_m={"neck": 0.025, "cranium": 0.02, "mouth_inside": 0.0},
)
kata.render({"skin": head[SKIN]}, (45, 0), look={"shader": "cel", "normals": "stored", "cull": "back"}).save("lit.png")
```

- Pass `mirror=False` if the head is off the `X = 0` midline or its lighting is asymmetric, and `min_dot=0.0` if thin walls (such as `ear_back.L`/`.R`) should keep their base normals.
- Changing the subdivision level of `head/skin` (for example `head.revise("skin", level=2)`) still replays the same `field` and `fade_m` without refitting. Check the result with `look={"shader": "clay", "normals": "stored"}` alongside `"normals": "shape"`.

## Judge it

Read [how to compare](../kata/references/compare.md). On a head, look at it in this order:

1. The front at a face width of about 150 pixels. Is it the same kind of person?
2. 45°, where most faces fail: how much of the far eye shows, and whether the cheek sticks out too far.
3. The side: forehead, root and tip of the nose, lips, chin.
4. From below and above, and 135° from behind: under the chin, the roots of the ears, the lids.
5. Open the saved recipe with `cache=False` and check `mesh.intersecting_faces`. What touches inside closed lips is fine. What shows at the corner of an eye or an earlobe is not.

What usually goes wrong, and where to look, is in [check.md](references/check.md).
