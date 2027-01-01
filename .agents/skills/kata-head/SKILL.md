---
name: kata-head
description: Shape the head and face of an anime character with Kata by pulling a start head onto a reference with named curves, then correcting single places. Use for face shape, where eyes, nose, mouth and ears sit, jaw, chin and neck, without expressions or eyeballs.
---

# Make a head

Start from a head that already looks right, pull it onto your reference, then move single places. Do not build a face from nothing.

## Run this first

It needs no files. Let `KATA` be the folder of your clone. Run it in an empty folder:

```sh
pixi run --manifest-path "$KATA/pixi.toml" python "$KATA/.agents/skills/kata-head/scripts/head_demo.py" out
```

Open `out/match.png`: above the reference, below it your head, then both outlines on each other. They meet everywhere but at the neck, which the script leaves alone on purpose. `out/chin.png` shows one place changed afterwards. `out/head.kata` is the recipe, which holds only curves.

Kata prints two `StepWarning`s on the way: a line under the chin stays about 0.6 mm off. That is where the head meets the neck that was left alone, so it is fine here. In your own work look at the place a warning names.

[head_demo.py](scripts/head_demo.py) is short. Read `make`: that is the whole method.

1. `surface.subd_fit(cage, ref)` lays the cage on the reference, in memory.
2. `keep_curves` reads the named lines back from the surface of **your** head, and puts those into the recipe.
3. `adjust` moves the curves near a place.

**What this example is not.** Both heads are made by code and look like the block a hat maker uses: no eye openings, lips or ears. For a real face, use a start head from kata-presets or a head of your own.

## With a start head

Six start heads with eye openings, lips and ears are in [kata-presets](https://github.com/BANANASJIM/kata-presets), as recipes in `library/head.start_<name>`. They need none of its large files:

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/BANANASJIM/kata-presets.git "$KATA/../kata-presets"
```

Its README shows them and tells what each is good for. [head_match.py](scripts/head_match.py) finds the eye openings, lips, nose, chin and ears by itself and pulls them all at once:

```python
import sys
from pathlib import Path

KATA = Path("path/to/kata")
sys.path += [str(KATA / ".agents/skills" / name / "scripts") for name in ("kata", "kata-head")]
import kata
from head_kit import SKIN, THREE, adjust, near, reference
from head_match import match
from model_parts import list_pieces, load

library = kata.Library(KATA.parent / "kata-presets/library")
model = load("my-reference.glb")
list_pieces(model)  # its parts, in mm
list_pieces(model, "part/face", seams=True, picture="pieces.png")
ref = reference(model, {"part/face": ["s0", "s2"]})  # the skin of the face, then ears and neck

head = match("nelly", ref, library)  # the start head `head.start_nelly`
kata.save(head, "Mine.kata", cache="none")
kata.sheet({"ref": ref, "mine": head[SKIN]}, THREE, overlay=("ref", "mine")).save("compare.png")
```

- Pieces are chosen as `{part: pieces}`: numbers of `list_pieces`, "s0" and so on if you asked for `seams`, or `None` for the whole part.
- **Take** all skin of the face, both sides of the ears, and the neck. **Leave out** lashes, brows, eyeballs, the cup behind the lids, teeth and the lining of the mouth. The eyes and the mouth have to be holes: `match` goes by their rims.
- Put the face first, because the nose and chin are looked for there. Anything more than 45 mm below the chin is dropped.
- Choose the start head by the shape of the face and the skull. Small differences go away, another kind of head does not.
- A collar in place of a neck: `match(..., free=("neck",))`. Eye openings that are not clean: draw both lids and give them as `lids`. See [one line after the reference](references/shape.md#one-line-after-the-reference).

A start head is a recipe asset `head.start_<name>` that fills the slot `start/cage`, with a `subd_fit` step called `<name>`. Its lines need the names that `head_match.py` uses, and the library an algorithm `head.skin`. If you have one that is built another way, use the next section.

## With a head of your own

Any all-quad head that is the same on both sides will do, for example one you modeled or one with a free license. Put it into a library and into the slot `start/cage` as `make` does with `blank_head()`. Name its main lines with `mesh.tag_region(cage, "jaw.L", line=point_ids)`. Loops round the eyes and the mouth matter most. Then go on as in the example.

If the rim of an eye or the mouth has to land exactly, draw that line on a picture of the reference with `Picture.points_at` and `surface.curve_trace`, and give it to `subd_fit` in `settings["curves"]`.

## Correct what still looks wrong

```python
def move(x):  # (n, 3) places in metres, returns where they go
    x = x + near(x, (0.08, 0.08, -0.03), (0.014, 0.014, 0.02)) * [-0.004, 0, 0]  # top of the ear 4 mm in
    return x + near(x, (0, 0.02, 0.045), (0.012, 0.006, 0.02)) * [0, 0, 0.0005]  # lower lip 0.5 mm out


head = adjust(head, move)
```

Read the places off a picture with `look={"shader": "clay", "grid": True}`, which is in millimetres. `near` is 1 at its middle and fades over its reach. Keep the reach several times larger than the move, or the face folds. Calls add up, and the recipe stays short. More ready moves are in [shape.md](references/shape.md).

## Judge it

Read [how to compare](../kata/references/compare.md). On a head, look at it in this order:

1. The front at a face width of about 150 pixels. Is it the same kind of person?
2. 45°, where most faces fail: how much of the far eye shows, and whether the cheek sticks out too far.
3. The side: forehead, root and tip of the nose, lips, chin.
4. From below and above, and 135° from behind: under the chin, the roots of the ears, the lids.
5. Open the saved recipe with `cache=False` and check `mesh.intersecting_faces`. What touches inside closed lips is fine. What shows at the corner of an eye or an earlobe is not.

What usually goes wrong, and where to look, is in [check.md](references/check.md).
