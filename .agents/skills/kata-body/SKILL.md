---
name: kata-body
description: Fit a smooth mannequin body, a hand or a foot to a reference with Kata, keep it as editable curves, and weld hands and feet to the body. Use for proportions, arms, legs, hands, feet and bodies under clothes. Static shapes only.
---

# Make a body, a hand or a foot

Open a body that comes with Kata and move its lines, or pull a start onto your reference. Either way you get a recipe of curves that you can change.

**Two rules for every body.** It is a plain mannequin: smooth at the chest and between the legs, without details there. The scripts keep both places plain, whatever the reference shows. And take only clearly adult characters as a reference.

## Run this first

It needs no files of yours. Let `KATA` be the folder of your clone. Run it in an empty folder:

```sh
pixi run --manifest-path "$KATA/pixi.toml" python "$KATA/.agents/skills/kata-body/scripts/body_demo.py" out hand foot
pixi run --manifest-path "$KATA/pixi.toml" python "$KATA/.agents/skills/kata-body/scripts/body_demo.py" out body
```

A hand or a foot takes about 15 seconds, the body about a minute. Each part leaves a picture and a recipe in `out`. From top to bottom the picture shows the start, the goal, the result, and the outlines of the last two on each other. The red piece of forearm or shin is beyond the end of our part. That is no error.

The start is the body after Daffodill, and the goal the one after Feixiao. Both come with Kata, and the goal is given as bare triangles, like a model from elsewhere. Her chest stays plainer than the goal, by the first rule above.

## Start from a body that is there

Without a reference, open one of the [base models](../../../library/README.md) and change a line. `body.start` is the one after Daffodill, `body.start_zhuang` has longer arms and legs, `body.start_feixiao` is sturdier.

```python
from pathlib import Path

import kata
from kata.algorithms import surface

library = kata.Library(Path("path/to/kata") / "library")
body = kata.Character(library).use(library.get("body.start"), id="start")
waist = surface.subd_curves(body["body/cage"], ["waist.L", "waist.R"])["curves"]
for line in waist.values():
    for place in line["curve"]["controls"].values():
        place[0] *= 0.9  # a tenth narrower
body = body.apply(surface.subd_fit, "body/cage", id="waist", settings={"curves": waist, "reach_m": 0.15})
kata.sheet({"body": body["body/skin"]}).save("body.png")
```

Nothing farther than `reach_m` moves. `hand.start` (cage in `start/cage`) and `foot.start` (`foot/cage.L`) work the same way.

## Fit your own reference

```python
import sys
from pathlib import Path

KATA = Path("path/to/kata")
sys.path += [str(KATA / ".agents/skills" / name / "scripts") for name in ("kata", "kata-body")]
import kata
from model_parts import list_pieces, load
from part_fit import body_library, fit_limb
from take_ref import reference

library = body_library("library")  # your folder; add libraries with start hands or feet after it
model = load("my-reference.glb")
list_pieces(model)  # parts, in mm
print(model["skeleton"].names)  # joints

ref = reference(model, {"part/skin": None}, wrist=("hand.L", "index1.L", "middle1.L", "little1.L"))
hand, report = fit_limb("hand.neutral", ref, library)
print(report["clean"], report["p95"], report["max_detail"], report["angles"])
kata.save(hand, "hand.kata", cache="none")
views = {"back": (0, 0), "side": (90, 0), "palm": (165, 15)}
kata.sheet({"ref": ref.skin, "mine": hand["skin"]}, views, overlay=("ref", "mine")).save("hand.png")
```

- `hand.neutral` and `foot.neutral` have the least form of their own, so they fit most references. If one fails, try `hand.start`, `foot.start` or a [closer pose](#start-closer-to-your-character).
- A foot takes `ankle=("foot.L", "toe.L")` and `"foot.neutral"`. For a right hand or foot name the right joints and add `right=True`. You get a left one.
- Pieces are chosen as `{part: pieces}`: numbers of `list_pieces`, "s0" and so on if you asked for `seams`, or `None` for the whole part.
- The model is in metres with +Y up and faces +Z. A model without a skeleton needs `{"joints": {"wrist": [x, y, z], ...}}` beside its parts.
- The reference needs one connected skin with five separate fingers or toes, and some forearm or shin. If not, `PreflightError` says so before the slow part, with details in its `report`.

The whole body in one recipe:

```python
from body_match import fit_body

wrist, ankle = ("hand.L", "index1.L", "middle1.L", "little1.L"), ("foot.L", "toe.L")
skin = {"part/skin": None}
body, report = fit_body(
    reference(model, skin, limit={"part/clothes": None}),
    library,
    hand=("hand.neutral", reference(model, skin, wrist=wrist)),
    foot=("foot.neutral", reference(model, skin, ankle=ankle)),
    neck=(0, 1.41, -0.02),  # middle of the neck opening
    arch=0.88,  # height of the top of the gap between the legs
    elbow="lower_arm.L",  # these two only if it has clothes
    knee="lower_leg.L",
)
```

- Feet stand at y = 0, and the body is the same on both sides of x = 0. The arms may be anywhere from 15° off the trunk to straight out.
- Skin you can see goes into the first selection. Clothes go into `limit`: the body stays under them and never takes on their shape. Leave out belts, frills and anything that stands off.
- **For a dressed body, also name the left `elbow="lower_arm.L"` and `knee="lower_leg.L"` joint.** Clothes hide where limbs bend. The fit brings the joints of the start there first, sizes it in whole rings to the skin and under the clothes, and follows the skin last. So the start need not be close in build. What clothes hide keeps the form of the start.
- Skin under clothes stays plain, and within about 2 cm of a hem or a band, skin is followed only loosely, since clothes press into it. The same goes for about 5 cm where the skin of a model ends under clothes. Where a stocking or sleeve is as thin as skin, take it as skin: as clothes, it leaves the limb a few millimetres too slim. Loose sleeves leave the arm as strong as that of the start.
- **Another start:** `start="body.start"`, or any other whole body of your libraries. Without it, `fit_body` begins with `body.neutral`, which has the proportions of a real woman and the least form of its own. On bare skin it hardly matters: twenty bodies from either came within 0.5 mm on 95 % of the skin. Under clothes it does: from `body.start` waist and hips come out rounder, but the knees and ankles of Daffodill show through, and from Feixiao the lines of her belly.
- If one limb is bare and the other is dressed or squeezed by a band, the better side is used for both.
- Where one part holds both, give `classify=`, a function that returns 2 (skin), 1 (clothes) or 0 (ignore) for each face.
- A hidden hand or foot: give `reference(..., limit=..., wrist=...)` without skin. The neutral one is put there.
- `hand=("hand.kata", ref)` takes a hand that you fitted before.

## Start closer to your character

[kata-presets](https://github.com/BANANASJIM/kata-presets) has more hands, feet and whole bodies, as recipes in `library/hand.start_<name>`, `library/foot.start_<name>` and `library/body.start_<name>`. Its README shows them.

```sh
git lfs install  # needs Git LFS, https://git-lfs.com
git clone https://github.com/BANANASJIM/kata-presets.git "$KATA/../kata-presets"
```

Put its folder after your own, and name the one with the closest pose:

```python
library = body_library("library", KATA.parent / "kata-presets/library")
hand, report = fit_limb("hand.start_qin", ref, library)
```

Whole bodies go to `fit_body` as `start="body.start_miyabi"`, or open one and change it by hand.

## Change it later

```python
lines = body["body/curves"].to_plain()["curves"]  # also hand/curves and foot/curves
for name, line in lines.items():
    for p in line["points"]:
        if p[1] < 0.8:
            p[0] *= 0.97
body = body.revise("body_lines", curves=lines)  # hand_lines and foot_lines for the others
```

Where lines cross, move the point in all of them. Keep the number of points. To open a recipe later, give `kata.open("body.kata", body_library("library"))` the same folders. A head comes from [kata-head](../kata-head/SKILL.md). [kata-rig](../kata-rig/SKILL.md#put-a-head-on-it) puts it on the body and makes both move, in one call.

## Judge it

Read [how to compare](../kata/references/compare.md), then [what to look at on a body](references/look.md). In the reports:

| Report | Meaning |
| --- | --- |
| `clean` | No face of the cage or the smooth surface crosses, touches or folds. If false, see `control` and `limit`. It says nothing about the shape: a pinched thigh is clean too |
| `p95`, `max_detail` | Millimetres from the reference: 95 % of the surface, and the worst nail, tip or web. Half a millimetre and one millimetre are good |
| `surface_checks["hidden_shape"]` | `even: False`: under the clothes is a lump or dent that the start does not have. `clean` cannot see those. Look at `bulge_at_mm` and `dent_at_mm` in side light. The chest, the armpit and the nape differ most between good bodies |
| `surface_checks["elbow_off_mm"]`, `["knee_off_mm"]` | From the middle of our elbow and knee to the joints you named. Up to ten is usual, as joints do not sit in the middle of the limb |
| `angles` | Degrees between each bone and the reference. Above one or two, look from the side |
| `wrong_tip_samples` | Above 0: a finger may lie on its neighbour |
| `rollback` | `local_steps` above 0: some places folded and were taken back. Look for a dent, often at the nape of a short neck. `reverted: True`: the whole pull went wrong and you see the start, only posed |
| `regions` | `measured` and `inferred` points of a body. Clothes, the right hand and the right foot are inferred |
| `join["seams"]` | How far each side moved where hands and feet are welded, and `sharp_turns` |

If a hand or a foot fails, try a start with a closer pose: `hand.kata` from an earlier fit, or one of your library.
