---
name: kata-rig
description: Give a body made with Kata a skeleton, weights, twist and helper joints and corrective shapes in one call, put a head with its hair and eyes on it, pose it, change how a joint bends, and export it to VRM, glTF or USD. Use for joining a head to a body, rigging, skinning, binding, weight painting, posing, and elbows, shoulders, hips or knees that collapse.
---

# Rig a body or a whole character

One shared recipe, `rig.body`, makes a body of Kata move: joints down to the last finger and toe, weights, joints that keep elbows and knees from getting thin, and shapes that keep the shoulders round. It reads the named lines of the body, so it fits each body of this mesh, whatever its proportions.

## Run this first

It needs no files of yours. Let `KATA` be the folder of your clone. Run it in an empty folder:

```sh
pixi run --manifest-path "$KATA/pixi.toml" python "$KATA/.agents/skills/kata-rig/scripts/rig_demo.py" out
```

In about 30 seconds you get `out/poses.png` with seven poses, the recipe `out/body.kata`, and `body.vrm` and `body.glb`. Name another body after `out`, such as `body.start_feixiao`. The script has the turns of every pose, ready to copy.

## Rig your own

```python
from pathlib import Path

import kata

library = kata.Library(Path("path/to/kata") / "library")
c = kata.Character(library).use(library.get("body.start"), id="body")
c = c.use(library.get("rig.body"), id="rig")

arms_up = {"clavicle.L": {"z": 28}, "upper_arm.L": {"z": 101}}
body = kata.posed(c, turns=arms_up, mirror=True)["body/skin"]
kata.sheet({"arms up": body}, {"front": (0, 0), "behind": (150, 8)}).save("arms_up.png")
kata.save(c, "body.kata", cache="none")
```

`rig.body` reads the cage in `body/cage`, adds weights and corrective morphs to it, and writes `skeleton`, `drivers` (twist and helper rules) and four `pose_driver` slots (`rig/shoulder.{L,R}`, `rig/hip.{L,R}`). The smooth surface in `body/skin` takes over the weights by itself. If your cage is in another slot, say so: `c.use(library.get("rig.body"), id="rig", outer={"body/cage": "my/cage"})`.

To give the body a head as well, do not use `rig.body` but go on to [the next part](#put-a-head-on-it).

Change the shape of the body first, and the joints go to the right places. Later, put the change before the rig: `c.insert(surface.subd_fit, "body/cage", before="rig", id="waist", settings=...)`.

## Put a head on it

Open a body and a head, or a hairstyle that brings its head along, and let [whole.py](scripts/whole.py) do the rest:

```python
import sys

sys.path.append("path/to/kata/.agents/skills/kata-rig/scripts")
from whole import LOOK_LEFT, in_pose, whole

c = kata.Character(library).use(library.get("body.start"), id="body")
c = c.use(library.get("hair.start_changli"), id="head")
c = whole(c)  # about a minute, the first time
kata.sheet({"looks left": in_pose(c, LOOK_LEFT)}, {"front": (0, 0), "side": (90, 0)}).save("left.png")
```

`python whole.py out body.start_feixiao head.start_nelly` does this from the command line, for any two of the library. It draws seven poses and exports the character.

- **The recipe `rig.character`** moves the head onto the neck, scales it until the two open rims fit, closes the skin, and does all that `rig.body` does. The body is still `body/cage` and `body/skin`, now with the head.
- **The recipe `rig.on_head`** takes one part along that was made on the head: hair, an eyeball, teeth, a hat. `whole` uses it for every finished part without weights, so put on clothes only afterwards. The part moves in one piece. Hair is then [hung on springs](#let-hair-swing).
- **Change the face, the hair or the body** before the step `rig`, as above, and what was there goes along.
- **Something new on the head** stays at the feet until you call `c = whole(c)` again. This is so for a hat, made in `start/cage` where the head was, and for hair that came with another head: `c = whole(c.replace("head", library.get("hair.start_changli")))`. `in_pose` warns of parts that no joint moves.

**Eyes that turn come last.** Make them on the whole body, because `rig.character` makes the skeleton and joints that were there before are lost:

```python
from kata.algorithms import face

roles = ["sclera", "iris", "pupil", "highlight", "lid", "lid_shadow"]
c = c.apply(
    face.eye_rig,
    {"face": "body/skin", "skeleton": "skeleton", "expressions": "expression"},
    id="eyes",
    face=kata.At("body/skin"),
    skeleton=kata.At("skeleton"),
)
c = c.apply(
    face.eye_layers,
    {role: f"eye/{role}" for role in roles},
    id="eye_layers",
    face=kata.Live("body/skin"),
    skeleton=kata.Live("skeleton"),
    roles=roles,
)
look = LOOK_LEFT | {"eye.L": {"y": 15}, "eye.R": {"y": 15}}
kata.sheet({"looks left": in_pose(c, look)}, {"from there": (65, 0)}, target=(0, 1.6, 0), height_m=0.3).save("eyes.png")
```

Steps of the body are now one level down, such as `rig/body/arms`. The turns are in the table below.

## Let hair swing

`whole` does this too. It puts the layers of hair into one part, `hair/all`, and hangs it on springs with the recipe `rig.strands`. Short hair and what lies on the skull stays with the head. Hair in a single layer keeps its slot, and locks that you add later become a part of their own, such as `hair/all.2`. To hang something else, such as ribbons or a tail, give the recipe one part with named strands and say on which joint it grows:

```python
c = c.use(library.get("rig.strands"), id="bow/swing", prefix="bow", outer={"part": "bow"}, parent="chest")
```

The recipe makes a chain of joints for each bunch that hangs free, weights, balls and capsules on the body that keep it out, and springs in the slot `spring_bones`. These go into the VRM. `c.report("hair/all/swing/chains")` names the chains and the strands in each. Name locks of the left and the right `.L` and `.R`, and they never swing as one.

- **A pose shows the hair at rest in it.** See it in full swing with `kata.posed(c, turns=turns, springs={"over_s": 0.25})`, as the body stops after a quarter of a second. Add `"at_s": 0.4` for a moment later. `springs="off"` leaves the hair as it was modelled. `in_pose` takes the same.
- **Hold a chain in a place of your own** by turning its joints like any other: `turns={"spring.hair.tailBase.A.01": {"x": -30}}`. The springs leave a chain alone that `turns` names. Turn several of its joints a little to bend it.
- **Softer or stiffer:** `c.revise("hair/all/swing", stiffness=[1, 0.5])`, at the root and at the tip. The start is `[2, 1]`. Judge it in a slow step, a quick turn and a sudden stop: it should swing on for about half a second and not shake.
- **Let it hang down:** springs have no weight at first, which keeps the shape you drew. If the body bends far forward, a ponytail then stands off. `gravity=0.5` lets it fall, and it also sinks a little at rest.
- **What makes it swing:** turns of the head, the neck and the trunk. The pelvis is the `center`: its own motion counts for nothing, or long hair would trail almost level behind a walking character. So hair stays still as well when the whole body spins on the spot. `center=None` lets every motion count, for a character that stays in one place. What grows on the pelvis needs it always: a tail takes `parent="pelvis", center=None, joint_prefix="spring.body"`.
- **Other bunches:** `c.revise("hair/all/swing/chains", chains={"tail": {"strands": "tail*"}, "sides": {"strands": ["curl*", "stem*"], "count": 2}})` in place of those it found. `kata.spec("rig.cluster_chains")` has all it takes.

## Pose it

Turns are in degrees about the axes of the model: +X is the left of the character, +Y is up, +Z is the front. They count from the rest, where the arms point 57 degrees down. Each joint carries those below it. `mirror=True` turns the right side alike. Leave it out to pose one side, or write the right joint too.

| Move | Turn |
| --- | --- |
| Arm out to the side | `"clavicle.L": {"z": 5}, "upper_arm.L": {"z": 52}` |
| Arm overhead | `"clavicle.L": {"z": 28}, "upper_arm.L": {"z": 101}` |
| Arm forward | `"clavicle.L": {"y": -14}, "upper_arm.L": {"axis": [-0.87, -0.42, 0.26], "degrees": 78}` |
| Elbow bent | `"forearm.L": {"axis": [-0.84, -0.55, 0], "degrees": 120}` |
| Palm turned to the front | `"hand.L": {"axis": [0.56, -0.83, 0], "degrees": 85}` |
| Finger bent | `"finger.L.index.01": {"axis": [-0.18, -0.05, -0.98], "degrees": 78}`, then `.02` and `.03` |
| Thigh forward, knee bent | `"thigh.L": {"x": -90}, "shin.L": {"x": 90}` |
| On tiptoe | `"foot.L": {"x": 38}, "toes.L": {"x": -38}` |
| Look down, up | `"neck": {"x": 15}, "head": {"x": 25}`, and the same below 0 |
| Look to the left | `"neck": {"y": 25}, "head": {"y": 40}` |
| Head to the side | `"neck": {"z": -12}, "head": {"z": -18}` |
| Bent forward, turned, to the side | `"spine"`, `"chest"` and `"upper_chest"`, each `{"x": 12, "y": 13, "z": -9}` |

Share a turn of the head between `neck` and `head`, about one to two. Turned alone by more than 30 degrees, the head presses its chin into the neck and the skin folds below the jaw. An arm raised above level needs its collarbone: give `clavicle` about a quarter of the turn. A hand turned about the forearm turns the forearm too, as its twist joints share it. Never turn joints named `twist.*` or `corrective.*`. They follow by themselves. To write a turn for the right side yourself, keep x, and change the sign of y and z: in angles as well as in an axis.

## Put a hand on something

Do not search for the turns of an arm that should touch something. Say where the hand goes, and `kata.reach` gives the turns:

```python
hips = {
    "hand.L": {
        "at": "navel.L",  # a line of the body: kata.spec("find_lines") tells how to find one
        "toward": [1, 0, -0.2],  # on the left of it, and a little behind
        "touch": "palm.L",  # what lies there
        "along": [-0.3, -0.5, 0.8],  # where the fingers point
        "pole": [1, 0, -1],  # where the elbow points
        "gap_m": 0.008,  # how far off the skin
    }
}
turns, report = kata.reach(c, hips, turns={"clavicle.L": {"z": 4}}, mirror=True)
body = kata.posed(c, turns=turns)["body/skin"]
```

On a character with hair, add `on="body/skin"`. `turns` holds both arms, ready to change. `report["warnings"]` tells when the place is too far. Give `turns` what the rest of the body does, such as a squat or bent fingers: the places move along. A foot takes `sole.L`. Turn the thumb away from the palm, as `THUMB_AWAY` in the script does, or it goes into the skin. Of two crossed arms name the lower one first, because the other may then lie on it. The script has hands on hips, hands on knees and crossed arms.

Then look for what went in:

```python
from kata.algorithms import skin

for found in skin.limb_crossings(body, c["skeleton"], drivers=c["drivers"]):
    print(" in ".join(found["joints"]), round(found["deepest_m"] * 1000), "mm", "fold" if found["fold"] else "")
```

A `fold` is skin pressed on skin inside an elbow, an armpit or behind a knee. Finished characters have that, too. For the rest, move `at`, `toward` or `pole` a little, or give more `gap_m`. What no view shows does not matter.

## Change how a joint bends

`kata.spec(library.get("rig.body"))` lists the steps with what each is for. Change one, and only what hangs on it is worked out again:

```python
arms = c.parameters("rig/arms")
c = c.revise("rig/arms", rows=arms["rows"] | {"forearm.L": 4})  # a rounder elbow
```

| To change | Step | What to give |
| --- | --- | --- |
| Where a joint lies | `rig/joints` | the lines in `chains` between which it lies |
| How softly an elbow, wrist, knee, ankle or toe bends | `rig/arms`, `rig/legs`, `rig/feet` | `rows`: the rows of the mesh that share the bend. More is rounder |
| How far a raised arm pulls the chest and the back along | `rig/shoulders` | `widths` in `lines`, in widths of the arm |
| Where the head bends, and how softly | `rig/neck` | `lines`: the row of the neck in the middle of the bend. `rows`: how many rows blend on both sides |
| How the waist folds | `rig/trunk` | the two lines of each joint in `lines`. Farther apart is softer |
| The shape of a shoulder or a hip in a pose | `rig/shoulder_side_shape`, `rig/shoulder_up_shape`, `rig/shoulder_forward_shape`, `rig/hip_forward_shape` | `iterations` and `reach_widths`: how smooth, and how far round the limb |

`kata.spec("bind_lines")` explains `lines`, `rows`, `widths` and `helpers`. `mesh.find_lines(cage, near=[x, y, z])` tells which named lines are near a place.

A change of a weight takes about 15 seconds. Look at it in the poses that strain it, from several sides: arms up and forward for a shoulder, 120 degrees for an elbow or knee, a squat for the hips. Compare with a finished character in the same pose. Then look at a pose that it should not have changed.

## Export

```python
Path("body.vrm").write_bytes(kata.export_vrm(c, meta={"name": "Mine", "authors": ["Me"]})[0])
Path("body.glb").write_bytes(kata.export_glb(c)[0])
_, usd_report = kata.export_usd(c, path="body.usdc")  # writes body.usdc and returns (bytes, report)
```

- **VRM** keeps the weights and the twist and helper joints, which viewers of VRM 1.0 turn by themselves. The shapes of the shoulders and hips are in the file as morphs, but no viewer switches them on by itself. An arm overhead then shows a step at the shoulder.
- **glTF** has no rule by which a joint follows another. The skin of the twist and helper joints goes to the joints they follow, so elbows and knees get thinner when they bend, and a turned hand does not turn the forearm.
- **USD** keeps the twist and helper joints and all four shoulder and hip pose drivers for Kata to read back. Other programs do not run those rules. Read back and pose directly without `rest=` (USD prim names replace `/` with `_`, so `body/skin` reads back as `part/body_skin`):

```python
back = kata.io.external.read("body.usdc")[0]
body = kata.posed(back, turns=arms_up, mirror=True)["part/body_skin"]
```

The second result of each export is a report. Its `warnings` tell what changed, its `losses` what is gone.

**A VRM file rests in a T**, whatever you exported, and turns count from the rest. Give the skeleton that your turns were made for:

```python
back = kata.io.external.read("body.vrm")[0]
body = kata.posed(back, turns=turns, rest=c["skeleton"])["part/body.skin"]
```

## Another mesh

`rig.body` needs the named lines of these bodies. For a mesh from elsewhere, make the same steps with your own lines: `mesh.tag_region(cage, "elbow.L", line=...)` names one, `rig.append_chains` puts joints at the middle of lines, and `skin.bind_lines` blends between them. For clothes, or a mesh without clean rings round the limbs, take the weights of a rigged body of the same shape with `skin.transfer_weights`.
