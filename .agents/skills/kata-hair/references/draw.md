# Drawing hair

Scripts use millimetres and degrees: +Y up, the face looks along +Z, the character's left is +X.

## The head to draw on

```python
import sys
from pathlib import Path

KATA = Path("path/to/kata")
sys.path += [str(KATA / ".agents/skills" / name / "scripts") for name in ("kata-head", "kata-hair")]
import kata
from head_kit import start
from lines import Scalp, apply_layer, axis, stroke

library = kata.Library(KATA / "library")
c = start(library)  # the head of Nelly, smooth in "head/skin"; start(library, "head.start_haniel") opens another
rim = [(0, 32), (45, 25), (90, 0), (135, -30), (180, -46)]
scalp = Scalp(c["head/skin"], center=(0, 115, -35), rim=rim)
```

`center` is a place in the middle of the skull. `rim` is the hairline from the forehead over the ear to the nape. Each of its places is a direction from `center`: first degrees from the front (90 is the character's left), then degrees up. These numbers fit the start heads roughly. Check them: `scalp.on(0, 32)` is where the hair of the forehead begins, in millimetres.

- `scalp.on(azimuth, elevation, lift)` is a place on the head, or `lift` above it.
- `scalp.along(start, end, lifts)` is a line over the head from one direction to another.
- `scalp.fall(azimuth, y, lift)` is a place for hair that hangs. `scalp.hairline(count, side)` gives directions evenly along the hairline.
- `axis(points, radii, out)` gives places round the shaft of a ponytail.

## Which tool

| You see | Use |
| --- | --- |
| Any lock | Three lines: `stroke`, then `apply_layer` |
| A large smooth part with shallow grooves | Several locks of three lines that [share their edges](#large-parts-locks-that-share-an-edge) |
| A braid, a spiral, a knot, which repeat along one line | `curve.curve_braid`, `curve.curve_helix` or `curve.curve_knot`, then `hair.hair_cards` |

Look at the reference from the front, the side, behind and above with fixed cameras, one set for the head and one for the whole length. Note the parting, the widest place, the eye line, where locks cross and where the groups of tips end. Most of all, note the large parts: from which line to which line each one runs, how many locks it has, and where they come apart.

## One lock

This one hangs over the forehead:

```python
path = [scalp.on(-2, 54, -3), scalp.on(1, 38, 5), scalp.on(4, 22, 6), scalp.on(4, 5, 6), scalp.on(-1, -10, 5)]
lock = stroke(path, width=24, height=6, out=(0, 0.8, 0.6), bias=[-0.3, -0.1, 0.3], roll=[0, 6, -8])
c = apply_layer(c, "key", {"forelock": lock})
worn = {"head": c["head/skin"], "hair": c["hair/key"]}
kata.sheet({"lock": worn}, {"front": (0, 0), "turn": (40, 5), "side": (90, 0)}).save("lock.png")
```

- The root begins 3 mm inside the head. A fringe lies 5 to 6 mm off the forehead: nearer, its underside cuts into the skin, and much farther, it looks like a visor from the side.
- One number for `width` or `height` narrows by itself at both ends. A list is spread evenly along the lock, and then the ends are up to you.
- `bias` moves the crest to one edge, and `roll` turns the lock slowly. Without both, all locks look like leaves of one plant.
- `emerge(lock, 0.15)` keeps a lock thin until it comes out from under its neighbour. To move part of a finished lock, [edit its lines](../SKILL.md#change-one-lock). `Scalp.clear` lifts what lies in the head.

If Kata says that a section twists or a crest is outside the rims, it names a pair and a station. The pair is the number in `sorted(locks)`. Two points are usually too close to each other, or the path turns back near the root.

## Large parts: locks that share an edge

The back of a head, hair combed back, a bob or a wide fringe looks like one smooth surface with a few shallow grooves. It is a row of locks from one line to another, and two neighbours have one edge between them. Draw that edge once, as `back/edge/3`, and let the last places of both locks branch from it. Here the locks run from the hairline all round to a tie behind:

```python
import numpy as np
from kata.algorithms import hair

tie = (180, 22)  # the direction of the tie
shaft = axis([scalp.on(*tie, 14), scalp.on(*tie, 50)], radii=7, out=(0, 1, 0))  # where the ponytail begins
ring = scalp.hairline(25, side=-1)[::-1] + scalp.hairline(25)[1:]  # once round, from the nape over the right side


def line(i, lift):
    """From place `i` of the hairline over the head and into the tie, in metres."""
    over = scalp.along(ring[i], tie, [-3, *[lift] * 6])[:-2]
    angle = 180 - 7.5 * i
    return np.vstack([over, shaft(0, angle, 1), shaft(1, angle, 0.5)]) / 1000


cuts = [0, 3, 8, 12, 15, 20, 23, 27, 33, 36, 41, 44, 48]  # where one lock ends and the next begins
guides = {}
for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
    edge, after = f"back/edge/{k}", f"back/edge/{(k + 1) % (len(cuts) - 1)}"  # the last lock meets the first
    guides[edge] = {"points": line(a, 7)[:-1].tolist()}
    guides[f"back/{k}/A"] = {"parent": edge, "points": line(a, 7)[-1:].tolist()}
    guides[f"back/{k}/B"] = {"parent": after, "points": line(b, 7)[-1:].tolist()}
    guides[f"back/{k}/T"] = {"points": line((a + b) // 2, 9 + k % 3).tolist()}
c = c.apply(hair.hair_guides, "rails/sheets", id="sheets_draw", guides=guides)
grooves = {"back/edge/3": [0, 0.001, 0]}  # one groove 1 mm deeper, in metres from the root to where the locks part
rails = kata.Live("rails/sheets")
c = c.apply(hair.hair_sheet, "hair/sheets", id="sheets_loft", rails=rails, pairs="named", groove_m=grooves)
worn = {"head": c["head/skin"], "hair": c["hair/sheets"]}
kata.sheet({"tied": worn}, {"turn": (30, 10), "side": (90, 0), "behind": (150, 15), "above": (180, 60)}).save(
    "tied.png"
)
```

- **Names.** `back/3/A`, `back/3/B` and `back/3/T` are the lines of one lock. Each has the same number of places, those on the shared edge included.
- **Height.** Keep the edges 7 to 8 mm above the head and the crests 2 to 4 mm above the edges. The underside of a lock is flat from edge to edge, so lower edges let the skin through.
- **Roots** go 3 mm into the head, along the line where the part begins, or under another part. A root halfway down a smooth part is the first thing one sees. `exposed_roots` in `c.report("sheets_loft")` names those with nothing over them. Give the layer above as `cover`, and look from above too.
- **Ends.** They end together on a line, here in the tie. The last two places lie on and in the shaft, so that the tips are inside the ponytail. Begin the locks of the tail on the same `shaft`, and wind one or two locks round it to cover the place. For hair that hangs, end the shared edge higher up and give each of the two neighbours its own places from there on, and tips of different length. They narrow to a point by themselves.
- **Widths.** Vary them in `cuts`, and the heights, or it looks like a pumpkin.
- **To move a shared edge**, use [curve_edit](../SKILL.md#change-one-lock) on `rails/sheets` with `edits={"back/edge/3": {"move_m": [[0, 0, 0, 0.001]]}}`. Both crests follow. Past the fork the change fades out along both rims.

## In which order

1. **Large parts.** The back, the crown, the sides, the mass of the fringe: each a row of locks with shared edges. Look at the whole form before you go on. If it is wrong here, no lock on top will save it.
2. **Key locks.** The few that people remember, drawn one by one over the large parts. For a fringe, set three main tips against the eye line first. Leave gaps, and let sides of the parting cross a little at different heights. Each runs narrow under its neighbour for a while, comes out, rises and then widens.
3. **Fine.** A few thin locks that leave a large one and end away from it. If both ends sink into the same lock, it looks like wire. Make left and right differ.
4. **Gaps.** Look from above, from below behind, and behind the ears. Only where the scalp shows, put a short lock close to the head under the others. Do not line the whole head first.

Look after every step. Name locks by place and side (`side3.L`): a good review needs names.

## Where locks cross

Decide first which curve has to run through, and which gap has to stay open. Then decide who lies over whom, and for how long. At a parting, put one side lower in depth. If you only narrow both, an X stays. When you bend a large lock, the thin ones that leave it have to follow.

## Braids (`curve.curve_braid`)

Unlike `lines.py` (mm), `kata.algorithms.*` steps take metres. Author an unbranched spine curve first, weave strands with `curve.curve_braid`, and sweep the woven curves with `hair.hair_cards`.

By default, the braid follows the spine's `curve_width` (2 cm if absent). Pass `width_m` to override `curve_width` with a uniform total braid width in metres—it scales crossing pitch, lateral weave amplitude, and individual strand widths together, without scaling `curve_thickness` (on narrow braids, also reduce `curve_thickness` or increase `depth_m` if `braid_report["warnings"]` reports strand overlap). `taper` defaults to `0.35` (narrowing toward the tip); pass `taper=0.0` with `width_m` for an untapered braid. Pass `surface` to seat the braid onto the scalp or another mesh.

```python
from kata.algorithms import curve, hair

spine = hair.hair_guides(guides={"plait": {"points": [[0.0, 0.5, 0.0], [0.0, 0.25, 0.01], [0.0, 0.0, 0.0]]}})
strands, braid_report = curve.curve_braid(spine, pattern="three_strand", width_m=0.05, taper=0.0)
braid_mesh, cards_report = hair.hair_cards(strands)
```

## Lay out a row

Use `surface_trace_guides` for the path between crosswise lines. Use `surface_grid_curves` when a grid already
defines the surface of a garment or ribbon. Start with two lines running across the flow, in matching directions. Give XYZ points in metres, a fitted curve,
a single point or a line name on the support. If the head has no named hairline, pick a few points with
`Picture.points_at`. A rough line read from an image works. Give a third line at the widest place if the shape
matters more than following the support.

```python
from kata.algorithms import hair, surface

part = [[0, 0.205, 0.008], [0, 0.214, -0.04], [0, 0.202, -0.078]]
crown = [[0.055, 0.19, 0.034], [0.072, 0.182, -0.037], [0.048, 0.177, -0.094], [0, 0.173, -0.116]]
widest = [[0.086, 0.115, 0.044], [0.104, 0.116, -0.037], [0.07, 0.112, -0.107], [0, 0.105, -0.14]]
hem = [[0.075, 0.043, 0.041], [0.093, 0.008, -0.03], [0.048, 0.021, -0.085], [0, 0.035, -0.104]]
rows = {
    "back.L": dict(
        start=part,
        through=[crown, widest],
        end=hem,
        count=7,
        widths=[2, 1, 3, 1, 2, 3, 1],
        over="next",
        width_overlap=1.3,
        asymmetry=0.15,
    )
}
c = c.apply(surface.surface_trace_guides, "lines", id="trace", surface=kata.Live("head/skin"), rows=rows, mirror=True)
c = c.apply(hair.hair_sheet, "hair/rows", id="loft", rails=kata.Live("lines"), pairs="named")
c = c.revise("trace", rows={"back.L": dict(rows["back.L"], count=9)})
```

- For a smooth run, omit `over` and `width_overlap`. `split_u` sets where each seam opens. The free ends narrow in
  width and thickness together. To keep a cut edge, give `split_u=1` and `tip="blunt_cap"`.
- For overlapping strips, use `over="next"` or `"previous"` to seat each rim on its neighbour. The order survives a count change.
  The tilt stays local, including around a closed hem. Use `accents=False` to give all crests the same relative rise.
- Without `through`, use `smooth_radius_m` on the trace step to soften small bumps on the support. In a row,
  set `lift_profile` in metres and `detach_u` where it should leave the support.
- Inspect the parting from above and the joins from below. Vary spacing, release and thickness before adding fine
  strands. Keep changes on the named guides so the live loft follows them.
- A [hand edit](../SKILL.md#change-one-lock) to one strip or its rim leaves the shared part fixed. To move
  both neighbours, name their [common edge](#large-parts-locks-that-share-an-edge).

## Read a drawing from finished strips

Select the finished hair, aligned to the support, keeping its original seams. Here the input is the
previous example's mesh. Substitute your own geometry. For an upright style put the start towards +Y.
Keep the fitted drawing as the first step. Add each hand correction between the trace and the loft.
Here the body grows 15% wider and lifts 2 mm. Its tip swings out 8 mm. Other strips keep their positions.

```python
from kata.algorithms import curve

_, read = surface.extract_strands(c["hair/rows"], surface=c["head/skin"], root_direction=(0, 1, 0), samples=20)
demo = c.apply(surface.surface_trace_guides, "fit", id="trace_fit", surface=kata.Live("head/skin"), rows=read["rows"])
moves = [[0, 0, 0, 0], [0.5, 0, 0.002, 0.001], [1, 0.008, 0, 0]]
edits = {"row0/0": {"move_m": moves, "width_scale": [1, 1.15, 1]}}
demo = demo.apply(curve.curve_edit, "fit", id="lift_tip", curves=kata.At("fit"), edits=edits)
demo = demo.apply(hair.hair_sheet, "locks", id="locks", rails=kata.Live("fit"), pairs="named")
```

First inspect `read["unresolved"]` and choose a strip by name. Each move gives the length fraction
and XYZ shift in metres. Shared sections stay put. Undo just this correction with
`demo = demo.remove("lift_tip")`. To read the same selection again, call `demo.revise("trace_fit", rows=fresh["rows"])`.
The edit follows a change of sampling. If the strips change order or membership, check which strip
the name now selects. When saving a preset, start from a separate aligned head so that only
the fitted rows and edit steps remain.

For long strips, add `row_spacing_m=0.04` when reading to get more stations.
Use `read["repairs"]` to find a strip, the affected interval from root to tip, its maximum
error in metres and whether a rim folds back. A large local error keeps the strip editable.
Only poor fits without a usable strip layout are omitted. `topology` identifies pieces
read by tracing paired triangles and those needing geometric sections.

Check `joined`, `tucked` and `crossed` for measured contacts. Use `tuck_m` for the distance under
the upper strip along a measured border. Coverage needs an aligned support.
For a head with gaps, call `read = close_slits(reference, skin, read)`
from `lines` before tracing. Use the same `step_m` on the helper and on the live trace. Its `rows` include individual inner locks listed in `inner`. Review `openings` from
the reported angles on the finished loft and inspect the inner rows on their own. Keep intentional
openings. An inner lock is a separate row you can remove before replaying the trace.

`read["openings"]` lists the widest remaining gaps first, including gaps too wide for an inner lock.
Isolated hits live in `specks`. For a gap, pick a strip from `pair`.
Use its `u` interval to place the bend. Each strip is measured from its own root to its tip.
`width_m` is the maximum estimated gap across the flow in the sampled views. Check `seen_from`
before using this distance. At shallow angles a depth change can look like a gap.

Before editing, compare the finished loft against the source with
`surface.coverage_raycast(skin, locks, reference=reference, read=read, loft=loft_report)["fit"]`.
Check the roots, exposed skin and layer changes in matching views. A fork can yield multiple strips.
Change `count` to redistribute a row. Keep a copy of the unedited drawing.

## Lay one strip on another

Use this for a wandering edge where two strips cross, or a rim that stands away from the strip
beneath it. In a new drawing, give `over=[[0, 1], [1, 2]]` in the row to lay 0 over 1 over 2.
On a fitted drawing the inferred order is a suggestion in `read["over"]`. Inspect it first.

```python
survey = curve.curve_strip_contacts(demo["fit"], over=read["over"], clearance_m=0.0006)
print(survey["contacts"][:5])
```

`contacts` lists the largest distances first. A negative `gap_m` means the rim goes through the
strip named by `under`. A positive one means it floats above. Look at the interval `u` on the named
rim in a grazing view. Leave hidden roots and intentional gaps alone. Check the order against
the picture. Use the full rim name `row0/0/B` to hold A fixed, or `row0/0` for both rims.

Put all chosen pairs in one call. Each rim lands on the new position of its neighbour.
Here the first two contacts stand in for your selection.

```python
chosen = [(hit["rim"], hit["under"]) for hit in survey["contacts"][:2]]
plan = curve.curve_strip_contacts(demo["fit"], over=chosen, clearance_m=0.0006)
if plan["edits"]:
    seated = demo.apply(curve.curve_edit, "fit", id="seat", curves=kata.At("fit"), edits=plan["edits"])
    print(plan["moved_m"], plan["crossings"], plan["warnings"])
    original = seated.remove("seat")
```

For a tip meant to lift away, set `free_from=0.8` to keep the last fifth. Compare the live loft
from above and from the side. Check the opposite edge, the parting and the ends. Use
`close_slits` for a hole with no strip underneath.

## Close a long gap

`close_slits` returns a proposed `edits` mapping on each remaining opening. Check the gap in a
listed `seen_from` view and try one proposal at a time. The proposal moves a facing rim or its
named shared edge. The fractions in `move_m` follow that line. The two `u` intervals follow the
strip centres, which can have different lengths.

To inspect an existing loft after a hand edit, use its current guides and loft report.
Here `demo` already contains the trace, the tip edit and the live loft from above.

```python
fit = surface.coverage_raycast(
    c["head/skin"],
    demo["locks"],
    reference=c["hair/rows"],
    read=read,
    loft=demo.report("locks"),
    guides=demo["fit"],
    view_pitch_m=0.0015,
)["fit"]
gap = next((g for g in fit["openings"] if g["edits"]), None)
if gap:
    closed = demo.apply(curve.curve_edit, "fit", id="cover", curves=kata.At("fit"), edits=gap["edits"])
    changed = closed.report("cover")["changed_lines"]
```

Compare `closed["locks"]` with `demo["locks"]` at the same angles. An empty `edits` means there
is no movable interior station. If the proposed rim or direction is wrong, pick just outside
the opening on each side with `board.pick(x, y)["regions"]`. Check halfway along the gap and
again near the root. Picking through the hole can select a lock on the far side. Adjust the
world offsets in metres or choose the other rim. A shared edge moves both neighbours.
Remove this step alone with `closed.remove("cover")`.
