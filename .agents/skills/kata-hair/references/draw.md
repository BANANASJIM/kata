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
- `emerge(lock, 0.15)` keeps a lock thin until it comes out from under its neighbour. `shift` moves a part of it. `Scalp.clear` lifts what lies in the head.

If Kata says that a section twists or a crest is outside the rims, it names a pair and a station. The pair is the number in `sorted(locks)`. Two points are usually too close to each other, or the path turns back near the root.

## Large parts: locks that share an edge

One path can run down the middle of two strips and fork near the end. The two children
start one station past their shared parent. All three paths in each lock have the same
station count, including the shared section. Here the shared path is `back/edge/1`.

```python
from kata.algorithms import hair

guides = {
    "back/edge/1": {"points": [[0, .18, -.10], [0, .14, -.13], [0, .09, -.14]]},
    "back/0/B": {"parent": "back/edge/1", "points": [[-.004, .05, -.14], [-.02, .01, -.12]]},
    "back/1/A": {"parent": "back/edge/1", "points": [[.005, .05, -.14], [.02, .02, -.12]]},
}
for i, side, x in [(0, "A", -.04), (1, "B", .04)]:
    end = guides[f"back/{i}/{'B' if i == 0 else 'A'}"]["points"][-1]
    guides[f"back/{i}/{side}"] = {"points": [[x,.18,-.10],[x,.14,-.13],[x,.09,-.14],[x,.05,-.14],end]}
    guides[f"back/{i}/T"] = {"points": [[x/2,.18,-.105],[x/2,.14,-.137],[x/2,.09,-.147],[x/2,.05,-.144],end]}
c = c.apply(hair.hair_guides, "branches", id="draw", guides=guides)
c = c.apply(hair.hair_sheet, "tied", id="join", rails=kata.Live("branches"), pairs="named")
kata.sheet({"joined": {"hair": c["tied"]}}, {"back": (180,0), "turn": (145,10)}).save("tied.png")
```

Move the parent once to change both neighbours. To change a tip, move its three endpoints together.
Use `groove_m={"back/edge/1": [0, .001, 0]}` on the loft to fade a one-millimetre groove at both ends.
Pass the overlying mesh as `cover` to check which roots still show. Inspect `exposed_roots` and look
from above, using stored normals for the join.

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

part = [[0, .205, .008], [0, .214, -.04], [0, .202, -.078]]
crown = [[.055, .19, .034], [.072, .182, -.037], [.048, .177, -.094], [0, .173, -.116]]
widest = [[.086, .115, .044], [.104, .116, -.037], [.07, .112, -.107], [0, .105, -.14]]
hem = [[.075, .043, .041], [.093, .008, -.03], [.048, .021, -.085], [0, .035, -.104]]
rows = {"back.L": dict(start=part, through=[crown, widest], end=hem, count=7,
                       widths=[2, 1, 3, 1, 2, 3, 1], over="next", width_overlap=1.3, asymmetry=.15)}
c = c.apply(surface.surface_trace_guides, "lines", id="trace", surface=kata.Live("head/skin"), rows=rows, mirror=True)
c = c.apply(hair.hair_sheet, "hair/rows", id="loft", rails=kata.Live("lines"), pairs="named")
c = c.revise("trace", rows={"back.L": dict(rows["back.L"], count=9)})
```

- For a smooth run, omit `over` and `width_overlap`. `split_u` sets where each seam opens. The free ends narrow in
  width and thickness together. To keep a cut edge, give `split_u=1` and `tip="blunt_cap"`.
- For overlapping strips, use `over="next"` or `"previous"` to tilt each strip over its neighbour. The order survives a count change.
  The tilt stays local, including around a closed hem. Use `accents=False` to give all crests the same relative rise.
- Without `through`, use `smooth_radius_m` on the trace step to soften small bumps on the support. In a row,
  set `lift_profile` in metres and `detach_u` where it should leave the support.
- Inspect the parting from above and the joins from below. Vary spacing, release and thickness before adding fine
  strands. Keep changes on the named guides so the live loft follows them.
- Edit a shared edge once with `shape.offset` on the lines slot before lofting. For example,
  `shape.offset(rails, ids="back/edge/3", delta=[0, 0, .001], frame="world")` moves both neighbours.
