# Drawing hair

Scripts use millimetres and degrees: +Y up, the face looks along +Z, the character's left is +X.

## Which tool

| You see | Use |
| --- | --- |
| A lock whose two sides and crest run differently | Three lines: `stroke`, then `apply_layer` |
| One line with an even cross section, or a fork | `hair.hair_guides`, then `hair.hair_cards` |
| A large sheet that only splits towards the tips | `hair.hair_canopy` |
| A braid, a spiral, a knot | `curve.curve_braid`, `curve.curve_helix`, `curve.curve_knot` |

Look at the reference from the front, the side, behind and above with fixed cameras, one set for the head and one for the whole length. Note the parting, the widest place, the eye line, where locks cross and where the groups of tips end.

## One lock

```python
import kata
from lines import apply_layer, stroke

lock = stroke(
    [(0, 164, 31), (3, 148, 57), (10, 112, 67), (8, 86, 64), (-3, 65, 58)],
    width=24,
    height=7,
    out=(0, 0.7, 1),
    bias=[-0.3, -0.1, 0.3],
    roll=[0, 8, -10],
)
c = apply_layer(kata.Character(kata.Library("library")), "front", {"forelock": lock})
kata.sheet({"lock": c["hair/front"]}, {"front": (0, 0), "side": (90, 0)}).save("lock.png")
```

- One number for `width` or `height` narrows by itself at both ends. A list is spread evenly along the lock, and then the ends are up to you.
- `bias` moves the crest to one edge, and `roll` turns the lock slowly. Without both, all locks look like leaves of one plant.
- `Scalp` gives places on the head: `on(azimuth, elevation, lift)`, `fall(azimuth, y, lift)` for hair that hangs, `hairline(count, side)`. `axis(points, radii, out)` gives places round the shaft of a ponytail.
- `emerge(lock, 0.15)` keeps a lock thin until it comes out from under its neighbour. `shift` moves a part of it. `Scalp.clear` lifts what lies in the head.

If Kata says that a section twists or a crest is outside the rims, it names a pair and a station. The pair is the number in `sorted(locks)`. Two points are usually too close to each other, or the path turns back near the root.

## From the head outwards

1. **Inner.** Short locks close to the head. They should already pass for short hair, with no skin between them. Spread the roots along the parting. If all start at one point, you see a star from above.
2. **Middle.** The mass and its direction. Each lock runs narrow under its neighbour for a while, comes out, rises and then widens.
3. **Outer.** The locks people remember. For a fringe, set three main tips against the eye line first. Leave gaps, and let sides of the parting cross a little at different heights.
4. **Fine.** A few thin locks that leave a large one and end away from it. If both ends sink into the same lock, it looks like wire. Make left and right differ.

Look after every layer. Name locks by place and side (`side3.L`): a good review needs names.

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

## From a common edge to separate tips

For a pair of neighbouring locks, give the shared section once to `hair.hair_guides` as `back/edge/3`.
Give the two continuations `back/2/B` and `back/3/A` that guide as `parent`, beginning just past the fork.
Keep the same number of stations on each full path, counting the shared part once.
Use `hair.hair_sheet(rails, pairs="named", groove_m={"back/edge/3": [0, .001, 0]})`.
The groove fades at both ends. Pass the overlying mesh as `cover` to check which roots still show.
Look at `report["exposed_roots"]` and the picture from above. Use stored normals to inspect the join.
