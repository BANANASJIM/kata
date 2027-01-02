# Drawing hair

Scripts use millimetres and degrees: +Y up, the face looks along +Z, the character's left is +X.

## Which tool

| You see | Use |
| --- | --- |
| A lock whose two sides and crest run differently | Three lines: `stroke`, then `apply_layer` |
| One line with an even cross section, or a fork | `hair.hair_guides`, then `hair.hair_cards` |
| A large smooth part with shallow grooves | Several locks of three lines that [share their edges](#locks-that-share-an-edge) |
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

## Locks that share an edge

Hair that is combed back, or the back of a head, looks like one smooth surface with a few shallow grooves. It is a row of locks. Let edge B of each be edge A of the next, from the hairline to the tie or to where they part, and make the grooves with the height of the crests alone:

<!-- shared edges -->

```python
import numpy as np
import kata
from lines import apply_layer

down = np.linspace(0.3, 2.2, 9)  # from the crown to the nape


def line(angle, height):
    """A line down the back of a round head, some millimetres above it."""
    r = 95 + height
    return np.stack([r * np.sin(down) * np.sin(angle), 110 + r * np.cos(down), -r * np.sin(down) * np.cos(angle)], 1)


edges = [line(angle, 0) for angle in (-0.6, -0.25, 0, 0.35, 0.6)]
crests = [line(angle, height) for angle, height in ((-0.4, 5), (-0.15, 3), (0.2, 6), (0.45, 4))]
locks = {f"back{i}": (edges[i], edges[i + 1], crest) for i, crest in enumerate(crests)}
c = apply_layer(kata.Character(kata.Library("library")), "outer", locks)
kata.sheet({"back": c["hair/outer"]}, {"behind": (180, 0), "above": (140, 30)}).save("back.png")
```

- Vary the widths and the heights, or it looks like a pumpkin.
- Each lock still narrows at its tip, and the gaps open there. Run locks that end in a tie on into it, so that no tip shows on the head.
- To move a shared edge, change it in both locks: B of the one and A of the other.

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
