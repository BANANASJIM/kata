---
name: kata-hair
description: Draw layered anime hair with Kata, each lock as three lines, and review it. Use for fringes, bobs, long hair, ponytails, braids, partings and single strands, to change one lock, and to find bare scalp, floating locks and hair inside the head.
---

# Draw hair

Each lock is three lines from root to tip: two edges, and the crest between them. Draw the large parts first, as rows of locks side by side, then the few locks that people remember, then the fine ones. You draw the lines, and Kata makes the surface.

## Run this first

It needs no files of yours. Let `KATA` be the folder of your clone. Run it in an empty folder:

```sh
pixi run --manifest-path "$KATA/pixi.toml" python "$KATA/.agents/skills/kata-hair/scripts/hair_demo.py" out
```

- `out/whole.png` is the style: a high ponytail with two braids after Changli from Wuthering Waves, the recipe [`hair.start_changli`](../../../library/README.md).
- `out/layers.png` shows it grow layer by layer. It was drawn from the head outwards, with a whole layer of short hair below. In your own you [lay the large parts first](references/draw.md#in-which-order) and need short hair only where the scalp would show.
- `out/swept.png` shows it again after one lock of the fringe was swept aside, and `out/swept.kata` is that recipe.
- `out/checks.txt` lists locks that go into the head or touch nothing. Roots go into the head on purpose.

## Everything is a lock

Build all hair from locks: the layer next to the head, the fringe, a ponytail, a braid, the loose strands. Do not begin with a cap, a cage or one wide sheet and cut it up, not even as a step in between. It comes out as a helmet or a tube, and no lock can be changed by itself. If the hair of a reference is one welded piece, draw the locks that you see in it. A large smooth part, such as hair combed back to a tie, is a row of [locks that share their edges](references/draw.md#large-parts-locks-that-share-an-edge).

## Draw your own

Open the style and change it lock by lock, or draw on a head of your own. Import [lines.py](scripts/lines.py) for both. `turned_up` in [hair_demo.py](scripts/hair_demo.py) changes a lock, and [draw.md](references/draw.md#one-lock) makes one from nothing.

- **To draw**, read [draw.md](references/draw.md). It opens a head, draws a lock on it, and combs hair back to a tie.
- **To review**, read [review.md](references/review.md). Someone who did not draw it should do this, with the pictures first and the explanations later.
- **With a reference**, look at it from the same cameras and draw your own lines. You may measure it, but do not copy its points, cards or UVs. [How to compare](../kata/references/compare.md) has the details. The curves in your recipe are always your own lines.

## Change one lock

For a [fitted row](references/draw.md#read-a-drawing-from-finished-strips), use `finish_lock` to move or narrow one strip in a removable step. For a drawn layer, use `revise_lock` as below.

```python
import sys
from pathlib import Path

KATA = Path("path/to/kata")
sys.path.append(str(KATA / ".agents/skills/kata-hair/scripts"))
import kata
from lines import read_lock, revise_lock, shift

library = kata.Library(KATA / "library")
c = kata.Character(library).use(library.get("hair.start_changli"), id="style")
lock = read_lock(c, "outer", "heart")  # A and B are the edges, T is the crest, in mm
a, b, t = shift((lock["A"], lock["B"], lock["T"]), [(0.5, 0, 0, 0), (1, 20, 6, 0)])  # the tip 20 mm to the left
c = revise_lock(c, "outer", "heart", A=a, B=b, T=t)
```

All other locks stay as they are. Locks in a row [share their edges](references/draw.md#large-parts-locks-that-share-an-edge): there, one edge is changed once for both neighbours. The layers are `inner`, `middle`, `outer` and `fine`. A wrong name is answered with the nearest right ones.

## Where the method comes from

The three lines and the narrow roots follow [three-line-hair](https://github.com/YILING0013/three-line-hair) by YILING0013 (MIT, © 2026 three-line-hair contributors). The scripts here are our own and use Kata alone.
