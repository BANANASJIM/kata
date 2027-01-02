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

Open the style and change it lock by lock, or draw on a head of your own. Use [lines.py](scripts/lines.py) to draw. `turned_up` in [hair_demo.py](scripts/hair_demo.py) changes a lock, and [draw.md](references/draw.md#one-lock) makes one from nothing.

- **To draw**, read [draw.md](references/draw.md). It opens a head, draws a lock on it, and combs hair back to a tie.
- **To review**, read [review.md](references/review.md). Someone who did not draw it should do this, with the pictures first and the explanations later.
- **With a reference**, look at it from the same cameras and draw your own lines. You may measure it, but do not copy its points, cards or UVs. [How to compare](../kata/references/compare.md) has the details. The curves in your recipe are always your own lines.

## Change one lock

Use `curve.curve_edit` on the lines of a drawn layer, a row or a [fitted strip](references/draw.md#read-a-drawing-from-finished-strips).
This widens the middle by 15%, narrows the last quarter to 70% and moves the tip 20 mm left and 6 mm up.

```python
import kata
from kata.algorithms import curve

library = kata.Library("library")  # from the root of the clone
c = kata.Character(library).use(library.get("hair.start_changli"), id="style")
slot = "rails/outer"
edit = {"move_m": [[0.5, 0, 0, 0], [1, 0.020, 0.006, 0]], "width_scale": [1, 1, 1.15, 0.7, 0.7]}
c = c.apply(curve.curve_edit, slot, id="sweep", curves=kata.At(slot), edits={"heart": edit})
```

- For a layer (`inner`, `middle`, `outer`, `fine`) edit `rails/<layer>` and inspect `hair/<layer>`. The loft reads the latest lines with `kata.Live(slot)`. To find lock names, list `[k[7:-2] for k in c[slot].edge if k.startswith("region/") and k.endswith("/T")]`.
- Each move gives a fraction of length (root 0, tip 1) and XYZ in **metres**. +X is the character's left, +Y up, +Z forward. The first and last shifts extend to the ends. To hold the root, start with a zero shift. To move the whole lock, give one row.
- `width_scale` and `height_scale` are factors, one number or a list at equal fractions of length. Use `"width_scale": 0.8` to narrow by 20%. Keep `width` in metres for drawing new guides. Start a large tip bend around halfway so the lock has room to turn.
- To move just a rim, name `heart/A` or `heart/B`. The crest follows. Name `heart/T` to move the crest alone. See [how to close a gap](references/draw.md#close-a-long-gap).
- On a [shared row](references/draw.md#large-parts-locks-that-share-an-edge), a strip or rim stays fixed up to the fork. The change eases in just past the fork, then applies in full. A shared edge name moves both neighbours and the shift fades towards both tips.
- Inspect `c.report("sweep")` for `changed` strips, `changed_lines`, counts of fixed sections in `shared` and `warnings`. In `transition`, check how far each sample moved and the scale it received while easing in.
- Adjust with `c = c.revise("sweep", edits={"heart": edit})` or undo with `c = c.remove("sweep")`.

## Take out or redraw a lock

The same tool takes locks out of a layer and puts drawn ones in, as one step. The loft never sees what was taken out. This removes two locks of the fringe and lays a new one in place of `heart`. It first prints where the old one begins and ends. Run it from the root of the clone, too:

```python
import sys

sys.path.append(".agents/skills/kata-hair/scripts")
from kata.algorithms import hair
from lines import lock_guides, stroke

edges = c[slot].edge["point"][c[slot].edge["region/heart/T"]]  # from root to tip
print(c[slot].point["position"][[edges[0, 0], edges[-1, 1]]] * 1000)  # the crest, in millimetres
path = [(-6, 161, 29), (-4, 148, 58), (0, 124, 77), (8, 100, 78), (18, 76, 68)]  # millimetres, from root to tip
lock = stroke(path, width=17, height=5, out=(0, 0.3, 1), bias=[-0.2, 0.1, 0.2])
c = c.apply(hair.hair_guides, "drawn/heart", id="draw_heart", guides=lock_guides({"heart": lock}))
gone = {"hook": None, "petal": None}
c = c.apply(curve.curve_edit, slot, id="fringe", curves=kata.At(slot), edits=gone, new=kata.Live("drawn/heart"))
```

- None takes a lock out. For a long list write `edits=dict.fromkeys(names)`. Name the lock, not one of its three lines. Without `new` nothing is added, and without `edits` nothing else changes.
- A lock in `new` with the name of an old one takes its place. With another name it is added. `new` takes the lines of any tool, also of `surface_trace_guides`.
- All other locks keep their names and places. Look for thin locks that lay along the old one: they may now hang free. In a [shared row](references/draw.md#large-parts-locks-that-share-an-edge) the neighbours keep the edge.
- Later edits of `heart` move the new lock. An edit of `hook` after this step is an error. To change the new lock, revise `draw_heart`. To bring all three old locks back, call `c.remove("fringe")`. Later edits of `heart` then act on the old lock, so remove those as well.
- Loft with `pairs="named"`, as `apply_layer` and this style do. A list of pairs still asks for the locks that are gone.
- Check `removed`, `replaced` and `added` in `c.report("fringe")`. A wrong name in `new` shows up as `added`. Keep the result with `kata.save(c, "mine.kata", cache="none")`.

## Where the method comes from

The three lines and the narrow roots follow [three-line-hair](https://github.com/YILING0013/three-line-hair) by YILING0013 (MIT, © 2026 three-line-hair contributors). The scripts here are our own and use Kata alone.
