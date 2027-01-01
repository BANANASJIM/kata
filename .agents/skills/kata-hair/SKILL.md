---
name: kata-hair
description: Draw layered anime hair with Kata, each lock as three lines, and review it. Use for fringes, bobs, long hair, ponytails, braids, partings and single strands, to change one lock, and to find bare scalp, floating locks and hair inside the head.
---

# Draw hair

Each lock is three lines from root to tip: two edges, and the crest between them. Locks go in layers from the head outwards. You draw the lines, and Kata makes the surface.

## Run this first

It needs no files of yours. Let `KATA` be the folder of your clone. Run it in an empty folder:

```sh
pixi run --manifest-path "$KATA/pixi.toml" python "$KATA/.agents/skills/kata-hair/scripts/hair_demo.py" out
```

- `out/layers.png` shows a short bob growing layer by layer.
- `out/swept.png` shows it again after one lock of the fringe was swept aside.
- `out/bob.kata` and `out/swept.kata` are the recipes.
- `out/checks.txt` lists locks that go into the head or touch nothing.

The head is [the one that comes with Kata](../../../library/README.md). The bob is a starting point, not a finished hairstyle.

## Draw your own

Copy [hair_demo.py](scripts/hair_demo.py) into your project and import [lines.py](scripts/lines.py). Set `CENTER` inside the skull and `HAIRLINE` along the edge of the hair, give the skin of your head to `draw`, and change the locks.

- **To draw**, read [draw.md](references/draw.md).
- **To review**, read [review.md](references/review.md). Someone who did not draw it should do this, with the pictures first and the explanations later.
- **With a reference**, look at it from the same cameras and draw your own lines. You may measure it, but do not copy its points, cards or UVs. [How to compare](../kata/references/compare.md) has the details. The curves in your recipe are always your own lines.

## Change one lock

```python
import sys
from pathlib import Path

KATA = Path("path/to/kata")
sys.path.append(str(KATA / ".agents/skills/kata-hair/scripts"))
import kata
from lines import read_lock, revise_lock, shift

c = kata.open("out/bob.kata", kata.Library(KATA / "library"))
lock = read_lock(c, "outer", "fringe2")  # A and B are the edges, T is the crest, in mm
a, b, t = shift((lock["A"], lock["B"], lock["T"]), [(0.5, 0, 0, 0), (1, 10, 0, 0)])  # the tip 10 mm to the left
c = revise_lock(c, "outer", "fringe2", A=a, B=b, T=t)
```

All other locks stay as they are.

## A finished example to open

[kata-presets](https://github.com/BANANASJIM/kata-presets) has a layered ponytail with braids on a real head, the recipe `library/hair.start_changli`. Open it to see how many locks a style needs, or change it into yours.

```sh
git lfs install  # needs Git LFS, https://git-lfs.com
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/BANANASJIM/kata-presets.git "$KATA/../kata-presets"
git -C "$KATA/../kata-presets" lfs pull --include="library/hair*"
```

```python
library = kata.Library("library", "path/to/kata-presets/library")
c = kata.Character(library).use(library.get("hair.start_changli"), id="style")
```

Its `docs/editing.md` shows how to change one lock.

## Where the method comes from

The three lines, the order of the layers and the narrow roots follow [three-line-hair](https://github.com/YILING0013/three-line-hair) by YILING0013 (MIT, © 2026 three-line-hair contributors). The scripts here are our own and use Kata alone.
