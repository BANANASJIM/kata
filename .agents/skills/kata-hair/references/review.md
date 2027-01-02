# Reviewing hair

Look at the pictures before you hear how it was made. Use the reference and the hair on the same head, in the same pose, from the same cameras. Write down your first impression of outline, volume and overlap. Do not give a score.

1. All round in grey, `look={"shader": "clay", "normals": "shape", "cull": "none"}`: front, both 45°, both sides, back, above (60° to 85°), and from below behind (-30° to -40°).
2. Layer by layer, as in `layers.png`. Does the large form look right before the single locks come on top? In the large parts, do locks begin or end in the middle of a smooth surface?
3. Then by name. `look={"shader": "polygroup", "names": ["outer:*/A"]}` writes names on the locks, and `board.pick(x, y)` tells what is under a pixel.
4. Last, the checks. `root_warnings` and `inspect_locks` in `lines.py` find places to look at, not faults: a root should go into the head. `surface.coverage_raycast` counts where the scalp shows along the normals. Near the hairline that is normal. It does not see gaps from a slanted view.

| You see | Check |
| --- | --- |
| A wedge or a star on the crown | From above: do many roots start in one place, or are they wide too early? Locks that share edges are wide from the start, side by side. That is right |
| Scales, as on a fish | Tips and roots that show on the crown or the back. Let the locks run through to the tie or the hem, and hide the rest under others |
| Short hair under the rest looks like a cap | From above and behind: roots crowded at the front, tips in one even row at the neck |
| Square shoulders where a lock comes out | It is already wide under its neighbour. Use `emerge` |
| Skin or a grey patch behind the ear | 115° from both sides, from a little below |
| A ponytail that looks cut off at the bend | Click above and below the cut. Is it the same lock? Look at 22° and from the side |
| A thin lock that floats | Follow it from root to tip: which lock does it leave, and which one does it enter? |
| The fringe covers an eye | From the front and from a little below. Note the name of the tip |
| A tip that ends blunt in the picture, but not alone | A neighbour cuts it. Hide the neighbours one by one |

**Report** the most important first: layer, name, the character's left or right, how far along from the root (0 to 1), the camera, what you see, and which line to move. Say also what should stay. After a change look from the same cameras, and from the opposite side: a lock moved for the front often opens a gap at the back.

Check the recipe too: open it with `kata.open(path, library, cache=False)`, see that `pending` is empty, and that changing one lock leaves the others alone. A still picture says nothing about hair that moves.
