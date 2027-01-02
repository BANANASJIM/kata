# Comparing with a reference

How to judge a head, a body, clothes or hair against a model or a drawing. The skills for each of them link here.

## Bring your own reference

- Kata brings no characters. Use a model you made, or one whose license lets you do what you plan, and write down where it came from. Many game models may not be shared, and neither may their textures.
- Keep the reference out of the recipe. Load it in the script that draws the comparison, in memory. Never `apply` it to a `Character`, and never commit it.
- **Your own surface, your own curves.** Start from a mesh of your own, a start part or a draft by hand. Bring it towards the reference in small steps, and read the curves back from your own surface. Do not copy vertices, and do not take over the point numbers, edges, UVs or cuts of the reference.
- The first use of a reference is to look at it. Turn it all the way round before you choose a method. Note what clothes or hair hide: what you make there is a guess, and say so when you hand over.

## Look first

```python
board = kata.sheet(
    {"ref": ref, "mine": mine}, {"front": (0, 0), "45": (45, 0), "side": (90, 0)}, overlay=("ref", "mine")
)
board.save("compare.png")
```

Both rows share the camera, the light and the scale. In the third row red is only the reference, cyan only yours, and white is an outline they share.

1. Look at the whole at the size in which people will see it. Note the first thing that looks wrong.
2. Go through the outlines from several sides. A shape can fit from the front and be wrong from the side.
3. Then look closely, in grey (`clay`, the default). Turn to `matcap` or `zebra` to find dents: a highlight that suddenly bends is one.
4. Is it the shape at all? A shadow painted on a texture, a pose, a high heel or the edge of a sock is not. Look from another side and under another light before you change the shape.
5. If you can, show only the picture to someone who did not do the work, and ask what looks wrong.

## Numbers only tell where

`board.report.value["overlay"]` has the distances, and `board.pick(x, y)` names the part under a pixel. Use them to find the place of something you saw. A smaller number does not mean a better character: a surface can lie within half a millimetre and still have a dent, and a hidden place has no number at all.

## Change, and look again

- Change one cause at a time. Places far apart can go in one run.
- `kata.sheet({"ref": ref, "mine": new}, since={"mine": old})` goes close to what changed.
- If the same place is still wrong after two tries, change the method, or write it down as a limit.
- Stop when you cannot see the difference at normal size.

## Pick the front sheet

For a double wall or an inverted outline, rank the separate pieces by projected area facing the camera. Give the direction from the surface toward the eye. Keep the same seam option when extracting the winner. The example assumes that the wanted sheet faces +Z and you have already isolated the candidate parts.

```python
from kata.algorithms import mesh

parts = mesh.pieces(ref, split_seams=True, toward=[0, 0, 1])
front = [p for p in parts if p["front_m2"] > p["back_m2"]]
if front:
    best = max(front, key=lambda p: p["front_m2"])
    sheet, _ = mesh.extract_faces(ref, split_seams=True, pieces=best["piece"])
```

`area_m2` measures the whole surface. `front_m2` and `back_m2` use triangle winding and projected area, so dense tessellation and edited shading normals do not give a sheet extra votes. Projections include hidden faces. Use `mesh.ray_hits` to resolve occlusion between forward-facing layers. Closed shells can balance in both directions.
