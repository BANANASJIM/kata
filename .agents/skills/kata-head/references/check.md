# When a head looks wrong

Read [how to compare](../../kata/references/compare.md) first. Here is what to look at once you have seen something.

| You see | Look at |
| --- | --- |
| Right from the front, wrong at 45° | Whether the outer corner of the eye goes back far enough, where the cheek is fullest, whether the corner of the mouth goes back |
| The lower face looks long or square at 45° | The jaw is too wide from the side and becomes the outline, in front of the cheek |
| The mouth pushes out from the side | It was moved up or down without going back with the face |
| A fold where you moved something | The reach of `near` is too small, or two of them overlap |
| Dents along both sides of a line | The line and its neighbour disagree, or its ends are not at the same features |
| The whole face is too large or tilted | The first part you gave to `reference` is not the face, so the chin was found in the wrong place |
| Skin in the lower lid from above | The lids were pulled far and the inside of the socket did not follow. Move the eye with `move` first |
| A gap at the root of the ear | The lobe was moved without the cheek |
| The mood is wrong, the shape is right | Height of the outer corners of the eyes, the run of the upper lid, the corners of the mouth. Try one at a time |

## Which surface is this?

Click it in the comparison. `pick` does not draw again.

```python
cell = next(c for c in board.cells if c.model == "mine" and c.view == "front")
hit = board.pick(cell.x + 180, cell.y + 200)  # pixels inside that picture
print(hit and hit["regions"])
```

The inside of the mouth can show through an open eye socket. It looks like the socket and needs another fix.

## How far, in color

```python
from kata.algorithms import skin as skinning

g = head[SKIN]
off = skinning.closest_points(ref, g.point["position"])["signed_distance"].astype("f")
look = {"shader": "attribute", "attribute": "off", "colormap": "diverging", "range": [-0.002, 0.002]}
kata.sheet({"off": g.replace(point={"off": off})}, THREE, look=look).save("off.png")
```

Red stands out from the reference and blue lies under it. It tells where, not whether it matters.

## Is the reference itself right?

Its shape at rest may hold an expression: half closed eyes, or a frown. It may be made for one camera. Skull and ears are often missing under hair, and the start head fills them in. Many models also have faces that cut through each other. Do not copy such faults.

If you only have drawings, match a model in a similar style first, then move the front towards the drawing. Put the drawing behind your head with `look={"backdrop": {"image": kata.read_image("front.png"), "mode": "contour"}}`. Say which sides are guesses.
