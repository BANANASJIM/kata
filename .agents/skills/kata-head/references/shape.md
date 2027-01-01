# Changing the shape of a face

The code goes on from [SKILL.md](../SKILL.md): `head` is a matched head, `ref` the reference, and everything comes from `head_kit`.

## Three lines, not one

The outline from the front, the line of the cheek at 45° and the jaw from the side are separate. If you narrow the whole lower face because one of them is wrong, you bend all three. Keep edges only at the lids, the lips, the tip of the nose and the jaw. Everything else turns softly.

Before you start, write down the two or three things without which this would be someone else. For most anime faces they are the shape and the place of the eyes.

## Moves to copy

Each takes places and gives places, in metres. Put in the middle of your own head, read off a grid.

```python
CHIN = np.array([0, 0, 0.031])  # the bottom of the chin: scale about it
EYE = np.array([0.037, 0.081, 0.03])
moves = {
    "all 5 % larger": lambda x: CHIN + (x - CHIN) * 1.05,
    "mouth narrower": lambda x: x * (1 - near(x, (0, 0.032, 0.045), (0.025, 0.012, 0.03)) * [0.2, 0, 0]),
    "ears 6 mm in": lambda x: x + near(x, (0.095, 0.07, -0.04), (0.018, 0.04, 0.03)) * [-0.006, 0, 0],
    "chin narrower": lambda x: x * (1 - near(x, (0, 0.005, 0.02), (0.04, 0.025, 0.05)) * [0.25, 0, 0]),
    "lower face 5 mm longer": lambda x: x + ease(x[:, 1:2] / 0.05) * [0, 0.005, 0],
    "nose 3 mm up and back": lambda x: x + near(x, (0, 0.056, 0.068), (0.012, 0.014, 0.02)) * [0, 0.003, -0.003],
    "eyes larger": lambda x: x + ease(x[:, :1] / 0.02) * near(x, EYE, (0.03, 0.022, 0.03)) * (x - EYE) * [0.1, 0.1, 0],
    "cheekbone 2 mm out": lambda x: x + near(x, (0.045, 0.05, 0.03), (0.02, 0.025, 0.03)) * [0.002, 0, 0.002],
}
head = adjust(head, moves["chin narrower"])
```

- The curves are on the left half and in the middle. The right half follows. Points in the middle must stay at x = 0: multiply when you move sideways, or fade with `ease(x[:, :1] / 0.02)`.
- After one move the middle of the next has moved too.
- To change the start head before a match, use `reshape(start("name", library), "name", move)`. It begins from the start each time.

## One line after the reference

When one line is still off, or an opening is not clean enough to be found:

```python
eye = kata.orbit_camera((0.037, 0.078, 0.03), height_m=0.05)
picture = kata.render({"head": ref}, eye, look={"shader": "clay", "cull": "back", "grid": True}, size=(900, 900))
picture.save("eye_grid.png")  # read places off it, in mm, from the outer corner to the inner one
upper = [(54.5, 81), (54, 83.5), (52, 87), (47, 90), (41, 91.2), (33.5, 90.8), (28, 89), (22, 84), (18.5, 74)]
line = surface.curve_trace(ref, picture.points_at(upper, edge=True), "eye_upper.L")["curves"]
head = head.apply(surface.subd_fit, CAGE, id="eyes", settings={"curves": line, "mirror": True, "reach_m": 0.03})
```

- `edge=True` is for rims and outlines. Leave it out on a plain surface.
- The line of the reference has to begin and end at the same features as the line of the head.
- Nothing farther than `reach_m` moves. Say neighbouring lines too, or the lower lid stays behind when the upper one goes.
- Such a line remembers a fixed place. A later `adjust` will not carry it, so do this last.

`draw_lines(head, ["eye_*.L", "jaw*"], kata.orbit_camera((0, 0.06, 0), azimuth_deg=30, height_m=0.16)).save("lines.png")` shows the lines with their names. `line_points(head, "eye_upper.L")` gives the places along one.

## Ears, chin and neck

- Move an earlobe together with the cheek beside it, or a gap opens between them.
- The underside of the chin and the throat are two surfaces. If the chin runs white into the neck, the turn between them is missing. Look from below and from the side.
- After you narrow the neck from the side, look at it from the front again.
