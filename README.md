# Kata

Agent-native, headless toolkit for 3D anime-style humanoid characters: modeling, rig and skin, no animation.
A Rust kernel with a Python API and a Unix CLI over the same ops (`kata.spec()` and `kata spec` list them).
A character is a value: edits return new values, `kata.diff` reports what changed, and GLB with Kata extras round-trips bit for bit.
Materials (glTF PBR and MToon 1.0) and images are data in the character; `kata.export(character, "vrm1", mapping, meta)` and `kata model export` write VRM 1.0 and return what the file lost.
`pixi run check` runs every gate; `pixi run wheel` builds the Python wheel.

```python
import kata

ch, report = kata.load("in.glb")  # report.losses: what the file had that Kata does not keep
print(ch.parts("hair"))  # ['hair.bangs', 'hair.tail']
bangs = ch.part("hair.bangs")
lifted = bangs.replace(positions=bangs.positions + [0.0, 0.01, 0.0])
edited = ch.with_part("hair.bangs", lifted)
print(kata.diff(ch, edited).changed)  # ['hair.bangs/positions']
edited.save("out.glb")
```

```sh
kata parts list in.glb --format=tsv | cut -f1
kata part get out.glb --path=hair.bangs --field=positions --format=csv | head -n 2
```

License: GPL-3.0-or-later.
