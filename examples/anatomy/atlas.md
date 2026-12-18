# Neutral anatomy inventory

Run from the repository root with a local [Z-Anatomy](https://github.com/Z-Anatomy/Models-of-human-anatomy) Startup.blend. Supply an unused directory. Blender runs offline with the scene's scripts disabled.

```sh
blender -b --factory-startup --disable-autoexec "$ZBLEND" --python-exit-code 1 \
  --python tools/data/blender/import_anatomy.py -- out/atlas
```

The [profile](atlas.json) selects four source collections and declares the expected trunk and limb objects by segment. The importer checks exact names and skeletal membership before writing. An incompatible scene needs its own reviewed profile. No target character or previously aligned mesh is used.

- `inventory.json` records layers, segment membership, parent names and material slots. Use `segments` to select the body. Other skeletal objects stay in the reference layer. The 194 mapped objects include 20 costal cartilages. Each wrist has eight carpals, including the triquetrum. The thorax includes the xiphoid. Each foot has 26 regular bones plus one object containing both hallux sesamoids.
- `meshes.npz` stores world vertices in meters (+X left, +Y up, +Z anterior) and triangle indices under each original name followed by `/v` and `/f`. Multi-material objects have per-triangle slot indices under `/material`. Load with NumPy and `allow_pickle=False`.
- Source winding, topology, attachment labels and parent links are preserved for auditing. Inspect each closed component before interpreting signed distances. Check attachment side and location against anatomy. Collection membership alone cannot verify origin, insertion, tendon path or joint fit. Treat separate support tissues and nested structures independently. Avoid adding their volumes twice.

This is an offline input example. It supplies observed surfaces and a selection for further registration. Construct the segment axes, joint hints, muscle paths and target separately for `structure_align`. Preserve the source attribution and [license](https://github.com/Z-Anatomy/Models-of-human-anatomy) when using or sharing extracted data. The source atlas and exported data stay outside the repository.
