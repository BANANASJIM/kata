"""Generate `.agents/skills/kata/SKILL.md` directly from live Kata code and `kata.spec()`."""

from __future__ import annotations

import argparse
import importlib
import inspect
import re
import sys
from collections import defaultdict
from pathlib import Path

import kata
from kata.core.algorithm import registered

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / ".agents" / "skills" / "kata" / "SKILL.md"
_BARE_ANGLE_TAG = re.compile(r"<([A-Za-z][A-Za-z0-9_./-]*)>")


def _escape_outside_code(text: str) -> str:
    parts = text.split("`")
    for idx in range(0, len(parts), 2):
        parts[idx] = _BARE_ANGLE_TAG.sub(r"`<\1>`", parts[idx])
    return "`".join(parts)


def _cell(text: str) -> str:
    collapsed = " ".join(text.split())
    return _escape_outside_code(collapsed).replace("|", r"\|")


def _module_summary(module_name: str) -> str:
    mod = importlib.import_module(module_name)
    doc = inspect.getdoc(mod) or ""
    for line in doc.splitlines():
        stripped = line.strip()
        if stripped:
            return _escape_outside_code(stripped)
    return ""


def _render_api_section(api: dict[str, list[dict[str, str]]]) -> list[str]:
    lines = [
        "## Core & IO API",
        "",
        "| Name | Signature | Summary |",
        "| --- | --- | --- |",
    ]
    for group in ("functions", "types", "character"):
        for entry in api[group]:
            sig = entry["signature"].replace("|", r"\|")
            summary = _cell(entry["summary"])
            lines.append(f"| `{entry['name']}` | `{sig}` | {summary} |")
    return lines


def _group_catalog(catalog: dict[str, list[dict[str, str]]]) -> dict[str, list[tuple[str, dict[str, str]]]]:
    grouped: dict[str, list[tuple[str, dict[str, str]]]] = defaultdict(list)
    for kind, key in (("step", "steps"), ("query", "queries")):
        for entry in catalog[key]:
            module = entry["name"].partition(".")[0]
            if module in kata.algorithms.__all__:
                grouped[f"kata.algorithms.{module}"].append((kind, entry))
    for entries in grouped.values():
        entries.sort(key=lambda item: item[1]["name"])
    return dict(sorted(grouped.items()))


def _constraints(id: str) -> str:
    parts = []
    spec = registered(id).spec
    parameters = dict(spec["parameters"])
    for schema, fields in spec.get("schemas", {}).items():
        parameters.update({f"{schema}.{name}": field for name, field in fields.items() if "range" in field})
    for name, parameter in parameters.items():
        if "options" in parameter or "range" in parameter:
            label = parameter["type"]
            if "range" in parameter:
                kind = label.removesuffix(" | None")
                numeric = f"({kind})" if " | " in kind else kind
                label = f"{numeric} {parameter['range']}" + (" | None" if kind != label else "")
            parts.append(f"`{name}: {label}`")
    return _cell(", ".join(parts)) or "—"


def _render_modules_section(catalog: dict[str, list[dict[str, str]]]) -> list[str]:
    lines = [
        "## Algorithms & Queries by Module",
        "",
        (
            "Each built-in algorithm or query is imported directly from its module "
            "and can be inspected with `kata.spec(id)`."
        ),
    ]
    grouped = _group_catalog(catalog)
    for module_name, entries in grouped.items():
        mod_doc = _module_summary(module_name)
        lines.extend(["", f"### `{module_name}`", ""])
        import_hint = f"Import via `from {module_name} import <fn>`."
        lines.append(f"{mod_doc} {import_hint}" if mod_doc else import_hint)
        lines.extend(["", "| Function | Kind | Summary | Ranges and choices |", "| --- | --- | --- | --- |"])
        for kind, entry in entries:
            id = entry["name"].rpartition(".")[2]
            lines.append(f"| `{id}` | {kind} | {_cell(entry['summary'])} | {_constraints(id)} |")
    return lines


def render_skill() -> str:
    """Render `.agents/skills/kata/SKILL.md` from live `kata.spec()` metadata."""
    api: dict[str, list[dict[str, str]]] = kata.spec("api")
    catalog: dict[str, list[dict[str, str]]] = kata.spec(summary=True)
    lines = [
        "---",
        "name: kata",
        (
            "description: Build, deform, rig, skin, shade, render, and export 3D anime character models "
            "using Kata's immutable recipe DAG and built-in algorithms."
        ),
        "---",
        "",
        "# Kata",
        "",
        "## Mental Model",
        "",
        "- **Four immutable values**: `Geometry`, `Skeleton`, `Image`, and `Data` (every edit returns a new value).",
        (
            "- **`Character` recipe DAG**: ordered steps over named slots with `kata.At(slot, step)` "
            "and `kata.Live(slot)` reads; edits return a new `Character` and `Receipt` "
            "(overwrite a slot in place with `At(slot, prev_step)` rather than `Live(slot)`)."
        ),
        (
            "- **`Library` and persistence**: `Library` holds versioned immutable assets added via `Library.add` "
            "(keyword-only `kind`, `source`, `author`, `license`); `kata.save` and `kata.open` persist a "
            "`Character` with content-fingerprinted caching."
        ),
        (
            "- **Read the warnings**: `Character.warnings` lists what the steps noticed about the values as they are "
            "now, also after cache hits and `kata.open`. When later steps write over a result, what was said of it "
            "moves to `Character.earlier_warnings`, with the names of those steps: look at the finished slot to see "
            "whether it still holds. A change tells its new ones once as `kata.StepWarning`, and `kata.compare(a, b)` "
            "gives `warnings_added` and `warnings_removed`. Read them before handing work over; "
            "whether one matters is yours to judge from the picture."
        ),
        (
            "- **A pending step** has no code or asset here and is passed over, whatever is cached. Add a folder that "
            "holds it to the `Library`, or give the step its value with `Character.freeze(id, value)`; "
            "`freeze(id)` alone keeps the value a step has. Either stays until `unfreeze(id)`."
        ),
        (
            "- **Look for a tool before you write one**: say what you want to do, in your own words. The best tools "
            "come first, each with what it is for and, where that does not tell, the passage that answers. If `found` "
            "is empty, nothing clearly matches, which does not mean that Kata has no tool: look at `nearest` and "
            "search again in other words. Only `absent` says what Kata leaves out:"
        ),
        "",
        "```python",
        "import kata",
        "",
        'kata.spec(search="stop the skirt clipping the legs")  # the tools that do it, best first',
        'kata.spec("subd_fit", search="keep both sides the same")  # the parts of one long docstring about something',
        'kata.spec("clearance")  # one tool in full: parameters, ranges, docstring; also "Character.apply"',
        'kata.spec("Rotation")  # inspect a type alias or TypedDict schema and which tools use it',
        "kata.spec()  # every module, what it is about and its tools",
        'kata.spec(module="shading")  # one module; input_type="Skeleton" lists what takes that type',
        'kata.spec("api")  # top-level functions, types, and Character signatures',
        'kata.spec("standard")  # the part slots, joints, expressions and landmarks a finished character uses',
        "```",
        "",
        "## Making a Part After a Reference",
        "",
        (
            "These skills beside this one each begin with an example that runs without any files: "
            "[head](../kata-head/SKILL.md), [body, hands and feet](../kata-body/SKILL.md), "
            "[clothes](../kata-garment/SKILL.md), [hair](../kata-hair/SKILL.md). To make a body move, see "
            "[rigging and posing](../kata-rig/SKILL.md). "
            "[Comparing with a reference](references/compare.md) tells how to judge the result."
        ),
        "",
        "## Replay a strip from two rails",
        "",
        (
            "Fit only the edges, ridges and turns that define the shape. Spans between curves are straight. "
            "Use `surface.surface_loft` for smooth interpolation across them. Do not fit a curve to every row "
            "or column of an existing mesh."
        ),
        "",
        "```python",
        "from kata.algorithms import mesh, surface",
        "",
        'a = surface.curve_fit([[0, 0, 0], [1, 0, 0]], "left")',
        'b = surface.curve_fit([[0, 1, 0], [1, 1, 0]], "right")',
        'strip, report = mesh.sheets({"strip": {"rails": [a["curve"], b["curve"]], "count": 16}})',
        "```",
        "",
        (
            "Use `sections` for cross sections. Their curves must all be open or all closed. Closed sections "
            "close the seam automatically. Rails must be open and run in the same direction. Unequal arc "
            "lengths can misalign landmarks. Change `count` to vary density along the curves. Rebuild fixed "
            "grids such as `states` and UVs at the new density."
        ),
        "",
        "## Common Chains",
        "",
        "| Workflow | Chain |",
        "| --- | --- |",
        (
            "| External UV / sculpt round-trip | `kata.io.external.read` -> `texture.apply_uv` / "
            "`shape.capture_offset` -> `shape.offset(**cap)` |"
        ),
        (
            "| Soft-body cage & clearance | `volume.enclosing_cage` -> `volume.tet_mesh` -> "
            "`deform.cage_bind` -> `deform.resolve_clearance` |"
        ),
        (
            "| Slide on a moving support | `connect.bind` with `kind='slide'` in `connections` -> "
            "`simulate.soft_bindings` -> `simulate.soft_solve(bindings=...)`. The point keeps its signed gap as it "
            "moves along the support. Inspect `geometry.inherited_rest_overlaps` when explicitly using "
            "`cross_contact_mode='ignore_rest_overlap'` |"
        ),
        (
            "| Carry a fine surface through simulation | Match a fine mesh to the intended rest shape -> "
            "`deform.cage_bind(fine, cage, method='surface')` -> `simulate.soft_solve` on the coarse cage -> "
            "`deform.cage_deform(fine, binding, solved_cage)` to keep offsets without further subdivision |"
        ),
        (
            "| Drape a garment | Write `garment.garment_prepare_soft` to "
            "`{'geometry': 'film', 'body': 'cloth_cfg'}` -> "
            "`simulate.soft_solve(..., cloth='film', bodies={'cloth': kata.Live('cloth_cfg')})` "
            "so changes to the cut, fabric and gravity reach the solve -> `shape.place`. "
            "For welded grids, `drawing = garment.panel_curves(placed, assembly_report)` reads back editable "
            "lines for `surface.surface_panels(**drawing)` with one anchor per shared point. |"
        ),
        (
            "| Move a soft boundary | Say where it begins with `start={'wall': kata.Live('wall/rest')}`, and use "
            "`simulate.oriented_hinges(sheet, bending_nm=0.001, body=...)` for signed folds, and "
            "`targets={'geometry': 'wall', 'points': 'rim'}` on a pin group. Read the moving wall in "
            "`simulate.soft_solve`. Check its residual and pass crossing IDs to `mesh.locate`. |"
        ),
        (
            "| Soft-selected partial edit | `sculpt.soft_select` -> `weights=` in `sculpt.sculpt`, `shape.fair`, "
            "`deform.cage_deform`, `deform.resolve_clearance`, `shading.transfer_proxy_normals` |"
        ),
        (
            "| Revise shared junctions | Name a point in `surface.curve_set` and set its position in `anchors`. "
            "Write the result to `guides`, use `curves=kata.Live('guides')` in `surface.subd_fit` and "
            "`curve=kata.Live('guides'), curve_name='line'` in `sculpt.stroke`. "
            "Measure with `surface.subd_measure(c['fit'], curves=c['guides'])` |"
        ),
        (
            "| Trace a visible point | `hit = picture.pick(x, y)` -> "
            "`c.trace_details(hit['slot'], hit['points'])` for slots, step IDs and sources, "
            "or `c.trace(hit['slot'], hit['points'], follow_inputs=False)` for just the edits in that slot |"
        ),
        (
            "| Shape a surface from named curves | `surface.subd_fit` on a cage that already looks right, each curve "
            "paired with a line of the cage -> read its warnings, render the drawing of `surface.subd_measure` -> "
            "`surface.subd_evaluate`. With a reference, draw only the lines that matter, give it as `target` outside "
            "the recipe, look at `subd_measure`, and `surface.subd_curves` finds the other lines. To change a line "
            "later, add a `subd_fit` step with that curve alone and `reach_m` |"
        ),
        (
            "| Assemble a character | Collect the steps for all its parts and run `c = c.apply_steps(steps)` once. "
            "For each garment append `(surface.surface_panels, slot, dict(id=cut, **drawing))` and then "
            "`(surface.subd_evaluate, outer, dict(cage=kata.Live(slot), level=1))`, using distinct names. "
            "Later use `c.revise(cut, anchors=anchors)` to edit one cut. Check the finished parts with "
            "`mesh.intersecting_pairs(parts, detail=True)` and the declared contacts with "
            "`skin.attachment_gaps(parts, links, tolerance_m=gap)` |"
        ),
        (
            "| Fit hands, feet and a head already in place | "
            "`g, report = mesh.combine(stitch='body', body=body, head=head, mirror=True, "
            "**{'hand.L': hand, 'foot.L': foot})` fits and welds the closest open rings of equal size without "
            "collapsing duplicate-vertex UV seams (`seam_check`, `seam_sync`, `stitch_seam` and `cap_holes` keep UV "
            "seams split too). `report['warnings']` names a part left too far from its opening and any sharp turn. "
            "After shaping or subdivision, `mesh.extract_faces(g, part='hand.R')` returns the hand with its own point "
            "and face IDs |"
        ),
        (
            "| Cut a mesh with a plane | "
            "`half, report = mesh.extract_faces(g, plane={'origin': p, 'normal': n}, cut_line='rim')` "
            "keeps `(x - p) · n >= 0` for triangles, quads and n-gons, carries all attributes, and names the cut "
            "rim in `edge['region/rim']` |"
        ),
        (
            "| Start from a ready head, hand, foot or body | `library = kata.Library('library')`, the folder in the "
            "root of the repository -> `kata.Character(library).use(library.get('head.start_nelly'), id='start')` -> "
            "`surface.subd_curves(c['start/cage'], ['eye_upper.L'])` reads a line, `surface.subd_fit` with the changed "
            "line pulls the cage. `library.ids(form='recipe')` lists what there is |"
        ),
        (
            "| Make a body move | `c.use(library.get('rig.body'), id='rig')` adds joints, weights, helper joints and "
            "shoulder shapes to a body of Kata -> `kata.posed(c, turns={'upper_arm.L': {'z': 52}}, mirror=True)` shows "
            "a pose, and `kata.reach` finds the turns that put a hand on the body -> `c.revise('rig/arms', rows=...)` "
            "changes how a joint bends -> `kata.export_vrm(c, meta=...)` |"
        ),
        (
            "| Put a head on a body and make both move | `c.use(library.get('rig.character'), id='rig')` on a "
            "character that holds both -> `c.use(library.get('rig.on_head'), id='hair', prefix='hair', "
            "outer={'part': 'hair/outer'})` for each part made on the head. `whole` in "
            "[whole.py](../kata-rig/scripts/whole.py) does all of it in one call |"
        ),
        (
            "| Add many parts at once | "
            "`c.apply_steps([(source.load, 'clothes/coat', {'id': 'coat', 'value': coat}), ...])` works everything out "
            "once. `apply` does so after every step: 30 steps took 159 seconds one by one and about 7 in one call |"
        ),
        (
            "| Put pieces together and export | "
            "`piece.share(id, outer={'cards': {'default': 'hair/front'}}, ...)` says which standard slot "
            "(`kata.spec('standard')`) each finished part goes to -> `c.use(shared, prefix='locks')` keeps the rest "
            "and its materials apart -> `rig.attach_joints` into the slot `skeleton` -> "
            "`rig.merge_drivers` for the assembled skeleton -> `rig.pose_rigid(..., rest=its "
            "skeleton)` moves each part in its own slot, `skin.transfer_weights` for parts without weights -> "
            "`kata.export_vrm(c, meta=...)`: read `report['exported']` and `report['warnings']`, settle what they ask "
            "with `mesh.set_deliver`, look at `kata.render(kata.map_for_export(c, 'vrm1')[0], camera)` |"
        ),
        (
            "| Hair | three lines for each lock, two edges and a crest -> `hair.hair_guides` -> "
            "`hair.hair_sheet(rails, pairs=[(left, right, crest), ...])`, large parts first as locks "
            "that share an edge, then single locks on top. Do not cut locks out of a cap or a sheet. "
            "[The hair skill](../kata-hair/SKILL.md) draws and changes them |"
        ),
        (
            "| Pleats or ribbons on a shape | named lines from root to tip -> `surface.surface_loft` -> "
            "`surface.surface_grid_curves` with `strips` (which lines each covers, where its tip lands) and `body` -> "
            "`hair.hair_cards`, with the layer above as `cover`; write one side (`lock.L`) and give `mirror=True`; see "
            "which lock is which with `look={'names': slot}`; to change the shape later, `revise` a line |"
        ),
        (
            "| Make hair or ribbons swing | join the cards with `mesh.combine(tag_parts=False, ...)` -> "
            "`c.use(library.get('rig.strands'), id='hair/swing', prefix='hair', outer={'part': 'hair/all'})` on a "
            "character with `skeleton` and a skinned `body/skin` -> `kata.render(kata.posed(c, turns=...), camera)` "
            "shows it at rest in a pose, and with `springs={'over_s': 0.25}` in full swing. Step by step it is "
            "`rig.cluster_chains(..., on=body)`, or `chains={'tail.L': {'strands': 'tail*.L'}}` to choose yourself, "
            "into the slots `skeleton` and `chains` -> `skin.bind_chains(..., chains=kata.Live('chains'))` -> "
            "`rig.fit_colliders(body, ..., clear=kata.Live('chains'))` -> `rig.spring_bones(..., strands=...)` into "
            "the slot `spring_bones`. `skin.strand_trial(..., head=..., body=...)` tries poses and tells what gets "
            "into the body |"
        ),
        (
            "| Preserve rig metadata on export | `kata.io.external.read` -> `kata.export_vrm` for `mapping`, "
            "`drivers`, `spring_bones` and `first_person`, or `kata.export_glb` for `spring_bones`. "
            "Use `kata.export_usd(values, path='body.usdc')` to keep `drivers` and every `pose_driver` slot from "
            "`rig.fit_pose_driver` alongside the skeleton. |"
        ),
        (
            "| VRM camera visibility | `kata.export_vrm(values, meta=meta, first_person={slot: 'thirdPersonOnly'})` "
            "applies to every material of the mesh slot. Other modes are `auto`, `both` and `firstPersonOnly`. |"
        ),
        (
            "| Inspect UV orientation and polygon flow | "
            "`kata.render(values, look={'shader': 'uv_checker', 'wireframe': True, 'poles': True})` "
            "shows +U in orange and +V in green. Set `uv_set` and `checker_tiles` to inspect another column or scale. "
            "Use `names` with `only` or `hide` to identify visible regions. |"
        ),
        (
            "| See where a named line starts | `pic = kata.render(values, camera, look={'names': 'head:lip*'})` "
            "marks the start and direction of `topology.trace_loop`. "
            "`pic.report.value['unlabeled_lines']` lists skipped lines by part and explains why. |"
        ),
        (
            "| Find the cage points of a row | "
            "`kata.render(values, camera, look={'cage': slot})` draws each with its ID -> "
            "`topology.trace_loop(cage, [116, 117])` |"
        ),
        (
            "| Name lines and faces once | `mesh.tag_region(cage, 'jaw_ridge.L', line=point_ids)` or "
            "`border=[line, line]` for the faces inside -> give the name in place of IDs: "
            "`topology.crease(cage, edges='jaw_ridge.L', sharpness=2)`, `topology.inset(cage, 'ear_plate.L', ...)`. "
            "Taken by `topology.*`, the `faces`, `points`, loops and `seam` of `mesh.*`, `uv_unwrap(seams=)`, "
            "`surface_shell(rim=)`, `assign_material(faces=)` and the points to work on (`ids`, `fixed`, `pin`, "
            "`points`) in `shape`, `deform`, `sculpt`, `volume`, `clearance`, `bind_chains` and `smooth_weights`. "
            "Use names for `soft_solve` pins and `connect.bind` point IDs. Give explicit IDs to `garment`, `body` "
            "and `mesh.set_landmarks`. In `subd_*` settings use a name only as the `start` of a curve. Pass named "
            "open edges or face regions directly to `surface.subd_fit(..., boundary_locks={'rim': 'rigid'})` to "
            "preserve their shape |"
        ),
        (
            "| Exclude a boundary | Give `shape.fair` or `deform.surface_relax` `ids={'exclude': ['rim']}`, or use "
            "the same selector for `vertices` in `surface.subd_fair`. Nest `union`, `intersect` and `exclude` "
            "with face regions, lines, landmarks and IDs |"
        ),
        (
            "| Grow a cavity, a hem or a finger from an opening | "
            "`topology.roll_in(cage, vertices='mouth_slit', rings=[('lip_back', curve), ...], close=True)` |"
        ),
        (
            "| Keep a shape as a morph and look at it | pull or pose the cage in a slot of its own -> "
            "`shape.morph(cage, **{'mouth.aa': shape})` -> `surface.subd_evaluate` -> "
            "`kata.render(character, look={'morphs': {'mouth.aa': 1.0}})` |"
        ),
        (
            "| Make the other side | `mesh.mirror` on the part, on its skeleton and on its twist drivers, each into a "
            "slot of its own; the names of joints, morphs, lines and landmarks change sides with them. For one file, "
            "`rig.attach_joints` both rigs under a joint of no side in the slot `skeleton` |"
        ),
        (
            "| Give a body or a limb a skeleton that bends well | `rig.append_chains` with each joint on the line "
            "where the part bends, `mirror=True` for both sides -> `rig.twist_chain` for the forearms and "
            "`rig.helper_joints` for elbows, knees, hips and shoulders, each with `base` for the drivers before it -> "
            "`skin.bind_lines` once for each part, from the trunk outward -> `rig.pose_skeleton(..., drivers=drivers)` "
            "and `kata.posed` to look at it in deep poses |"
        ),
        (
            "| Bind a part to its joints | fingers, toes, arms and legs: `skin.bind_lines` with the named line where "
            "each joint bends; hair, tails and cloth: `skin.bind_chains` by distance; clothes and pieces on a bound "
            "body: `skin.transfer_weights`; what is left by hand: `skin.skin_paint`, then `skin.smooth_weights` |"
        ),
        (
            "| Pull a finished head or hand into another character | `surface.subd_fit` on the cage -> "
            "`deform.transfer_morphs(source=cage before, target=cage after)` for its mouth shapes -> `connect.follow` "
            "for teeth and tongue, `deform.deform_skeleton` for joints |"
        ),
        (
            "| See the weight of a joint | "
            "`kata.render(part, camera, look={'shader': 'attribute', 'attribute': 'weight/hand.L'})` |"
        ),
        (
            "| Compare with a reference while you work | "
            "`kata.sheet({'reference': ref, 'mine': c}).save('all.png')` shows both from all round in one call -> "
            "edit -> `kata.sheet({'reference': ref, 'mine': new}, since={'mine': c})` closes in on what "
            "changed -> `sheet.pick(x, y)` tells the model, the view and the point. A character is drawn with "
            "every part: of one with a start head give `c['head/skin']` |"
        ),
        (
            "| Compare silhouettes, surface gaps and segment directions | "
            "`board = kata.sheet({'ref': ref, 'mine': skin}, overlay=('ref', 'mine'), tolerance_m=0.001)` -> "
            "`board.report.value['overlay']` gives both directions and the worse one. Give `regions` to separate "
            "measured and inferred points, `segments` to check axes. `board.mask(cell)` reads a model silhouette |"
        ),
        (
            "| Align models of different sizes | "
            "`kata.sheet(models, rows={'ref': {'origin': anchor, 'scale': 2, 'clip': plane}})` puts the anchor at "
            "zero and shows a scale bar. A plane keeps the side its normal points to. "
            "Use `look={'clip': {'origin': anchor, 'normal': [0, 1, 0]}}` to cut every row at once |"
        ),
        (
            "| Take points off a reference | "
            "`pic = kata.render({'ref': ref}, kata.orbit_camera(target, azimuth_deg=0, height_m=0.1), "
            "look={'shader': 'clay', 'grid': True})` -> `pic.points_at([(34, 77), (28, 60)])` in the millimetres "
            "of the grid -> `surface.curve_trace` -> draw it back over the picture. A rim or an outline: "
            "`points_at(..., edge=True)`. A slit or a joint inside: read it in two pictures, "
            "`front.points_at(places, also=(side, places_there))` |"
        ),
        (
            "| Measure round a finger, an arm or a neck | `pic.points_at` at some places along it -> "
            "`surface.surface_rings(ref, points)['rings']` -> `surface.curve_trace(ref, ring['points'], name, "
            "closed=True)` |"
        ),
        (
            "| See where the faces of a report are | `mesh.locate(cage, report['folded_face_ids'])` names the place -> "
            "`kata.render(values, place['camera'])` |"
        ),
        (
            "| Give a head eyes | `face.eye_rig(head)` -> `face.eye_layers` with its `face` and `skeleton` -> "
            "`layer.layer_strip` for lashes on `eye.L.upper`, crease and brow (`face.eye_rig`, `face.brow_rig`, "
            "`face.mouth_rig`, and `expression.expression_bind` write `whole['co_active']` and `whole['arcs']` onto "
            "the face mesh so `layer_strip` clears combined morphs automatically; for custom morphs pass explicit "
            "`co_active`/`arcs` or store them in `driver.whole`) -> `face.eye_gaze(skeleton, expressions, blink=0.5)` "
            "-> `rig.pose_skeleton` -> `skin.pose_skin` on every part, whose morphs share names |"
        ),
        (
            "| UV unwrap, project, pack and bleed | "
            "`texture.uv_unwrap(mesh, uv='uv')` (uses `edge['seam']`, or pass `seams='named_line'` for a tagged edge "
            "region) or `texture.uv_project(mesh, mode='ortho', camera=[180, 0], uv='uv')` / `mode='cylindrical', "
            "axis=[1, 0, 0]` (`texture.uv_sample_roots(curves, surface, uv='uv')` writes `curve_root_uv` from a "
            "surface) -> `texture.uv_pack_atlas({'a': a, 'b': b}, uv='uv')` (validates names in "
            "`docks`/`weights`/`pinned`/`udim`/`stack`) -> `texture.uv_bleed(image, mesh, bleed_px=4, uv='uv')` |"
        ),
        (
            "| Paint decals or draw surface strips from any view | "
            "Pick `cam = [yaw, pitch]` (degrees, e.g. `[180, 0]` for back; view coords project from world origin "
            "onto camera `(right, up)`) or `kata.orbit_camera(...)` / `picture.camera`: "
            "`texture.paint(mesh, svg=svg, camera=cam, mirror=True, uv='uv')` for soft SVG decals (orthographic or "
            "perspective; auto-centers mirroring on shifted meshes, or set `mirror_center` with `mirror=True`), or "
            "`layer.layer_strip(mesh, strokes={'trim': {'points': [...], 'width': 0.002}}, camera=cam, mirror=True)` "
            "for crisp strips (orthographic `camera`, or 3D `[x, y, z]` points; reads `driver.whole['co_active']` / "
            "`whole['arcs']` automatically when present, or pass `co_active`/`arcs` with `on`/`poses`); check "
            "`report['self_folds']` separately from `report['driver_overlaps']` |"
        ),
        (
            "| See how far in or out of a reference | "
            "`skin.closest_points(ref, geometry.point['position'])['signed_distance']` as a point column -> "
            "`look={'shader': 'attribute', 'attribute': name, 'colormap': 'diverging', 'range': [-0.002, 0.002]}` |"
        ),
        (
            "| Fit and replay shading normals without a reference mesh | "
            "`fit = shading.fit_normal_field(part, ref, faces={'exclude': ['mouth_inside', 'neck', 'cranium']}, "
            "mirror=True, max_distance_m=0.003)` -> inspect `fit['region_errors_deg']`, `fit['holdout_error_deg']` "
            "and `fit['warnings']` -> replay `shading.transfer_proxy_normals(..., field=fit['field'], "
            "fade_m={'neck': 0.025, 'cranium': 0.02, 'mouth_inside': 0.0})` in the recipe while the part is in its "
            "fitted rest pose (before moving or posing), without keeping `ref` or vertex IDs; inspect with "
            "`look={'shader': 'cel', 'normals': 'stored'}` |"
        ),
        (
            "| Inspect surface continuity | "
            "`kata.render(character, look={'shader': 'zebra'})` / `look={'shader': 'matcap'}` "
            "(both show the form itself; add `'normals': 'stored'` to inspect the stored normals) |"
        ),
        (
            "| Inspect signed curvature heatmap | "
            "`surface.curvature` -> "
            "`kata.render(character, look={'shader': 'attribute', 'attribute': 'mean_curvature', "
            "'colormap': 'diverging', 'range': [-v, v]})` |"
        ),
        (
            "| Inspect discrete groups in shaded clay | "
            "`kata.render(character, look={'shader': 'polygroup'})` / "
            "`group_by='regions'\\|'component'` / `attribute='curve_index'\\|'region/*'` |"
        ),
        "",
        *_render_api_section(api),
        "",
        *_render_modules_section(catalog),
        "",
    ]
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate or check .agents/skills/kata/SKILL.md from live Kata code.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination markdown file (default: .agents/skills/kata/SKILL.md).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the output file matches the live generated skill without writing.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    output = Path(args.output)
    generated = render_skill()
    if args.check:
        if not output.exists():
            sys.stderr.write(f"Missing generated skill file: {output}; run 'pixi run generate-skill'\n")
            return 1
        existing = output.read_text(encoding="utf-8")
        if existing != generated:
            sys.stderr.write(f"Skill file out of date: {output}; run 'pixi run generate-skill'\n")
            return 1
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(generated, encoding="utf-8")
    sys.stdout.write(f"Wrote {output}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
