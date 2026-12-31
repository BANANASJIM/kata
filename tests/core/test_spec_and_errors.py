"""Tests for upgraded `kata.spec()` discoverability and actionable P1 error messages."""

from __future__ import annotations

import inspect
import pydoc
from typing import TYPE_CHECKING

import numpy as np
import pytest

import kata
from kata.algorithms import curve, hair, mesh, rig, sculpt, shape, skin, surface, volume
from kata.core.value import Geometry
from tests.core import toy

if TYPE_CHECKING:
    from pathlib import Path


def test_help_on_a_step_shows_its_function() -> None:
    text = pydoc.plain(pydoc.render_doc(mesh.weld))
    assert "weld(geometry: " in text
    assert "module kata.algorithms.mesh" in text
    assert mesh.weld.summary in text
    assert "A registered function" not in text
    assert inspect.signature(mesh.weld) == mesh.weld.signature
    assert repr(mesh.weld) == "<step algorithm 'weld' version 1>"


def test_spec_entry_includes_module_summary_and_returns() -> None:
    step_spec = kata.spec("recompute_normals")
    assert step_spec["kind"] == "step"
    assert step_spec["module"] == "kata.algorithms.shading"
    assert step_spec["summary"].startswith("Recompute unit")
    assert "Geometry" in step_spec["returns"]

    query_spec = kata.spec("ray_hits")
    assert query_spec["kind"] == "query"
    assert query_spec["module"] == "kata.algorithms.mesh"
    assert query_spec["summary"].startswith("Shoot rays")
    assert "dict" in query_spec["returns"]


def test_spec_api_returns_dynamic_top_level_and_character_entries() -> None:
    api = kata.spec("api")
    fn_names = [entry["name"] for entry in api["functions"]]
    type_names = [entry["name"] for entry in api["types"]]
    char_names = [entry["name"] for entry in api["character"]]
    assert {
        "kata.save",
        "kata.open",
        "kata.gc",
        "kata.compare",
        "kata.render",
        "kata.export",
        "kata.export_glb",
        "kata.export_vrm",
        "kata.export_mtlx",
        "kata.export_usd",
        "kata.map_for_export",
        "kata.spec",
        "kata.note",
        "kata.io.external.read",
        "kata.algorithm.register",
        "kata.algorithm.query",
    } <= set(fn_names)
    assert {
        "kata.Character",
        "kata.Library",
        "Library.add",
        "Library.get",
        "Library.ids",
        "kata.Geometry",
        "Geometry.polygons",
        "Geometry.replace",
        "kata.Skeleton",
        "kata.Image",
        "kata.Data",
        "kata.Picture",
        "Picture.save",
        "Picture.pick",
        "kata.At",
        "kata.Live",
        "kata.core.recipe.Recipe",
        "Recipe.replace",
        "Recipe.insert",
        "kata.core.recipe.Step",
    } <= set(type_names)
    assert {
        "Character.step",
        "Character.apply",
        "Character.apply_steps",
        "Character.revise",
        "Character.replace",
        "Character.insert",
        "Character.remove",
        "Character.move",
        "Character.at",
        "Character.trace",
        "Character.to_dot",
        "Character.plan",
        "Character.freeze",
        "Character.unfreeze",
        "Character.share",
        "Character.use",
        "Character.writers",
    } <= set(char_names)
    for group in ("functions", "types", "character"):
        for entry in api[group]:
            assert "(" in entry["signature"] or entry["signature"].startswith("@property ")
            assert entry["summary"]

    with pytest.raises(kata.Refused, match="not versioned"):
        kata.spec("api", version=1)


def test_spec_lists_keyed_reads_for_hybrid_inputs() -> None:
    assert kata.spec("soft_solve")["parameters"]["bodies"]["value_types"] == ["Data"]
    obstacles = kata.spec("resolve_clearance")["inputs"]["obstacles"]
    assert obstacles["sequence"]
    assert obstacles["value_types"] == ["Geometry"]


def test_spec_summary_and_filters() -> None:
    default = kata.spec()
    assert isinstance(default["steps"][0], str)
    assert isinstance(default["queries"][0], str)

    full = kata.spec(summary=True)
    assert len(full["steps"]) == len(default["steps"])
    assert len(full["queries"]) == len(default["queries"])
    for item in (*full["steps"], *full["queries"]):
        assert set(item) == {"id", "module", "fn", "summary"}
        assert isinstance(item["summary"], str)
        if item["module"].startswith("kata.algorithms."):
            assert item["summary"]

    short_mod = kata.spec(module="shading")
    full_mod = kata.spec(module="kata.algorithms.shading")
    assert short_mod == full_mod
    assert {item["id"] for item in short_mod["steps"]} >= {
        "material_from_mtlx",
        "material_set",
        "assign_material",
        "outline_normals",
        "recompute_normals",
        "transfer_proxy_normals",
    }

    hits = kata.spec(search="CLEARANCE")
    assert set(hits) == {"steps", "queries", "api"}
    hit_ids = {item["id"] for item in (*hits["steps"], *hits["queries"])}
    assert {"clearance", "resolve_clearance"} <= hit_ids

    skel = kata.spec(input_type="Skeleton")
    skel_step_ids = {item["id"] for item in skel["steps"]}
    skel_query_ids = {item["id"] for item in skel["queries"]}
    assert {"pose_skeleton", "rig_refit", "skin_fit"} <= skel_step_ids
    assert {"world_matrices", "joint_frames"} <= skel_query_ids
    assert "weld" not in skel_step_ids

    with pytest.raises(kata.Refused, match="unknown input_type"):
        kata.spec(input_type="Mesh")
    with pytest.raises(kata.Refused, match="summary must be a bool"):
        kata.spec("weld", summary="yes")  # type: ignore[arg-type]
    with pytest.raises(kata.Refused, match="only be used when id is None"):
        kata.spec("weld", summary=True)
    with pytest.raises(kata.Refused, match="only be used when id is None"):
        kata.spec("api", module="mesh")


def test_spec_search_includes_api_and_ranks_by_relevance() -> None:
    usd_hits = kata.spec(search="usd")
    usd_api_names = [entry["name"] for entry in usd_hits["api"]]
    assert usd_api_names[0] == "kata.export_usd"
    assert {"kata.io.external.read", "kata.export"} <= set(usd_api_names)

    for kw, expected_first in (("vrm", "kata.export_vrm"), ("glb", "kata.export_glb")):
        api_names = [entry["name"] for entry in kata.spec(search=kw)["api"]]
        assert api_names[0] == expected_first
        assert "kata.io.external.read" in api_names

    png_api_names = [entry["name"] for entry in kata.spec(search="png")["api"]]
    assert {"kata.read_image", "kata.write_image"} <= set(png_api_names)

    normal_step_ids = [entry["id"] for entry in kata.spec(search="normal")["steps"]]
    assert normal_step_ids[:4] == ["align_normal", "outline_normals", "recompute_normals", "transfer_proxy_normals"]
    normal_query_ids = [entry["id"] for entry in kata.spec(search="normal")["queries"]]
    assert normal_query_ids[0] == "vertex_normals"


def test_spec_single_lookup_api_and_qualified_names() -> None:
    vrm_bare = kata.spec("export_vrm")
    vrm_full = kata.spec("kata.export_vrm")
    assert vrm_bare == vrm_full
    assert set(vrm_bare) == {"name", "signature", "summary", "doc", "returns"}
    assert vrm_bare["name"] == "kata.export_vrm"
    assert "authors" in vrm_bare["doc"]
    assert "recompute" in vrm_bare["doc"]
    assert "tuple" in vrm_bare["returns"]

    ext_read = kata.spec("kata.io.external.read")
    assert ext_read["name"] == "kata.io.external.read"
    assert "OpenUSD" in ext_read["doc"]

    char_apply = kata.spec("Character.apply")
    assert char_apply["name"] == "Character.apply"
    assert "self" not in char_apply["signature"]
    assert char_apply["doc"]

    assert kata.spec("shading.recompute_normals") == kata.spec("recompute_normals")
    assert kata.spec("kata.algorithms.shading.recompute_normals") == kata.spec("recompute_normals")
    assert kata.spec("surface.clearance") == kata.spec("clearance")
    assert kata.spec("texture.apply_uv") == kata.spec("apply_uv")
    assert kata.spec("mesh.ray_hits") == kata.spec("ray_hits")

    with pytest.raises(kata.Refused, match="not versioned"):
        kata.spec("export_vrm", version=1)
    with pytest.raises(kata.Refused, match="not versioned"):
        kata.spec("mesh.ray_hits", version=1)


def test_spec_core_api_and_short_alias_discovery() -> None:
    lib_add = kata.spec("Library.add")
    assert lib_add["name"] == "Library.add"
    assert "self" not in lib_add["signature"]
    for kw in ("kind", "source", "author", "license"):
        assert kw in lib_add["signature"]
        assert kw in lib_add["doc"]

    geom_poly = kata.spec("Geometry.polygons")
    assert geom_poly["name"] == "Geometry.polygons"
    assert "positions" in geom_poly["signature"]
    assert "corners" in geom_poly["signature"]

    char_ctor = kata.spec("Character")
    assert char_ctor["name"] == "kata.Character"
    assert char_ctor["returns"] == "Character"

    char_apply = kata.spec("Character.apply")
    assert "see `step`" not in char_apply["doc"]
    assert "see step" not in char_apply["doc"]
    assert "Character.step" in char_apply["doc"]
    assert "At(slot, prev_step)" in char_apply["doc"]

    for short_name, expected in (
        ("Character.step", "Character.step"),
        ("Library", "kata.Library"),
        ("Skeleton", "kata.Skeleton"),
        ("Image", "kata.Image"),
        ("Data", "kata.Data"),
        ("Picture.save", "Picture.save"),
        ("At", "kata.At"),
        ("Live", "kata.Live"),
        ("register", "kata.algorithm.register"),
        ("query", "kata.algorithm.query"),
        ("Recipe", "kata.core.recipe.Recipe"),
        ("Step", "kata.core.recipe.Step"),
        ("external.read", "kata.io.external.read"),
        ("read", "kata.io.external.read"),
        ("save", "kata.save"),
    ):
        found = kata.spec(short_name)
        assert found["name"] == expected
        assert found["doc"]


def test_spec_nested_schemas_and_search_discovery() -> None:
    for term in ("pleat", "elastic", "machine"):
        step_ids = {item["id"] for item in kata.spec(search=term)["steps"]}
        assert {"garment_assemble", "garment_prepare_soft"} <= step_ids

    assert "soft_solve" in {item["id"] for item in kata.spec(search="cable")["steps"]}
    assert {"soft_solve", "soften"} <= {item["id"] for item in kata.spec(search="composite")["steps"]}
    assert {"soft_solve", "soften", "garment_prepare_soft"} <= {
        item["id"] for item in kata.spec(search="membrane")["steps"]
    }

    for shader_kw in ("zebra", "matcap", "hybrid", "polygroup"):
        api_names = [entry["name"] for entry in kata.spec(search=shader_kw)["api"]]
        assert "kata.render" in api_names

    reg_api = [entry["name"] for entry in kata.spec(search="register")["api"]]
    assert reg_api[0] == "kata.algorithm.register"

    sb_api = {entry["name"] for entry in kata.spec(search="spring_bones")["api"]}
    assert {"kata.export_glb", "kata.export_vrm", "kata.io.external.read"} <= sb_api

    ga_doc = kata.spec("garment_assemble")["doc"]
    for token in (
        "pleat",
        "knife",
        "box",
        "accordion",
        "gather",
        "ruffle",
        "machine",
        "elastic",
        "interfaces",
        "seams",
    ):
        assert token in ga_doc

    ss_doc = kata.spec("soft_solve")["doc"]
    for token in (
        "thickness_m",
        "pair_friction",
        "surface_moduli_n_m",
        "tension_n_m",
        "area_n_m",
        "bending_nm",
        "density_kg_m3",
        "density_kg_m2",
        "tolerance_m",
        "pins",
        "links",
        "segments",
        "hinges",
        "tri_rest",
        "proximal_n_m",
    ):
        assert token in ss_doc

    for export_id in ("export_vrm", "export_glb"):
        ex_doc = kata.spec(export_id)["doc"]
        for token in ("spring_bones", "colliders", "collider_groups", "springs", "pelvis", "upper_arm.L", "eye.blink"):
            assert token in ex_doc

    mat_doc = kata.spec("material_set")["doc"]
    for token in ("open_pbr", "kata_toon", "ramp", "rows", "draw", "stencil", "cast_shadow", "receive_shadow"):
        assert token in mat_doc

    render_doc = kata.spec("render")["doc"]
    for shader in ("hybrid", "clay", "flat", "toon", "zebra", "matcap", "polygroup"):
        assert shader in render_doc


def test_actionable_p1_error_hints(tmp_path: Path) -> None:
    character = toy.bone_and_muscle(tmp_path)

    # String passed instead of Algorithm object.
    with pytest.raises(kata.Refused, match=r"imported Algorithm object.*kata\.spec\(search="):
        character.apply("weld", "M")  # type: ignore[arg-type]

    # Wrong slot type names the offending slot path.
    with pytest.raises(kata.Refused, match=r"given a Data from slot 'bind/c1'"):
        character.apply(toy.bind, "bind/x", driven="M", support="bind/c1")

    # Missing joint in rig & skin names the missing joint and available joints.
    skel = rig.append_chains(chains=[[("root", [0, 0, 0]), ("tip", [1, 0, 0])]])
    tri = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    with pytest.raises(ValueError, match=r"unknown joint 'nope'.*available joints: \['root', 'tip'\]"):
        rig.rig_refit(skel, anchors={"nope": {"point": [0, 0, 0]}})
    with pytest.raises(ValueError, match=r"unknown joint 'nope'.*available joints: \['root', 'tip'\]"):
        rig.pose_rigid(tri, skel, joint="nope")
    sample = skin.skin_sample(tri, skel)
    with pytest.raises(ValueError, match=r"unknown joint 'nope'.*available joints: \['root', 'tip'\]"):
        skin.skin_fit(tri, skel, joints=["nope"], pose=sample)
    with pytest.raises(ValueError, match=r"unknown joint 'nope'.*available joints: \['root', 'tip'\]"):
        skin.fit_bone_transforms(tri, skel, joints=["nope"], pose=sample)

    # Palette mismatch points to skin.extend_joints and rig.retarget; extend_joints names what it cannot map.
    stale = tri.replace(
        point={"skin_joint": [[0]] * 3, "skin_weight": [[1.0]] * 3},
        whole={"joints": ("stale",)},
    )
    with pytest.raises(ValueError, match=r"skin\.extend_joints\(geometry, skeleton\) or rig\.retarget"):
        skin.skin_paint(stale, skel, rows=[{"point": 0, "weights": {"root": 1.0}}])
    with pytest.raises(ValueError, match=r"\['stale'\] that are not in the skeleton.*rig\.retarget\(geometry, source"):
        skin.extend_joints(stale, skel)

    # Volume isolated vertices & self-intersection point to mesh/volume tools.
    with_iso = Geometry.polygons(
        [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1], [1, 1, 1]],
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    )
    with pytest.raises(ValueError, match=r"mesh\.extract_faces.*volume\.enclosing_cage"):
        volume.tet_mesh(with_iso)
    t1 = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], dtype=np.float32)
    t2 = t1 + np.array([0.02, 0.02, 0.02], dtype=np.float32)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.uint32)
    crossing = Geometry.polygons(np.vstack([t1, t2]), np.vstack([f, f + 4]), 3)
    with pytest.raises(ValueError, match=r"mesh\.intersecting_faces.*volume\.enclosing_cage"):
        volume.tet_mesh(crossing)

    # Seam mismatch points to topology.resample.
    def sleeve(sides: int, y0: float, y1: float) -> Geometry:
        ang = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False, dtype=np.float32)
        bot = np.stack([np.cos(ang), np.full(sides, y0, dtype=np.float32), -np.sin(ang)], axis=1)
        top = np.stack([np.cos(ang), np.full(sides, y1, dtype=np.float32), -np.sin(ang)], axis=1)
        faces = [[k, (k + 1) % sides, sides + (k + 1) % sides, sides + k] for k in range(sides)]
        return Geometry.polygons(np.vstack([bot, top]), faces, 4)

    rep = mesh.seam_check(sleeve(4, 0.0, 1.0), sleeve(6, 1.0, 2.0))
    assert any("topology.resample" in issue for issue in rep["issues"])


def test_spec_publish_report_unknown_module_and_synonym_search() -> None:
    api = kata.spec("api")
    assert "kata.algorithm.publish" in {entry["name"] for entry in api["functions"]}
    assert "Data.to_plain" in {entry["name"] for entry in api["types"]}
    assert "Character.report" in {entry["name"] for entry in api["character"]}
    assert kata.spec("publish")["name"] == "kata.algorithm.publish"
    assert kata.spec("Data.to_plain")["name"] == "Data.to_plain"
    assert kata.spec("Character.report")["name"] == "Character.report"

    # Unknown module raises Refused listing valid module names instead of returning empty results.
    with pytest.raises(kata.Refused, match=r"unknown module 'nonexistent'.*valid modules:.*'shading'"):
        kata.spec(module="nonexistent")

    # Multi-word and synonym queries return actionable results.
    assert "bake_attribute" in {item["id"] for item in kata.spec(search="bake texture")["steps"]}
    assert "combine" in {item["id"] for item in kata.spec(search="join meshes")["steps"]}
    assert "kata.export_usd" in {item["name"] for item in kata.spec(search="export curves")["api"]}
    assert "kata.render_orbit" in {item["name"] for item in kata.spec(search="turntable")["api"]}
    assert "curve_gather" in {item["id"] for item in kata.spec(search="ponytail")["steps"]}
    assert "coverage_raycast" in {item["id"] for item in kata.spec(search="bald")["queries"]}
    assert "coverage_raycast" in {item["id"] for item in kata.spec(search="scalp")["queries"]}


def test_spec_exposes_typeddict_schemas_and_literal_options() -> None:
    expected_schemas = {
        "soft_solve": {
            "SoftBodySpec",
            "SoftPinSpec",
            "SoftSeamSpec",
            "SoftAttachmentSpec",
            "SoftLinkSpec",
            "SoftSolverSpec",
        },
        "bind": {"BindConnectionSpec", "BindPolicySpec", "BindMeetSpec", "BindCoverSpec"},
        "soft_select": {"SurfaceAnchorSpec", "PinSpec"},
        "sculpt": {"SculptBrushSpec", "SoftSelectionSpec", "FrozenWeightsSpec", "PinSpec", "FoldPolicySpec"},
        "surface_settle": {"SettleContactSpec"},
        "subd_fit": {"SubdFitSettings", "SubdStageSpec", "SubdRegionSpec", "SubdCurveSpec", "SubdSlideSpec"},
    }
    for alg_id, required_names in expected_schemas.items():
        info = kata.spec(alg_id)
        assert "schemas" in info, f"{alg_id} missing structured schemas"
        assert required_names <= set(info["schemas"]), (alg_id, sorted(info["schemas"]))
        for schema_name in required_names:
            fields = info["schemas"][schema_name]
            assert isinstance(fields, dict), (alg_id, schema_name)
            assert fields, (alg_id, schema_name)
            for field_meta in fields.values():
                assert set(field_meta) >= {"type", "required"}

    # Check concrete fields on high-value TypedDicts.
    assert "thickness_m" in kata.spec("soft_solve")["schemas"]["SoftBodySpec"]
    assert kata.spec("surface_settle")["schemas"]["SettleContactSpec"]["part"]["required"] is True
    assert kata.spec("surface_settle")["schemas"]["SettleContactSpec"]["side"]["options"] == [
        "closed",
        "normal",
        "reverse",
        "unsigned",
    ]
    assert kata.spec("hair_cards")["parameters"]["section"]["options"] == [
        "flat",
        "crescent",
        "diamond",
        "blade",
        "m_ridge",
        "wedge",
    ]
    assert kata.spec("fair")["parameters"]["mode"]["options"] == ["cotangent", "uniform"]


def test_build_time_literal_validation_catches_enum_typos(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    tri = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    tri_asset = lib.add("tri", tri, kind="geometry", source="test", author="test", license="MIT")
    char = kata.Character(lib).apply(kata.algorithms.source.load, "mesh", value=tri_asset)

    with pytest.raises(kata.Refused, match=r"parameter 'section' of 'hair_cards' must be one of .* got 'cresant'"):
        char.apply(hair.hair_cards, "cards", guides="mesh", section="cresant")

    with pytest.raises(kata.Refused, match=r"parameter 'pattern' of 'curve_braid' must be one of .* got 'four_strand'"):
        char.apply(curve.curve_braid, "braid", curves="mesh", pattern="four_strand")

    with pytest.raises(kata.Refused, match=r"parameter 'mode' of 'fair' must be one of .* got 'cotan'"):
        char.apply(shape.fair, "faired", geometry="mesh", mode="cotan", radius_m=0.1)

    with pytest.raises(kata.Refused, match=r"parameter 'brush' of 'stroke' must be one of .* got 'carve'"):
        char.apply(sculpt.stroke, "stroked", geometry="mesh", curve=[[0, 0, 0], [1, 0, 0]], brush="carve", radius_m=0.2)

    with pytest.raises(kata.Refused, match=r"parameter 'on_inversion' of 'tet_update' must be one of .* got 'ignore'"):
        char.apply(volume.tet_update, "vol", volume="mesh", geometry="mesh", on_inversion="ignore")


def test_spec_character_reports_and_hybrid_input_parameter_types() -> None:
    # P2-5: Character.reports is exposed in kata.spec("api") and kata.spec("Character.reports").
    rep_spec = kata.spec("Character.reports")
    assert rep_spec["name"] == "Character.reports"
    assert "reports" in rep_spec["signature"]
    assert rep_spec["summary"]
    api_char_names = {entry["name"] for entry in kata.spec("api")["character"]}
    assert {"Character.reports", "Character.warnings", "Character.earlier_warnings"} <= api_char_names

    # P2-5: surface.surface_trace_guides exposes ArrayLike alternative on hybrid roots input.
    roots_spec = kata.spec("surface.surface_trace_guides")["inputs"]["roots"]
    assert roots_spec["type"] == ["Geometry"]
    assert roots_spec["parameter_types"] == ["ArrayLike"]

    # All public Character members appear in kata.spec("api") and individual lookup works cleanly.
    expected_char_members = {
        "Character.attributes",
        "Character.changed",
        "Character.connections",
        "Character.parts",
        "Character.pending",
        "Character.steps",
        "Character.values",
    }
    assert expected_char_members <= api_char_names
    for member in sorted(expected_char_members):
        entry = kata.spec(member)
        assert entry["name"] == member
        assert entry["summary"]
        assert entry["doc"]

    # Parameter annotations are cleanly formatted (never raw "<class '...'>").
    bind_params = kata.spec("bind_chains")["parameters"]
    assert bind_params["falloff_m"]["type"] == "float"
    assert bind_params["smooth_iters"]["type"] == "int"
    for step_id in kata.spec()["steps"]:
        for param_name, param_meta in kata.spec(step_id)["parameters"].items():
            assert "<class '" not in param_meta["type"], (step_id, param_name, param_meta["type"])


def test_publish_without_source_file_raises_clear_value_error(tmp_path: Path) -> None:
    lib = kata.Library(tmp_path / "lib")
    ns: dict[str, object] = {}
    exec("def dynamic_op(g):\n    return g\n", ns)  # noqa: S102
    dynamic_fn = ns["dynamic_op"]
    assert callable(dynamic_fn)

    with pytest.raises(ValueError, match="real Python source file"):
        kata.algorithm.publish(lib, dynamic_fn, id="agent/dynamic", source="test", author="test", license="MIT")

    with pytest.raises(ValueError, match="real Python source file"):
        kata.algorithm.publish(lib, len, id="agent/builtin", source="test", author="test", license="MIT")


@pytest.mark.parametrize(
    ("words", "id"),
    [
        ("eyelash", "layer_strip"),
        ("lashes", "layer_strip"),
        ("eyebrow", "layer_strip"),
        ("eyelid", "eye_rig"),
        ("blink closed lid", "eye_rig"),
        ("iris", "eye_layers"),
    ],
)
def test_the_eye_is_found_by_the_words_for_it(words: str, id: str) -> None:
    assert id in {entry["id"] for entry in kata.spec(search=words)["steps"]}


def test_curve_sample_spec_and_unknown_keyword_errors() -> None:
    info = kata.spec("surface.curve_sample")
    assert info == kata.spec("curve_sample")
    assert set(info["parameters"]) == {"curve", "count", "t", "s_m", "tolerance_m"}
    doc = info["doc"]
    for token in (
        "length_m",
        "samples",
        "point",
        "d1",
        "d2",
        "tangent",
        "curvature_per_m",
        "weights",
        "offset",
        "count",
        "s_m",
        "tolerance_m",
    ):
        assert token in doc

    line = {"order": ["a", "b"], "controls": {"a": [0, 0, 0], "b": [1, 0, 0]}, "linear": True}
    expected_msg = (
        r"curve_sample\(\) got an unexpected keyword argument 'n'; "
        r"valid parameters: count, curve, s_m, t, tolerance_m"
    )
    with pytest.raises(TypeError, match=expected_msg):
        surface.curve_sample(line, n=5)  # type: ignore[call-arg]

    tri = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
    with pytest.raises(TypeError, match=r"weld\(\) got an unexpected keyword argument 'bogus'; valid parameters:"):
        mesh.weld(tri, bogus=1)

    def _pos_only(x: int, /) -> int:
        return x

    with pytest.raises(TypeError) as exc_info:
        kata.algorithm._check_keywords(inspect.signature(_pos_only), "pos_only", {"x": 1})  # noqa: SLF001
    assert str(exc_info.value) == "pos_only() got an unexpected keyword argument 'x'"
