"""An evaluated surface follows a coarse simulation mesh without a second limit evaluation."""

import numpy as np
import pytest

from kata import Data, Geometry
from kata.algorithms import deform, simulate, surface, volume
from kata.core import packing
from kata.kernels import native
from tests.algorithms.test_deform import _cube_cage


def _patch() -> Geometry:
    return Geometry.polygons(
        [[x, y, 0.002] for y in [0.01, 0.04] for x in [-0.01, 0.05, 0.09]],
        [[0, 1, 4, 3], [1, 2, 5, 4]],
        4,
        point_ids=[2**63 + i for i in range(6)],
        face_ids=[43, 37],
    ).replace(
        point={"morph/up": np.tile([0, 0, 0.001], (6, 1))},
        corner={
            "uv": [[0.0, 0.0], [0.4, 0.0], [0.4, 1.0], [0.0, 1.0], [0.6, 0.0], [1.0, 0.0], [1.0, 1.0], [0.6, 1.0]],
            "normal": np.tile([0, 0, 1.0], (8, 1)),
            "tangent": np.tile([1.0, 0, 0, -1.0], (8, 1)),
        },
        face={"region/side": [True, False]},
    )


def _cage() -> Geometry:
    return Geometry.polygons(
        [[0, 0, 0], [0.1, 0, 0], [0.1, 0.05, 0], [0, 0.05, 0]], [0, 1, 2, 3], 4, point_ids=[43, 11, 23, 78]
    )


def test_surface_cage_identity_rigid_frame_and_seams() -> None:
    fine, cage = _patch(), _cage()
    binding, info = deform.cage_bind(fine, cage, method="surface")
    assert info["bound"] == len(fine.point["id"])
    rest, _ = deform.cage_deform(fine, binding, cage)
    np.testing.assert_array_equal(rest.point["position"], fine.point["position"])
    rotation = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    shift = np.array([0.3, -0.2, 0.1])
    points = cage.point["position"] @ rotation.T + shift
    # A reordered point table is equivalent when stable IDs and winding agree.
    reordered = Geometry.polygons(points[::-1], [3, 2, 1, 0], 4, point_ids=cage.point["id"][::-1])
    moved, _ = deform.cage_deform(fine, binding, reordered)
    np.testing.assert_allclose(moved.point["position"], fine.point["position"] @ rotation.T + shift, rtol=0, atol=1e-6)
    np.testing.assert_allclose(moved.corner["normal"], fine.corner["normal"] @ rotation.T, rtol=0, atol=1e-6)
    np.testing.assert_allclose(moved.corner["tangent"], np.tile([0, 1, 0, -1], (8, 1)), rtol=0, atol=1e-6)
    np.testing.assert_allclose(moved.point["morph/up"], fine.point["morph/up"] @ rotation.T, rtol=0, atol=1e-6)
    for level, column in (("point", "id"), ("corner", "uv"), ("face", "id"), ("face", "region/side"), ("face", "size")):
        np.testing.assert_array_equal(getattr(moved, level)[column], getattr(fine, level)[column])


def test_bending_stretching_offsets_stay_continuous() -> None:
    cage = surface.subd_cage([[[x, y, 0] for x in [-0.05, 0, 0.05]] for y in [0.0, 0.05]])
    fine = surface.subd_cage([[[x, y, 0.002] for x in np.linspace(-0.05, 0.05, 101)] for y in [0.0, 0.05]])
    bind, _ = deform.cage_bind(fine, cage, method="surface")
    bent = cage.point["position"].copy()
    bent[:, 2] = np.abs(bent[:, 0]) * 0.4
    bent[:, 0] *= 1.2
    moved, _ = deform.cage_deform(fine, bind, cage.replace(point={"position": bent}))
    xyz = moved.point["position"].reshape(2, -1, 3)
    assert np.max(np.linalg.norm(np.diff(xyz, axis=1), axis=2)) < 0.0014
    assert np.min(np.diff(xyz[:, :, 0], axis=1)) > 0.0011
    np.testing.assert_allclose(xyz[:, 50, 2], 0.002, atol=2e-5)
    np.testing.assert_allclose(xyz[:, 0, 2], 0.02 + 0.002 / np.hypot(1, 0.4 / 1.2), atol=1e-6)


@pytest.mark.solver
def test_embedded_limit_mesh_follows_solve_without_radial_shrinkage() -> None:
    angles = np.arange(8) * np.pi / 4
    cage = surface.subd_cage(
        [[[0.1 * np.cos(a), 0.1 * np.sin(a), z] for a in angles] for z in [-0.04, 0.0, 0.04]], closed=True
    )
    evaluated, _ = surface.subd_evaluate(cage, level=2)
    # Match the fine rest surface to the contact radius before binding it.
    xyz = evaluated.point["position"].copy()
    xyz[:, :2] *= 0.1 / np.linalg.norm(xyz[:, :2], axis=1, keepdims=True)
    fine = evaluated.replace(point={"position": xyz})
    binding, _ = deform.cage_bind(fine, cage, method="surface")
    soft = simulate.soften(cage, material={"kind": "membrane", "tension_n_m": 20.0, "area_n_m": 40.0})
    loads = {int(i): [0, 0, 0.05] for i in cage.point["id"]}
    solved, report = simulate.soft_solve(
        cage=soft,
        bodies={"cage": {"guide_n_m": 10.0, "loads_n": loads}},
        backend="stark",
        iterations=100,
        tolerance_n=1e-6,
    )
    assert report["progress"]["converged"]
    moved, _ = deform.cage_deform(fine, binding, solved["cage"])
    np.testing.assert_allclose(moved.point["position"], xyz + np.array([0, 0, 0.005]), atol=1e-6, rtol=0)
    naive, _ = surface.subd_evaluate(cage.replace(point={"position": solved["cage"].arrays["position"]}), level=2)
    assert np.max(np.linalg.norm(naive.point["position"][:, :2], axis=1)) < 0.095


def test_surface_binding_rejects_changed_topology_ids_and_invalid_coordinates() -> None:
    fine, cage = _patch(), _cage()
    binding, _ = deform.cage_bind(fine, cage, method="surface")
    for bad in (
        cage.replace(point={"id": [43, 11, 23, 79]}),
        cage.replace(point={"id": [43, 11, 23, 23]}),
        cage.replace(corner={"point": [0, 3, 2, 1]}),
        cage.replace(face={"id": [87]}),
        cage.replace(point={"position": np.zeros((4, 3))}),
        cage.replace(point={"position": np.full((4, 3), np.nan)}),
        Data({}, arrays={"id": cage.point["id"], "position": cage.point["position"]}),
    ):
        with pytest.raises(ValueError, match=r"topology|IDs|degenerate|finite"):
            deform.cage_deform(fine, binding, bad)
    with pytest.raises(ValueError, match="target topology"):
        deform.cage_deform(fine.replace(point={"id": fine.point["id"][::-1]}), binding, cage)
    with pytest.raises(ValueError, match="finite"):
        deform.cage_bind(fine.replace(point={"position": np.full((6, 3), np.inf)}), cage, method="surface")


@pytest.mark.parametrize("transport", ["surface", "vertex", "none"])
def test_cage_fold_audit_distinguishes_half_turn_from_inversion(transport: str) -> None:
    fine, cage = _patch(), _cage()
    binding, _ = deform.cage_bind(fine, cage, method="surface")
    rotation = np.diag([1.0, -1.0, -1.0])
    shift = np.array([0.15, 0.1, 0.0])
    turned = cage.replace(point={"position": cage.point["position"] @ rotation + shift})
    out, report = deform.cage_deform(fine, binding, turned, transport=transport)
    np.testing.assert_allclose(out.point["position"], fine.point["position"] @ rotation + shift, atol=1e-6, rtol=0)
    assert report["folds"]["triangles"] == 8
    assert report["folds"]["inverted"] == 0
    assert not report["warnings"]
    folded = cage.replace(point={"position": cage.point["position"] + np.array([0.08, 0.0, 0.0])})
    _, report = deform.cage_deform(fine, binding, folded, weights=[1, 0, 0, 0, 0, 0], transport=transport)
    assert report["folds"]["faces"] == {"rest": [0], "up": [0]}
    assert report["folds"]["inverted"] == 2


@pytest.mark.parametrize("dtype", [bool, str, complex])
def test_cage_rejects_nonnumeric_and_boolean_coordinates(dtype: type) -> None:
    fine, cage = _patch(), _cage()
    binding, _ = deform.cage_bind(fine, cage, method="surface")
    coords = cage.point["position"].astype(dtype)
    data = Data(
        {"polygon_topology_digest": binding.value["cage_topology"]}, arrays={"id": cage.point["id"], "position": coords}
    )
    with pytest.raises(TypeError, match="numeric"):
        deform.cage_deform(fine, binding, data)
    with pytest.raises(TypeError, match="numeric"):
        deform.cage_bind(fine, cage.replace(point={"position": coords}), method="surface")


def test_cage_refuses_missing_or_wrong_value_types() -> None:
    fine, cage = _patch(), _cage()
    binding, _ = deform.cage_bind(fine, cage, method="surface")
    with pytest.raises(TypeError, match="gap"):
        deform.cage_deform(fine, binding, cage, gap=True)
    for value in (Data(), Data({})):
        with pytest.raises((ValueError, TypeError), match="cage_bind"):
            deform.cage_deform(fine, value, cage)
    for bad in (True, Data(), Geometry()):
        with pytest.raises((TypeError, ValueError), match="cage"):
            deform.cage_bind(fine, bad, method="surface")
        with pytest.raises((TypeError, ValueError), match="cage"):
            deform.cage_deform(fine, binding, bad)


@pytest.mark.parametrize("dtype", [bool, str])
def test_tet_cage_rejects_castable_non_numeric_nodes(dtype: type) -> None:
    cage = Geometry.polygons([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    vol, _ = volume.tet_volume(
        cage, cells=[[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]], interior_rest=[[0.25, 0.25, 0.25]]
    )
    fine = _patch()
    bound, _ = deform.cage_bind(fine, cage, volume=vol)
    malformed = Data(vol.value, {**vol.arrays, "interior_position": vol.arrays["interior_position"].astype(dtype)})
    with pytest.raises(TypeError, match="numeric"):
        deform.cage_bind(fine, cage, volume=malformed)
    with pytest.raises(TypeError, match="numeric"):
        deform.cage_deform(fine, bound, malformed)


@pytest.mark.parametrize("method", ["surface", "tet", "mvc", "green"])
def test_binding_dtypes_checked_before_both_public_and_native_casts(method: str) -> None:
    cage, vol = _cube_cage()
    fine = _patch()
    binding, _ = deform.cage_bind(fine, cage, method=method, volume=vol if method == "tet" else None)
    mesh = packing.from_geometry(fine)
    index_fields = {"cage_point_id", "point_id", "cage_tris", "face", "tet_verts", "ext_face", "exterior"}
    for name, arr in binding.arrays.items():
        invalid = (bool, str, complex, float) if name in index_fields else (bool, str, complex)
        for dtype in invalid:
            arrays = {**binding.arrays, name: arr.astype(dtype)}
            with pytest.raises(TypeError, match=f"cage binding {name}"):
                deform.cage_deform(fine, Data(binding.value, arrays), cage)
            with pytest.raises(ValueError, match=name):
                native.cage_deform(mesh, method, arrays, cage.point["position"])


def test_surface_binding_allows_real_coordinates_and_integer_indices() -> None:
    cage, fine = _cage(), _patch()
    binding, _ = deform.cage_bind(fine, cage, method="surface")
    arrays = dict(binding.arrays)
    arrays["offset"] = arrays["offset"].astype(np.float32)
    arrays["cage_point_id"] = arrays["cage_point_id"].astype(np.int32)
    arrays["face"] = arrays["face"].astype(np.int64)
    moved, _ = deform.cage_deform(fine, Data(binding.value, arrays), cage)
    np.testing.assert_allclose(moved.point["position"], fine.point["position"], atol=1e-6)


def test_mixed_boolean_positions_are_rejected_before_inference() -> None:
    points = [[False, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    with pytest.raises(ValueError, match="numeric"):
        Geometry.polygons(points, [0, 1, 2])
    with pytest.raises(ValueError, match="booleans"):
        _cage().replace(point={"position": points})


def test_native_cage_inputs_reject_boolean_arrays() -> None:
    cage, fine = _cage(), _patch()
    binding, _ = deform.cage_bind(fine, cage, method="surface")
    xyz = cage.point["position"]
    with pytest.raises(ValueError, match="targets"):
        native.cage_bind(xyz.astype(bool), xyz, method="surface", cage_tris=packing.triangles(cage))
    with pytest.raises(ValueError, match="cage_curr"):
        native.cage_deform(packing.from_geometry(fine), "surface", binding.arrays, xyz.astype(bool))
    with pytest.raises(ValueError, match="weights"):
        native.cage_deform(packing.from_geometry(fine), "surface", binding.arrays, xyz, weights=np.ones(8, dtype=bool))


@pytest.mark.parametrize("field", ["point_id", "cage_point_id"])
def test_materialized_ids_must_be_unique(field: str) -> None:
    cage, fine = _cage(), _patch()
    binding, _ = deform.cage_bind(fine, cage, method="surface")
    ids = binding.arrays[field].copy()
    ids[1] = ids[3]
    arrays = {**binding.arrays, field: ids}
    with pytest.raises(ValueError, match="duplicate"):
        deform.cage_deform(fine, Data(binding.value, arrays), cage)
    with pytest.raises(ValueError, match=field):
        native.cage_deform(packing.from_geometry(fine), "surface", arrays, cage.point["position"])


@pytest.mark.parametrize("field", ["offset", "cage_rest_pos", "bary", "face", "point_id", "cage_point_id", "cage_tris"])
@pytest.mark.parametrize(
    "bad", [True, np.bool_(0), np.array(1, dtype=bool), np.array(0, dtype=bool), np.array(np.bool_(1), dtype=object)]
)
def test_native_rejects_boolean_sequence_leaves(field: str, bad: object) -> None:
    cage, fine = _cage(), _patch()
    binding, _ = deform.cage_bind(fine, cage, method="surface")
    rows = binding.arrays[field].tolist()
    if isinstance(rows[0], list):
        rows[0][-1] = bad
    else:
        rows[0] = bad
    with pytest.raises(ValueError, match=field):
        native.cage_deform(
            packing.from_geometry(fine), "surface", {**binding.arrays, field: rows}, cage.point["position"]
        )


@pytest.mark.parametrize("bad", [True, np.bool_(1), np.array(1, dtype=bool), np.array(0, dtype=bool)])
def test_native_tet_bind_rejects_boolean_cell_leaves(bad: object) -> None:
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    rows = np.array([[0, 1, 2, 3]], dtype=object).tolist()
    rows[0][1] = bad
    with pytest.raises(ValueError, match="cells"):
        native.cage_bind(points, points, method="tet", cells=rows)


@pytest.mark.parametrize(
    ("field", "values"),
    [
        ("localized", ["false", {}, {"x": 1}, 0, 1, None]),
        ("cage_surface_count", [True, 4.0, -5, "4", 3]),
        ("cage_interior_count", [False, True, 0.5, -5, "0", 1]),
    ],
)
def test_cage_metadata_does_not_coerce_values(field: str, values: list[object]) -> None:
    cage, fine = _cage(), _patch()
    binding, _ = deform.cage_bind(fine, cage, method="surface")
    for bad in values:
        with pytest.raises((TypeError, ValueError), match=field):
            deform.cage_deform(fine, Data({**binding.value, field: bad}, binding.arrays), cage)


@pytest.mark.parametrize("localized", [True, False])
def test_saved_target_id_coverage_and_live_row_reordering(*, localized: bool) -> None:
    cage, fine = _cage(), _patch()
    binding, _ = deform.cage_bind(fine, cage, method="surface", region="side" if localized else None)
    ids = binding.arrays["point_id"].copy()
    ids[0] = 9999999
    arrays = {**binding.arrays, "point_id": ids}
    with pytest.raises(ValueError, match="point_id"):
        deform.cage_deform(fine, Data(binding.value, arrays), cage)
    with pytest.raises(ValueError, match="point_id"):
        native.cage_deform(
            packing.from_geometry(fine), "surface", arrays, cage.point["position"], allow_unbound=localized
        )
    if localized:
        with pytest.raises(ValueError, match="cover every"):
            deform.cage_deform(fine, Data({**binding.value, "localized": False}, binding.arrays), cage)
    shift = np.array([0.01, 0.0, 0.0])
    order = np.array([3, 1, 0, 2])
    live = cage.replace(
        point={"id": cage.point["id"][order], "position": cage.point["position"][order] + shift},
        corner={"point": np.argsort(order)[cage.corner["point"]]},
    )
    target = fine.replace(
        point={key: col[::-1] for key, col in fine.point.items()},
        corner={"point": len(fine.point["id"]) - 1 - fine.corner["point"]},
    )
    out, report = deform.cage_deform(target, binding, live)
    selected = np.isin(target.point["id"], binding.arrays["point_id"])
    np.testing.assert_allclose(out.point["position"], target.point["position"] + selected[:, None] * shift, atol=1e-6)
    assert not report["warnings"]
