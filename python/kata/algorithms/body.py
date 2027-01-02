"""Change body proportions, shape muscles, fit bones inside the body, check its open ends."""

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, Required, TypedDict

import numpy as np
from numpy.typing import ArrayLike

from kata.core import packing, selection
from kata.core.algorithm import points_by_output, query, register
from kata.core.arguments import Finite, NonNegative, NonNegativeInt, Positive, PositiveInt, Range, Vec3
from kata.core.value import Geometry, Skeleton
from kata.kernels import native
from kata.kernels.native import body as native_body


class BodySegmentSpec(TypedDict, total=False):
    """One rigid or long-bone segment shared by `body_proportion` and `structure_align`.

    - `name`: unique segment name.
    - `axis`: two landmark names `[parent, child]` defining the segment axis.
    - `side`: transverse reference, either a fixed `[x, y, z]` direction or two landmark names `[from, to]`.
    - `kind`: `"rigid"` (uniform scale) or `"long"` (shaft stretches while `ends` stay unscaled).
    - `parts`: bone/part names carried by this segment.
    - `twist`: optional two landmark names measuring axial twist.
    - `pin`: optional landmark name pinning the segment origin.
    """

    name: Required[str]
    axis: Required[Sequence[str]]
    side: Required[Sequence[float] | Sequence[str]]
    kind: Required[Literal["rigid", "long"]]
    parts: Required[Sequence[str]]
    twist: Sequence[str] | None
    pin: str | None


class StructureRuleSpec(TypedDict, total=False):
    """How a landmark's target is found in `structure_align`. Give exactly one key:

    - `joint`: name of a target joint in `joints`.
    - `carry`: segment name that carries this landmark rigidly.
    - `similar`: `[from, to]` landmark pair defining a similarity rule.
    """

    joint: str
    carry: str
    similar: Sequence[str]


StructureBodySpec = TypedDict(
    "StructureBodySpec",
    {
        "from": Sequence[str],
        "passes": NonNegativeInt,
    },
)
StructureBodySpec.__doc__ = "Segments used to estimate overall body scale (`from`) and smoothing `passes`."


class StructureAttachmentMoveSpec(TypedDict, total=False):
    """Slide and turn of one muscle attachment along/around its bone's segment axis."""

    slide_m: Finite
    turn_deg: Finite


class StructureMuscleSpec(TypedDict, total=False):
    """Muscle attachment and belly configuration inside `structure_align(layout=...)`."""

    segments: Required[Sequence[str]]
    attachment_bones: Sequence[str] | None
    belly_scale: float | None
    moves: Mapping[str, StructureAttachmentMoveSpec]


class StructureFitSpec(TypedDict):
    """Skin-clearance settling settings inside `structure_align(layout=...)`."""

    rigid: Sequence[str]
    chains: Sequence[Sequence[str]]
    clearance_m: Mapping[str, Finite]
    target_m: Positive
    turn_deg: Positive
    hinge_m: Positive
    stride: PositiveInt
    rounds: PositiveInt
    iterations: NonNegativeInt


class StructureLayoutSpec(TypedDict):
    """Atlas bone and muscle layout for `structure_align(layout=...)`."""

    landmarks: Mapping[str, Vec3]
    rules: Mapping[str, StructureRuleSpec]
    segments: Sequence[BodySegmentSpec]
    body: StructureBodySpec
    ends: Finite
    muscles: Mapping[str, StructureMuscleSpec]
    falloff_m: Positive
    touch_m: NonNegative
    limit_m: NonNegative
    fit: StructureFitSpec
    joint_m: NonNegative


class ProportionLayoutSpec(TypedDict, total=False):
    """Rest landmark and segment layout for `body_proportion(layout=...)`."""

    landmarks: Required[Mapping[str, Vec3]]
    segments: Required[Sequence[BodySegmentSpec]]
    ends: Required[Annotated[float, Range(ge=0, lt=0.5)]]
    mounts: Mapping[str, str]


class ProportionProfileSpec(TypedDict, total=False):
    """Transverse scale for a long segment: uniform multiplier `> 0`, or stations `[[t, scale], ...]`."""

    width: float | Sequence[Sequence[float]] | None
    depth: float | Sequence[Sequence[float]] | None


class ProportionControlsSpec(TypedDict, total=False):
    """Proportion edits for `body_proportion(controls=...)`."""

    length_scale: Mapping[str, Positive]
    profiles: Mapping[str, ProportionProfileSpec]
    roll_deg: Mapping[str, Finite]
    shift_m: Mapping[str, Vec3]
    targets_m: Mapping[str, Vec3]


@register(id="structure_align", point_sources=points_by_output())
def structure_align(
    skin: Geometry,
    *,
    layout: StructureLayoutSpec | Mapping[str, Any],
    joints: Mapping[str, Vec3],
    **parts: Geometry,
) -> tuple[dict[str, Geometry], dict[str, Any]]:
    """Move bones and muscles to where the joints are now, inside the skin: each bone with its muscles.

    Fit segment bones under closed skin and carry their muscles to target joints in metres.

    >>> from kata.core.value import Geometry
    >>> skin = Geometry.polygons([[0,0,0],[4,0,0],[0,4,0],[0,0,4]], [0,2,1,0,1,3,0,3,2,1,2,3])
    >>> points = {"a":[1,1,1],"b":[1,2,1]}
    >>> segment = dict(name="bar",axis=["a","b"],side=[1,0,0],kind="rigid",parts=["bone"])
    >>> fit = dict(rigid=[], chains=[], clearance_m={}, target_m=.02, turn_deg=10, hinge_m=.001,
    ...            stride=1, rounds=2, iterations=40)
    >>> layout = dict(landmarks=points, rules={k:dict(joint=k) for k in points}, segments=[segment],
    ...               body={"from":["bar"],"passes":2}, ends=.2, muscles={}, falloff_m=.04,
    ...               touch_m=.001, limit_m=.03, fit=fit, joint_m=.25)
    >>> moved, report = structure_align(skin, layout=layout, joints=points, bone=skin)
    >>> report["body_size"]
    1.0
    """
    moved, report = native.structure_align(
        packing.from_geometry(skin), layout, joints, {k: packing.from_geometry(v) for k, v in parts.items()}
    )
    return {k: packing.to_geometry(v, parts[k].whole) for k, v in moved.items()}, report


def _reject_bool_ids(value: Any, *, label: str) -> None:
    if isinstance(value, bool | np.bool_):
        message = f"{label} needs integer point IDs, got a boolean"
        raise TypeError(message)
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "b" or (
            value.dtype.hasobject and any(isinstance(x, bool | np.bool_) for x in value.flat)
        ):
            message = f"{label} needs integer point IDs, got a boolean"
            raise TypeError(message)
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            _reject_bool_ids(k, label=label)
            _reject_bool_ids(v, label=label)
        return
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        for item in value:
            _reject_bool_ids(item, label=label)


def _cuff_chains(
    geometry: Geometry,
    cuffs: Sequence[str | Sequence[int | str] | selection.Selector]
    | Mapping[str, str | Sequence[int | str] | selection.Selector],
    *,
    label: str,
) -> dict[str, list[int]]:
    if isinstance(cuffs, str | bytes | bytearray) or not isinstance(cuffs, Mapping | Sequence):
        message = f"{label} must be a sequence or mapping of cuff names/point IDs, got {type(cuffs).__name__}"
        raise TypeError(message)
    if isinstance(cuffs, Mapping) and selection.is_selector(cuffs):
        message = (
            f"{label}: pass a named cuff mapping (e.g. {{'neck': selector}}) or a sequence of cuffs "
            f"(e.g. [selector]), not a bare Selector with keys {sorted(cuffs)}"
        )
        raise ValueError(message)
    items: list[tuple[str, str | Sequence[int | str] | selection.Selector]] = (
        [(str(k), v) for k, v in cuffs.items()]
        if isinstance(cuffs, Mapping)
        else [(v if isinstance(v, str) else f"cuff_{i}", v) for i, v in enumerate(cuffs)]
    )
    resolved: dict[str, list[int]] = {}
    for name, spec in items:
        item_label = f"{label}[{name!r}]"
        _reject_bool_ids(spec, label=item_label)
        chain, closed = selection.chain_ids(geometry, spec, label=item_label)
        ids = [*chain, chain[0]] if closed else chain
        rows, _ = selection.lookup_ids(geometry.point["id"], ids, name=item_label, label="cuff point")
        resolved[name] = rows.tolist()
    return resolved


@register(id="body_proportion", point_sources=points_by_output())
def body_proportion(  # noqa: PLR0913
    *,
    layout: ProportionLayoutSpec | Mapping[str, Any],
    controls: ProportionControlsSpec | Mapping[str, Any],
    skeleton: Skeleton | None = None,
    skin: Geometry | None = None,
    mirror: bool = False,
    pinned_cuffs: Sequence[str | Sequence[int | str] | selection.Selector]
    | Mapping[str, str | Sequence[int | str] | selection.Selector]
    | None = None,
    cuff_mode: Literal["rigid", "fixed"] = "rigid",
    respect_stiffness: bool = True,
    **parts: Geometry,
) -> tuple[dict[str, Geometry | Skeleton], dict[str, Any]]:
    """Change body proportions: longer legs, wider shoulders, a slimmer waist, with skeleton, muscles and skin together.

    Edit segment lengths, profiles, joint targets and an optional continuous skin mesh.

    Passing a rig reserves the output key `skeleton`; passing `skin` reserves the output key `skin`.
    When `skin` is provided, it deforms smoothly across all layout segments (using skin weights when rigged,
    or smooth segment-capsule weights on an unrigged quad cage). Set `mirror=True` to mirror one-sided `.L`/`.R`
    controls and enforce exact bilateral X=0 symmetry on `skin`. Pass `pinned_cuffs` (named edge or face regions,
    point-ID chains, or `Selector` expressions) with `cuff_mode="rigid"` (preserve interface ring shape while
    following segment motion) or `"fixed"` (pin cuff vertices in place).

    By default, `point["stiffness"]` blends stretch and profile edits toward the rigid segment frame.
    A value of 1 follows only segment translation and rotation. Set `respect_stiffness=False` for full deformation.

    >>> from kata.core.value import Geometry
    >>> bone = Geometry.polygons([[0,0,0],[0,1,0],[1,0,0]], [0,1,2])
    >>> segment = dict(name="bar",axis=["a","b"],side=[1,0,0],kind="long",parts=["bone"])
    >>> layout = dict(landmarks={"a":[0,0,0],"b":[0,1,0]}, segments=[segment], ends=.2)
    >>> moved, report = body_proportion(layout=layout, controls={"length_scale":{"bar":2}}, bone=bone)
    >>> report["lengths_m"]["bar"]
    2.0
    """
    cuff_specs: list[dict[str, Any]] | None = None
    if pinned_cuffs is not None:
        if skin is None:
            message = "pinned_cuffs requires a skin geometry"
            raise ValueError(message)
        if isinstance(pinned_cuffs, str | bytes | bytearray) or not isinstance(pinned_cuffs, Mapping | Sequence):
            message = (
                f"pinned_cuffs must be a sequence or mapping of cuff names/point IDs, got {type(pinned_cuffs).__name__}"
            )
            raise TypeError(message)
        if isinstance(pinned_cuffs, Mapping) and selection.is_selector(pinned_cuffs):
            message = (
                "pinned_cuffs: pass a named cuff mapping (e.g. {'neck': selector}) or a sequence "
                f"(e.g. [selector]), not a bare Selector with keys {sorted(pinned_cuffs)}"
            )
            raise ValueError(message)
        items: list[tuple[str, str | Sequence[int | str] | selection.Selector]] = (
            [(str(k), v) for k, v in pinned_cuffs.items()]
            if isinstance(pinned_cuffs, Mapping)
            else [(v if isinstance(v, str) else f"cuff_{i}", v) for i, v in enumerate(pinned_cuffs)]
        )
        cuff_specs = []
        for name, spec in items:
            item_label = f"pinned_cuffs[{name!r}]"
            _reject_bool_ids(spec, label=item_label)
            ids = selection.point_ids(skin, spec, label=item_label, allow_face_regions=True)
            rows, _ = selection.lookup_ids(skin.point["id"], ids, name=item_label, label="cuff point")
            cuff_specs.append({"name": name, "vertices": rows.tolist()})

    moved, joint, report = native_body.body_proportion(
        layout,
        controls,
        {k: packing.from_geometry(v) for k, v in parts.items()},
        None if skeleton is None else packing.from_skeleton(skeleton),
        respect_stiffness=respect_stiffness,
        skin=None if skin is None else packing.from_geometry(skin),
        mirror=mirror,
        pinned_cuffs=cuff_specs,
        cuff_mode=cuff_mode,
    )
    originals = {**parts, **({"skin": skin} if skin is not None else {})}
    result: dict[str, Geometry | Skeleton] = {k: packing.to_geometry(v, originals[k].whole) for k, v in moved.items()}
    if skeleton is not None:
        result["skeleton"] = Skeleton(skeleton.names, {**skeleton.joint, **joint})
    return result, report


@query(id="cuff_check")
def cuff_check(  # noqa: PLR0913
    geometry: Geometry,
    *,
    cuffs: Mapping[str, str | Sequence[int | str] | selection.Selector] | None = None,
    reference: Geometry | None = None,
    reference_cuffs: Mapping[str, str | Sequence[int | str] | selection.Selector] | None = None,
    skeleton: Skeleton | None = None,
    symmetry_axis: Literal["x", "y", "z"] = "x",
) -> dict[str, Any]:
    """Check whether neck, wrist and ankle openings match, to swap heads, hands and feet: counts, flatness, symmetry.

    Measure modular basemodel open-loop cuffs: vertex counts, planarity, edge lengths, symmetry and alignment.

    Discovers all open boundary loops automatically (labeled by protocol joints when `skeleton` is provided),
    or inspects explicitly named edge lines, point-ID chains, or edge `Selector` expressions in `cuffs`. When
    `reference` is given (for example a mating head, hand or foot cage), reports cross-part alignment distances,
    vertex count differences, perimeter ratios and normal angles without imposing pass/fail gates.

    >>> from kata.core.value import Geometry
    >>> ring = [[1,0,0],[0,0,1],[-1,0,0],[0,0,-1],[1,1,0],[0,1,1],[-1,1,0],[0,1,-1]]
    >>> tube = Geometry.polygons(ring, [[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]], 4)
    >>> report = cuff_check(tube)
    >>> report["loop_count"], sorted(c["vertex_count"] for c in report["cuffs"].values())
    (2, [4, 4])
    """
    axis_map = {"x": 0, "y": 1, "z": 2}
    if not isinstance(symmetry_axis, str) or symmetry_axis not in axis_map:
        message = f"symmetry_axis must be 'x', 'y', or 'z', got {symmetry_axis!r}"
        raise ValueError(message)
    axis_index = axis_map[symmetry_axis]
    resolved_cuffs = None if cuffs is None else _cuff_chains(geometry, cuffs, label="cuffs")
    resolved_ref_cuffs = (
        None
        if reference is None or reference_cuffs is None
        else _cuff_chains(reference, reference_cuffs, label="reference_cuffs")
    )
    joints: dict[str, list[float]] | None = None
    if skeleton is not None:
        world = native.world_matrices(packing.from_skeleton(skeleton))[:, :3, 3].astype(float).tolist()
        joints = dict(zip(skeleton.names, world, strict=True))
    return native_body.body_cuff_check(
        packing.from_geometry(geometry),
        cuffs=resolved_cuffs,
        reference=None if reference is None else packing.from_geometry(reference),
        reference_cuffs=resolved_ref_cuffs,
        joints=joints,
        symmetry_axis=axis_index,
    )


class MuscleSectionSpec(TypedDict, total=False):
    """Cross-section adjustment at station `at` in `(0, 1)` along a muscle (strictly increasing)."""

    at: Required[Annotated[float, Range(gt=0, lt=1)]]
    width_scale: Positive
    depth_scale: Positive
    guide_m: Vec3
    roll_deg: Finite


class MuscleProfileSpec(TypedDict, total=False):
    """Cross-section controls for `muscle_profile`."""

    long_axis: Required[Vec3]
    width_axis: Required[Vec3]
    fixed: Required[str | Sequence[int | str] | selection.Selector]
    width_scale: Positive
    depth_scale: Positive
    guide_m: Vec3
    sections: Sequence[MuscleSectionSpec]


class MuscleShapeSpec(TypedDict, total=False):
    """Cross-section controls for `muscle_shape`. Both ends stay fixed at `origin_ids` and `insertion_ids`."""

    width_axis: Required[Vec3]
    width_scale: Positive
    depth_scale: Positive
    guide_m: Vec3
    sections: Sequence[MuscleSectionSpec]


@register(id="muscle_profile")
def muscle_profile(
    geometry: Geometry, *, profile: MuscleProfileSpec | Mapping[str, Any]
) -> tuple[Geometry, dict[str, Any]]:
    """Shape the bulge of a muscle along its length: thicker, flatter, a bigger belly. Its ends stay in place.

    Shape each shell along long_axis with transverse width_axis and fixed points.

    `profile["fixed"]` accepts stable point IDs, line/landmark/face-region names, or a `Selector` expression.
    Set width_scale, depth_scale, guide_m or sections to edit the belly. Ends stay in place.
    A posed edit turns displacement back into the stored rest frame.

    >>> from kata.core.value import Geometry
    >>> strip = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0],[1,1,0],[0,2,0],[1,2,0]],
    ...                           [[0,1,3,2],[2,3,5,4]], 4)
    >>> controls = dict(long_axis=[0,1,0], width_axis=[1,0,0], fixed=[], width_scale=2)
    >>> shaped, report = muscle_profile(strip, profile=controls)
    >>> report["moved"]
    2
    """
    resolved = profile
    if isinstance(profile, Mapping) and "fixed" in profile and profile["fixed"] is not None:
        fixed_ids = selection.point_ids(geometry, profile["fixed"], label="profile['fixed']", allow_face_regions=True)
        rows, _ = selection.lookup_ids(geometry.point["id"], fixed_ids, name="profile['fixed']", label="fixed point")
        resolved = {**profile, "fixed": [int(pid) for pid in geometry.point["id"][rows].tolist()]}
    moved, report = native.muscle_profile(packing.from_geometry(geometry), resolved)
    return packing.to_geometry(moved, geometry.whole), report


@register(id="muscle_shape")
def muscle_shape(
    geometry: Geometry,
    *,
    origin_ids: str | Sequence[int | str] | ArrayLike | selection.Selector,
    insertion_ids: str | Sequence[int | str] | ArrayLike | selection.Selector,
    shape: MuscleShapeSpec | Mapping[str, Any],
) -> tuple[Geometry, dict[str, Any]]:
    """Make a muscle, such as a biceps, taper towards the two places where it attaches.

    Taper a muscle between two patches of points by relative surface distance.

    `origin_ids` and `insertion_ids` accept stable point IDs, line/landmark/face-region names, or `Selector`
    expressions. Supply width_axis and optional width_scale, depth_scale, guide_m and sections in shape.
    Both ends stay still. Use bind and follow separately to attach them to supports.

    >>> from kata.core.value import Geometry
    >>> strip = Geometry.polygons([[0,0,0],[1,0,0],[0,1,0],[1,1,0],[0,2,0],[1,2,0]],
    ...                           [[0,1,3,2],[2,3,5,4]], 4, point_ids=[1,2,3,4,5,6])
    >>> shaped, report = muscle_shape(strip, origin_ids=[1,2], insertion_ids=[5,6],
    ...                               shape=dict(width_axis=[1,0,0], guide_m=[0,0,1]))
    >>> float(shaped.point["position"][2,2])
    1.0
    """
    if "origin" in shape or "insertion" in shape:
        message = "Supply endpoints through origin_ids and insertion_ids outside shape"
        raise ValueError(message)
    origin_resolved = selection.point_ids(geometry, origin_ids, label="origin_ids", allow_face_regions=True)
    origin_rows, _ = selection.lookup_ids(
        geometry.point["id"], origin_resolved, name="origin_ids", label="origin point"
    )
    insertion_resolved = selection.point_ids(geometry, insertion_ids, label="insertion_ids", allow_face_regions=True)
    insertion_rows, _ = selection.lookup_ids(
        geometry.point["id"], insertion_resolved, name="insertion_ids", label="insertion point"
    )
    controls = {
        **shape,
        "origin": [int(pid) for pid in geometry.point["id"][origin_rows].tolist()],
        "insertion": [int(pid) for pid in geometry.point["id"][insertion_rows].tolist()],
    }
    moved, report = native.muscle_shape(packing.from_geometry(geometry), controls)
    return packing.to_geometry(moved, geometry.whole), report
