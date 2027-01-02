from collections.abc import Mapping, Sequence
from os import PathLike
from typing import Any, Self, final

import numpy as np
from numpy.typing import ArrayLike, NDArray

ABI_FINGERPRINT: str

type _Anchor = tuple[int, tuple[float, float, float]]
type _Floats = NDArray[np.float32]
type _Attribute = ArrayLike | Mapping[str, Any]

@final
class Morph:
    def __new__(cls, positions: ArrayLike, normals: ArrayLike | None = None) -> Self: ...
    @property
    def positions(self) -> _Floats: ...
    @property
    def normals(self) -> _Floats | None: ...

@final
class Part:
    def __new__(
        cls,
        positions: ArrayLike,
        indices: ArrayLike,
        *,
        polygon_sizes: ArrayLike | None = None,
        point_ids: ArrayLike | None = None,
        face_ids: ArrayLike | None = None,
        normals: ArrayLike | None = None,
        uvs: ArrayLike | None = None,
        joints: ArrayLike | None = None,
        weights: ArrayLike | None = None,
        attributes: Mapping[str, _Attribute] | None = None,
        morphs: Mapping[str, Morph] | None = None,
        regions: Mapping[str, ArrayLike] | None = None,
        landmarks: Mapping[str, _Anchor] | None = None,
        material: str | None = None,
        smooth_grazing: bool | None = None,
    ) -> Self: ...
    @property
    def positions(self) -> _Floats: ...
    @property
    def indices(self) -> NDArray[np.uint32]: ...
    @property
    def polygon_sizes(self) -> NDArray[np.uint32] | None: ...
    @property
    def point_ids(self) -> NDArray[np.uint64]: ...
    @property
    def face_ids(self) -> NDArray[np.uint64]: ...
    @property
    def normals(self) -> _Floats | None: ...
    @property
    def uvs(self) -> _Floats | None: ...
    @property
    def joints(self) -> NDArray[np.uint16] | None: ...
    @property
    def weights(self) -> _Floats | None: ...
    @property
    def attributes(self) -> dict[str, _Floats | NDArray[np.int32]]: ...
    @property
    def attribute_specs(self) -> dict[str, dict[str, Any]]: ...
    @property
    def morphs(self) -> dict[str, Morph]: ...
    @property
    def regions(self) -> dict[str, NDArray[np.uint32]]: ...
    @property
    def landmarks(self) -> dict[str, _Anchor]: ...
    @property
    def material(self) -> str | None: ...
    @property
    def smooth_grazing(self) -> bool | None: ...

@final
class Skeleton:
    def __new__(
        cls,
        names: list[str],
        parents: ArrayLike,
        translations: ArrayLike,
        rotations: ArrayLike,
        scales: ArrayLike,
        inverse_binds: ArrayLike,
        *,
        inherit_scales: ArrayLike | None = None,
        follows: ArrayLike | None = None,
    ) -> Self: ...
    @property
    def names(self) -> list[str]: ...
    @property
    def parents(self) -> NDArray[np.int32]: ...
    @property
    def translations(self) -> _Floats: ...
    @property
    def rotations(self) -> _Floats: ...
    @property
    def scales(self) -> _Floats: ...
    @property
    def inverse_binds(self) -> _Floats: ...
    @property
    def inherit_scales(self) -> NDArray[np.bool_] | None: ...
    @property
    def follows(self) -> NDArray[np.int32] | None: ...

def kernel_connect_bind(driven: Part, supports: Mapping[str, Part], spec: Mapping[str, Any]) -> dict[str, Any]: ...
def kernel_connect_follow(
    driven: Part,
    supports: Mapping[str, Part],
    binding: Mapping[str, Any],
    cover: Mapping[str, Any] | None = None,
    *,
    respect_stiffness: bool = True,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_vertex_normals(positions: ArrayLike, faces: ArrayLike) -> NDArray[np.float32]: ...
def kernel_curl_noise_3d(
    points: ArrayLike,
    *,
    kind: str = "perlin",
    seed: int = 0,
    frequency: float = 4.0,
    octaves: int = 2,
    lacunarity: float = 2.0,
    gain: float = 0.5,
) -> NDArray[np.float32]: ...
def kernel_curve_resample(curves: Part, spec: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_curve_field_deform(curves: Part, spec: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_curve_helix(curves: Part, spec: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_curve_braid(
    curves: Part, spec: Mapping[str, Any], *, surface: Part | None = None
) -> tuple[Part, dict[str, Any]]: ...
def kernel_curve_gather(curves: Part, spec: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_curve_sub_strands(curves: Part, spec: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_curve_clump_bundle(curves: Part, spec: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_curve_resolve_overlap(
    curves: Part, spec: Mapping[str, Any], surface: Part | None = None
) -> tuple[Part, dict[str, Any]]: ...
def kernel_curve_fair(curves: Part, spec: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_curve_curvature(curves: Part) -> dict[str, Any]: ...
def kernel_curve_indent_by_collider(
    curves: Part, surface: Part, pressers: Sequence[Part], spec: Mapping[str, Any]
) -> tuple[Part, dict[str, Any]]: ...
def kernel_curve_wrap_surface(surface: Part, spec: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_curve_knot(spec: Mapping[str, Any], *, surface: Part | None = None) -> tuple[Part, dict[str, Any]]: ...
def kernel_curve_interpolate_guides(
    guides: Part, roots: Part, surface: Part, spec: Mapping[str, Any]
) -> tuple[Part, dict[str, Any]]: ...
def kernel_curve_clump(
    curves: Part, spec: Mapping[str, Any], *, clump_guides: Part | None = None
) -> tuple[Part, dict[str, Any]]: ...
def kernel_curve_align_normal(
    curves: Part, surface: Part, spec: Mapping[str, Any], *, outer_shell: Part | None = None
) -> tuple[Part, dict[str, Any]]: ...
def kernel_hair_cards(
    curves: Part, spec: Mapping[str, Any], *, body: Part | None = None, cover: Part | None = None
) -> tuple[Part, dict[str, Any]]: ...
def kernel_strand_thickness(widths: list[float], shares: list[float]) -> list[float]: ...
def kernel_hair_canopy(
    curves: Part,
    spec: Mapping[str, Any],
    *,
    root_seam: Part | None = None,
    body: Part | None = None,
    cover: Part | None = None,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_hair_sheet(rails: Part, spec: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_world(s: Skeleton | None) -> list[list[list[float]]]: ...
def kernel_brow_design() -> dict[str, Any]: ...
def kernel_brow_rig(
    face: Part,
    known: Mapping[str, Any] | None,
    design: Mapping[str, Any] | None,
    brows: Mapping[str, Any],
    cheek_lift: bool,
) -> tuple[Part, list[str], dict[str, Any], dict[str, Any]]: ...
def kernel_validate_expression_options(options: Mapping[str, Mapping[str, Any]]) -> None: ...
def kernel_eye_design() -> dict[str, Any]: ...
def kernel_eye_rig(
    face: Part,
    skeleton: Skeleton | None,
    known: Mapping[str, Any] | None,
    design: Mapping[str, Any] | None,
    lids: Mapping[str, Any],
    joints: Mapping[str, str],
    supports: Mapping[str, Part],
) -> tuple[Part, Skeleton, dict[str, list[tuple[str, float]]], dict[str, Any], dict[str, Any]]: ...
def kernel_eye_layers(
    face: Part,
    skeleton: Skeleton,
    known: Mapping[str, Any],
    design: Mapping[str, Any] | None,
    selection: Mapping[str, Any],
    joints: Mapping[str, str],
    supports: Mapping[str, Part],
) -> tuple[dict[str, Part], dict[str, Any]]: ...
def kernel_mouth_design() -> dict[str, Any]: ...
def kernel_mouth_rig(
    face: Part,
    skeleton: Skeleton | None,
    known: Mapping[str, Any] | None,
    design: Mapping[str, Any] | None,
    lips: Mapping[str, Any],
    opening: Mapping[str, Any] | None,
    joints: Mapping[str, str],
    keep_existing: bool,
) -> tuple[Part, Skeleton, dict[str, list[tuple[str, float]]], dict[str, Any], dict[str, Any]]: ...
def kernel_mouth_layers(
    face: Part,
    skeleton: Skeleton,
    known: Mapping[str, Any],
    design: Mapping[str, Any] | None,
    selection: Mapping[str, Any],
    joints: Mapping[str, str],
) -> tuple[dict[str, Part], dict[str, Any]]: ...
def kernel_face_measure(
    parts: Mapping[str, Part], skeleton: Skeleton | None, mapping: Mapping[str, Any], options: Mapping[str, Any]
) -> dict[str, Any]: ...
def kernel_anatomy_extract(
    parts: Mapping[str, Part],
    standard: Mapping[str, Any],
    target: str,
    expressions: Mapping[str, Any],
    hints: Mapping[str, Any],
) -> dict[str, Any]: ...
def kernel_annotate(
    parts: Mapping[str, Part], skeleton: Skeleton | None, mapping: Mapping[str, Any], source: str | None, rest: bool
) -> dict[str, Any]: ...
def kernel_protocol() -> dict[str, Any]: ...
def kernel_landmark_names() -> dict[str, list[str]]: ...
def kernel_part_role(path: str) -> str | None: ...
def kernel_frames(
    s: Skeleton | None, joints: Mapping[str, Any] | None, transforms: Mapping[str, Any], targets: Sequence[Any]
) -> dict[str, Any]: ...
def kernel_coupling(s: Skeleton | None, rules: Mapping[str, Any], controls: Mapping[str, Any]) -> dict[str, Any]: ...
def kernel_chains(s: Skeleton | None, parent: int | None, chains: Sequence[Any]) -> Skeleton: ...
def kernel_cluster_chains(
    positions: ArrayLike,
    widths: Sequence[float],
    edges: ArrayLike,
    skeleton: Skeleton,
    parent: str,
    count: int,
    *,
    joints_per_chain: int,
    name: str,
    symmetry_axis: str | None = None,
    start: float = 0.0,
    structures: Sequence[int] | None = None,
) -> tuple[Skeleton, list[dict[str, Any]]]: ...
def kernel_sheet_chains(
    positions: ArrayLike,
    corner_points: ArrayLike,
    face_sizes: ArrayLike,
    skeleton: Skeleton,
    parent: str,
    *,
    chains: int = 8,
    bones_per_chain: int = 4,
    prefix: str = "spring.sheet",
    mirror: bool = True,
    symmetry_axis: str = "x",
    start: float = 0.0,
    root_vertices: Sequence[int] | None = None,
) -> tuple[Skeleton, list[dict[str, Any]], dict[str, Any]]: ...
def kernel_fit_colliders(
    positions: ArrayLike,
    skeleton: Skeleton,
    joint_subsets: Mapping[str, Sequence[int]],
    *,
    kind: str = "auto",
    margin_m: float = 0.005,
    max_colliders_per_joint: int = 1,
    capsule_aspect: float = 1.35,
    groups: Mapping[str, Sequence[str]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]: ...
def kernel_prune(s: Skeleton | None, keep: Sequence[str]) -> Skeleton: ...
def kernel_refit(s: Skeleton | None, shifts: ArrayLike) -> Skeleton: ...
def kernel_retarget(
    source: Skeleton | None,
    target: Skeleton | None,
    names: Sequence[str],
    joints: Mapping[str, str] | None,
    indices: ArrayLike,
    weights: ArrayLike,
) -> tuple[NDArray[np.uint16], NDArray[np.float32]]: ...
def kernel_pose(
    s: Skeleton | None,
    turns: Mapping[str, Any],
    transforms: Mapping[str, Any] | None,
    targets: Sequence[Any] | None,
    drivers: Mapping[str, Any],
    bake: bool,
    space: str = "model",
) -> Skeleton: ...
def kernel_carriers(s: Skeleton | None, drivers: Mapping[str, Any]) -> dict[int, list[tuple[int, float]]]: ...
def kernel_position_remap(positions: ArrayLike) -> NDArray[np.uint32]: ...
def kernel_fair(
    positions: ArrayLike,
    faces: ArrayLike,
    weights: ArrayLike,
    *,
    radius_m: float = 0.0,
    mode: str = "cotangent",
    relax: float = 0.5,
    polygon_sizes: ArrayLike | None = None,
    preserve_volume: float = 0.6,
    iterations: int = 1,
    fix_boundary: bool = True,
) -> tuple[NDArray[np.float32], dict[str, Any]]: ...
def kernel_pose_skin(mesh: Part, matrices: ArrayLike, morphs: Mapping[str, float], bake: bool) -> Part: ...
def kernel_closest_points(
    mesh: Part,
    points: ArrayLike,
    faces: ArrayLike,
    *,
    normals: ArrayLike | None = None,
    max_angle_deg: float | None = None,
    max_distance_m: float | None = None,
) -> dict[str, NDArray[Any]]: ...
def kernel_transfer_weights(mesh: Part, points: ArrayLike, faces: ArrayLike, limit: int) -> dict[str, Any]: ...
def kernel_transfer_weights_robust(
    mesh: Part,
    target_positions: ArrayLike,
    target_triangles: ArrayLike,
    source_faces: ArrayLike,
    limit: int,
    *,
    max_distance_ratio: float = 0.05,
    max_normal_angle_deg: float = 30.0,
) -> dict[str, Any]: ...
def kernel_skin_seams(
    positions: ArrayLike,
    corner_points: ArrayLike,
    face_sizes: ArrayLike,
    joints: ArrayLike,
    weights: ArrayLike,
    cut: Sequence[bool] | None,
) -> tuple[NDArray[np.uint32], list[tuple[int, float]]]: ...
def kernel_skin_compress(mesh: Part, limit: int, min_weight: float, cut: Sequence[bool] | None) -> dict[str, Any]: ...
def kernel_skin_fit(mesh: Part, frames: Sequence[Any], settings: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_fit_bone_transforms(
    rest_positions: ArrayLike,
    triangles: ArrayLike,
    frame_positions: ArrayLike,
    init_matrices: ArrayLike,
    skin_joints: ArrayLike,
    skin_weights: ArrayLike,
    lock_m: ArrayLike,
    lock_w: ArrayLike,
    settings: Mapping[str, Any],
) -> dict[str, Any]: ...
def kernel_skin_correctives(
    mesh: Part,
    matrices: ArrayLike,
    positions: ArrayLike,
    mask: ArrayLike | None = None,
    base_morphs: Mapping[str, float] | None = None,
) -> NDArray[np.float32]: ...
def kernel_skin_report(mesh: Part, positions: ArrayLike, reference: ArrayLike, faces: ArrayLike) -> dict[str, Any]: ...
def kernel_bind_chains(
    positions: ArrayLike,
    corner_points: ArrayLike,
    face_sizes: ArrayLike,
    skeleton: Skeleton,
    chains: Sequence[Sequence[str]],
    root_joint: str,
    *,
    falloff_m: float = 0.04,
    root_blend_m: float = 0.03,
    smooth_iters: int = 2,
    max_influences: int = 4,
    mask_weights: ArrayLike | None = None,
    existing_joints: ArrayLike | None = None,
    existing_weights: ArrayLike | None = None,
    point_groups: ArrayLike | None = None,
    chain_groups: Sequence[Sequence[int]] | None = None,
    metric: str = "euclidean",
    cut: Sequence[bool] | None = None,
    rings: ArrayLike | None = None,
) -> tuple[NDArray[np.uint16], NDArray[np.float32], dict[str, Any]]: ...
def kernel_flip_caps(
    positions: ArrayLike,
    faces: ArrayLike,
    *,
    point_ids: ArrayLike | None = None,
    face_ids: ArrayLike | None = None,
) -> tuple[NDArray[np.uint32], dict[str, Any]]: ...
def kernel_boundary_loops(positions: ArrayLike, faces: ArrayLike) -> list[NDArray[np.uint32]]: ...
def kernel_intersecting_faces(
    a_positions: ArrayLike,
    a_faces: ArrayLike,
    b_positions: ArrayLike | None = None,
    b_faces: ArrayLike | None = None,
    *,
    touch: float | None = None,
) -> dict[str, NDArray[np.uint32]]: ...
def kernel_intersecting_pairs(
    meshes: Sequence[tuple[ArrayLike, ArrayLike]],
    pairs: Sequence[tuple[int, int]],
    *,
    touch: float | None = None,
) -> list[tuple[int, int, dict[str, NDArray[np.uint32]]]]: ...
def kernel_intersecting_pairs_detailed(
    meshes: Sequence[tuple[ArrayLike, ArrayLike]],
    pairs: Sequence[tuple[int, int]],
    *,
    touch: float | None = None,
) -> tuple[list[tuple[int, int, dict[str, Any]]], float]: ...
def kernel_intersection_segments(
    meshes: Sequence[tuple[ArrayLike, ArrayLike]],
    parents: Sequence[ArrayLike],
    pairs: Sequence[tuple[int, int]],
) -> list[tuple[int, int, dict[str, Any]]]: ...
def kernel_ray_hits(
    positions: ArrayLike,
    triangles: ArrayLike,
    origins: ArrayLike,
    directions: ArrayLike,
    *,
    subset: ArrayLike | None = None,
    all_hits: bool = False,
) -> dict[str, NDArray[Any]]: ...
def kernel_sheets(grids: Mapping[str, Any]) -> dict[str, Any]: ...
def kernel_soft_select(mesh: Part, selection: Mapping[str, Any]) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
def kernel_proximity_weights(
    mesh: Part,
    near_m: float,
    far_m: float,
    *,
    targets: Sequence[Part] | None,
    exclude_hops: int,
    facing: str,
    falloff: str,
    invert: bool,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...
def kernel_sculpt_brush(
    mesh: Part,
    weights: ArrayLike,
    mirror_share: ArrayLike,
    brush: Mapping[str, Any],
    scale: float = 1.0,
) -> NDArray[np.float32]: ...
def kernel_sculpt_stroke(
    mesh: Part,
    spec: Mapping[str, Any],
    pin_free: ArrayLike,
    *,
    region_faces: ArrayLike | None = None,
) -> tuple[NDArray[np.float32], dict[str, Any]]: ...
def kernel_displace_mesh(
    mesh: Part, deltas: ArrayLike, *, transport: str = "surface"
) -> tuple[Part, dict[str, Any]]: ...
def kernel_folds(
    before: Part,
    after: Part,
    *,
    min_area_ratio: float | None = None,
    squashed: float | None = None,
) -> dict[str, Any]: ...
def kernel_geodesic_weights(
    mesh: Part, seeds: Sequence[tuple[str, list[int]]], *, weld: bool, geodesic_band_m: float | None = None
) -> tuple[_Floats, list[str]]: ...
def kernel_ring_rotations(before: ArrayLike, after: ArrayLike, triangles: ArrayLike) -> NDArray[np.float64]: ...
def kernel_dqs_deform(
    positions: ArrayLike, transforms: Sequence[Mapping[str, Any]], weights: ArrayLike, *, update_normals: bool
) -> tuple[_Floats, _Floats, float]: ...
def kernel_deform_apply(
    mesh: Part,
    terms: Sequence[Mapping[str, Any]],
    *,
    rigid_faces: ArrayLike | None = None,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_deform_residual(
    current: Part,
    before: Part,
    now: Part,
    terms: Sequence[Mapping[str, Any]],
    *,
    rigid_faces: ArrayLike | None = None,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_deform_displace(
    mesh: Part,
    displacements: ArrayLike,
    *,
    transport: str = "surface",
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
    rotations: ArrayLike | None = None,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_patch_sculpt(
    positions: ArrayLike, cols: int, external: ArrayLike, forward: bool, options: Mapping[str, Any]
) -> tuple[NDArray[np.float32], list[list[float]]]: ...
def kernel_deform_points(
    points: ArrayLike,
    terms: Sequence[Mapping[str, Any]],
    *,
    mesh: Part | None = None,
    rigid_faces: ArrayLike | None = None,
) -> NDArray[np.float32]: ...
def kernel_deform_skeleton(
    skeleton: Skeleton,
    pairs: Sequence[tuple[Part, Part]],
    *,
    joints: Sequence[str] | None = None,
    tolerance: float = 1e-5,
) -> tuple[Skeleton, dict[str, Any]]: ...
def kernel_cage_bind(
    targets: ArrayLike,
    cage_rest: ArrayLike,
    *,
    method: str,
    cage_tris: ArrayLike | None = None,
    cells: ArrayLike | None = None,
    exterior: str = "rigid",
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]: ...
def kernel_cage_deform(
    mesh: Part,
    method: str,
    binding_arrays: dict[str, Any],
    cage_curr: ArrayLike,
    *,
    exterior: str = "rigid",
    carry: bool = True,
    update_rest: bool = False,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
    weights: ArrayLike | None = None,
    allow_unbound: bool = False,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_envelope_relief(
    mesh: Part,
    groups: Sequence[tuple[Sequence[Part], Mapping[str, Any]]],
    *,
    max_outward_m: float | None = None,
    max_inward_m: float | None = None,
    min_clearance_m: float | None = None,
    weights: ArrayLike | None = None,
    update_rest: bool = True,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_resolve_clearance(
    mesh: Part,
    obstacles: Sequence[Part],
    *,
    clearance_m: float = 0.002,
    falloff_m: float = 0.015,
    weights: ArrayLike | None = None,
    smooth_iters: int = 3,
    max_shift_m: float | None = None,
    update_rest: bool = False,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_surface_conform(
    mesh: Part,
    support: Part,
    *,
    contact_ids: ArrayLike | None = None,
    support_region: str | None = None,
    offsets: ArrayLike | None = None,
    falloff: str = "arap",
    falloff_m: float | None = None,
    iterations: int = 8,
    enforce_clearance: bool = True,
    transport: str = "surface",
    update_rest: bool = True,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
    respect_stiffness: bool = True,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_surface_relax(
    mesh: Part,
    target: Part,
    *,
    target_region: str | None = None,
    iterations: int = 10,
    step: float = 0.4,
    mode: str = "laplacian",
    mirror: bool = False,
    max_aspect: float = 3.5,
    fixed: ArrayLike | None = None,
    slides: Sequence[Mapping[str, Any]] | None = None,
    feature_edges: ArrayLike | None = None,
    corner_angle_deg: float = 45.0,
    boundary: str = "fix",
    max_slide_m: float | None = None,
    min_normal_dot: float = 0.2,
    weights: ArrayLike | None = None,
    transport: str = "surface",
    update_rest: bool = True,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
    respect_stiffness: bool = True,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_transfer_morphs(
    source_positions: ArrayLike,
    target_positions: ArrayLike,
    triangles: ArrayLike,
    source_morphs: list[ArrayLike],
    *,
    anchor_rows: ArrayLike | None = None,
    contact_pairs: ArrayLike | None = None,
    regularization: float = 1e-6,
    zero_threshold: float = 1e-7,
) -> tuple[list[NDArray[np.float32]], dict[str, Any]]: ...
def kernel_rbf_warp_mesh(
    mesh: Part,
    source_points: ArrayLike,
    target_points: ArrayLike,
    *,
    kernel: str = "thin_plate",
    smoothing: float = 0.0,
    support_radius: float | None = None,
    carry_morphs: bool = True,
    update_rest: bool = True,
    respect_stiffness: bool = True,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_rbf_warp_skeleton(
    skeleton: Skeleton,
    source_points: ArrayLike,
    target_points: ArrayLike,
    *,
    kernel: str = "thin_plate",
    smoothing: float = 0.0,
    support_radius: float | None = None,
) -> tuple[Skeleton, dict[str, Any]]: ...
def kernel_soft_rest_digest(mesh: Part) -> str | None: ...
def kernel_oriented_hinges(
    mesh: Part, bending_nm: float, bending_regions: Mapping[str, float]
) -> list[dict[str, Any]]: ...
def kernel_measure_rest(mesh: Part) -> dict[str, Any]: ...
def kernel_muscle_profile(mesh: Part, profile: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_muscle_shape(mesh: Part, shape: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_structure_align(
    skin: Part, layout: Mapping[str, Any], joints: Mapping[str, Any], meshes: Mapping[str, Part]
) -> tuple[dict[str, Part], dict[str, Any]]: ...
def kernel_body_proportion(
    layout: Mapping[str, Any],
    controls: Mapping[str, Any],
    meshes: Mapping[str, Part],
    skeleton: Skeleton | None,
    *,
    respect_stiffness: bool = True,
    skin: Part | None = None,
    mirror: bool = False,
    pinned_cuffs: Sequence[Mapping[str, Any]] | None = None,
    cuff_mode: str = "rigid",
) -> tuple[dict[str, Part], Skeleton | None, dict[str, Any]]: ...
def kernel_body_cuff_check(
    mesh: Part,
    *,
    cuffs: Mapping[str, Sequence[int]] | None = None,
    reference: Part | None = None,
    reference_cuffs: Mapping[str, Sequence[int]] | None = None,
    joints: Mapping[str, Sequence[float]] | None = None,
    symmetry_axis: int = 0,
) -> dict[str, Any]: ...
def kernel_contact_gap(moving: Part, fixed: Part) -> float: ...
def kernel_soft_material(material: Mapping[str, Any]) -> None: ...
def kernel_expression_bind(
    geometry: Part, iterations: int, controls: Mapping[str, Any]
) -> tuple[dict[str, NDArray[np.float32]], dict[str, float]]: ...
def kernel_reversals(before: Part, after: Part) -> list[tuple[int, float]]: ...
def kernel_quad_patch(sides: Sequence[ArrayLike]) -> tuple[Part, dict[str, Any]]: ...
def kernel_cage_topology(cage: Mapping[str, Any]) -> dict[str, Any]: ...
def kernel_trace_loop(cage: Mapping[str, Any], edge: tuple[int, int], mode: str) -> dict[str, Any]: ...
def kernel_topology_edit(cage: Mapping[str, Any], name: str, params: Mapping[str, Any]) -> list[dict[str, Any]]: ...
def kernel_subdivide_region(
    cage: Mapping[str, Any], spec: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]: ...
def kernel_edge_slide(cage: Mapping[str, Any], spec: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]: ...
def kernel_curve_bind_refine(
    cage: Mapping[str, Any], curve: Mapping[str, Any], spec: Mapping[str, Any]
) -> tuple[dict[str, Any] | None, dict[str, Any]]: ...
def kernel_curve_bind_fit(geometry: Part, spec: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_layer_seat(
    geometry: Part, driver: Part, settings: Mapping[str, Any], region: str | None
) -> tuple[Part, dict[str, Any]]: ...
def kernel_layer_transfer(
    geometry: Part, driver: Part, keep_skin: bool, anchors: Sequence[Mapping[str, Any]] | None, region: str | None
) -> Part: ...
def kernel_curve_fit(
    points: ArrayLike,
    controls: Sequence[str] | str,
    closed: bool,
    tangents: ArrayLike | None,
    tolerance_m: float | None,
) -> dict[str, Any]: ...
def kernel_curve_through(points: Any) -> dict[str, Any]: ...
def kernel_curve_trace(
    mesh: Part, spec: Mapping[str, Any]
) -> tuple[dict[str, Any], NDArray[np.float32], NDArray[np.float32], bool, dict[str, Any]]: ...
def kernel_joined_borders(positions: ArrayLike, faces: ArrayLike) -> NDArray[np.uint32]: ...
def kernel_round_facets(
    positions: ArrayLike, triangles: ArrayLike, normals: ArrayLike
) -> tuple[NDArray[np.float32], NDArray[np.uint32]]: ...
def kernel_curve_sample(
    curve: Mapping[str, Any],
    tolerance_m: float | None,
    count: int | None,
    t: Sequence[float] | None,
    s_m: Sequence[float] | None,
) -> dict[str, Any]: ...
def kernel_surface_basis(grid: Mapping[str, Any], points: ArrayLike) -> list[list[tuple[int, float]]]: ...
def kernel_surface_relief(features: Mapping[str, Any], points: ArrayLike) -> dict[str, list[float]]: ...
def kernel_surface_section(mesh: Part, plane: Mapping[str, Any]) -> dict[str, Any]: ...
def kernel_surface_rings(mesh: Part, along: ArrayLike) -> dict[str, Any]: ...
def kernel_sheet_sections(
    sections: Sequence[Mapping[str, Any]], columns: int, inherited: Sequence[Sequence[float]] | None
) -> list[list[list[float]]]: ...
def kernel_subd_cage(rows: ArrayLike, closed: bool) -> Part: ...
def kernel_surface_loft_grid(patch: Mapping[str, Any]) -> Part: ...
def kernel_surface_patch(patch: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_subd_max_sharpness() -> int: ...
def kernel_subd_evaluate(geometry: Part, level: int, derivatives: bool) -> tuple[Part, dict[str, Any]]: ...
def kernel_subd_fit(
    geometry: Part, target: Part | None, options: Mapping[str, Any] | None
) -> tuple[Part, dict[str, Any]]: ...
def kernel_subd_measure(
    geometry: Part,
    start: Part | None,
    target: Part | None,
    level: int,
    options: Mapping[str, Any] | None,
    at: Mapping[str, Any] | None,
) -> dict[str, Any]: ...
def kernel_subd_curves(
    geometry: Part,
    lines: Mapping[str, Sequence[int]],
    start: Part | None,
    options: Mapping[str, Any] | None,
    tolerance_m: float | Mapping[str, float] | None,
) -> dict[str, Any]: ...
def kernel_subd_shapes(start: Part, geometry: Part, shapes: Any, level: int) -> list[Any]: ...
def kernel_subd_fair(geometry: Part, settings: Mapping[str, Any], level: int) -> tuple[Part, dict[str, Any]]: ...
def kernel_surface_panels(
    spec: Mapping[str, Any], body: Part | None = None, names: Sequence[str] | None = None
) -> tuple[Part, dict[str, Any]]: ...
def kernel_surface_offset(
    geometry: Part, distance_m: float, scale: str | None = None
) -> tuple[Part, dict[str, Any]]: ...
def kernel_surface_shell(
    geometry: Part,
    thickness_m: float,
    scale: str | None = None,
    rim: Sequence[Sequence[int]] | None = None,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_surface_clearance(
    geometry: Part,
    surface: Part,
    wanted: Sequence[float],
    region: str | None = None,
    mask: Sequence[bool] | None = None,
) -> tuple[Part, dict[str, Any]]: ...
def kernel_surface_settle(
    geometry: Part, rest: Part, solve: Mapping[str, Any], colliders: Mapping[str, Part]
) -> tuple[Part, dict[str, Any]]: ...
def kernel_surface_contact_review(
    geometry: Part, rest: Part, contacts: Sequence[Mapping[str, Any]], colliders: Mapping[str, Part]
) -> dict[str, Any]: ...
def kernel_vector_heat_field(
    surface: Part,
    constraints: Sequence[tuple[ArrayLike, ArrayLike]],
    *,
    parting_edges: Sequence[Sequence[int]] | None = None,
    point_regions: Sequence[int] | None = None,
    triangle_regions: Sequence[int] | None = None,
    level: str = "vertex",
) -> NDArray[np.float32]: ...
def kernel_surface_curvature(surface: Part) -> tuple[NDArray[np.float32], NDArray[np.float32], dict[str, Any]]: ...
def kernel_surface_scatter_points(surface: Part, spec: Mapping[str, Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_heat_distance(surface: Part, seeds: ArrayLike) -> NDArray[np.float64]: ...
def kernel_tufted_fiedler(surface: Part) -> NDArray[np.float64]: ...
def kernel_marching_isolines(
    surface: Part, values: Sequence[float], isovalues: Sequence[float]
) -> list[list[list[float]]]: ...
def kernel_stripe_polylines(surface: Part, tangent_field: ArrayLike, frequency: float) -> list[list[list[float]]]: ...
def kernel_surface_trace_guides(
    surface: Part, spec: Mapping[str, Any], obstacles: Sequence[Part] | None = None
) -> tuple[Part, dict[str, Any]]: ...
def kernel_surface_grid_curves(
    surface: Part, spec: Mapping[str, Any], *, body: Part | None = None
) -> tuple[Part, dict[str, Any]]: ...
def kernel_extract_strands(
    mesh: Part, spec: Mapping[str, Any], surface: Part | None = None
) -> tuple[Part, Part, dict[str, Any]]: ...
def kernel_soft_solve(
    settings: Mapping[str, Any], meshes: Mapping[str, Part], volumes: dict[str, Any] | None = None
) -> dict[str, Any]: ...
def kernel_spring_settle(
    skeleton: Skeleton, spring_bones: Mapping[str, Any], spec: Mapping[str, Any]
) -> tuple[Skeleton, dict[str, Any]]: ...
def kernel_spring_swing(
    start: Skeleton, skeleton: Skeleton, spring_bones: Mapping[str, Any], spec: Mapping[str, Any]
) -> tuple[Skeleton, dict[str, Any]]: ...
def kernel_tet_audit(points: ArrayLike, cells: ArrayLike) -> dict[str, Any]: ...
def kernel_tet_boundary(cells: ArrayLike) -> NDArray[np.uint32]: ...
def kernel_tet_diagnostics(rest_points: ArrayLike, live_points: ArrayLike, cells: ArrayLike) -> dict[str, Any]: ...
def kernel_tet_moduli_from_pins(
    points: ArrayLike,
    cells: ArrayLike,
    pins: ArrayLike,
    pin_moduli_pa: Sequence[float],
    core_moduli_pa: Sequence[float],
    transition_m: float,
) -> tuple[NDArray[np.float64], dict[str, Any]]: ...
def kernel_tet_update(
    old_points: ArrayLike,
    cells: ArrayLike,
    n_surface: int,
    new_surface: ArrayLike,
    untangle_iters: int = 32,
) -> tuple[NDArray[np.float64], dict[str, Any]]: ...
def kernel_import(file: str | PathLike[str] | bytes, *, mmd_unit_meters: float | None = None) -> dict[str, Any]: ...
def kernel_decode_image(data: bytes) -> NDArray[np.uint8] | NDArray[np.uint16]: ...
def kernel_encode_image(pixels: ArrayLike, fmt: str) -> bytes: ...
def kernel_record_active() -> bool: ...
def kernel_record_began(op: str, inputs: list[dict[str, Part]], args: dict[str, Any]) -> int | None: ...
def kernel_record_ended(
    handle: int,
    output: dict[str, Part] | None,
    *,
    saved: bool,
    dry: bool,
    changed: list[str],
    warnings: list[str],
    png: bytes | None,
    error: str | None,
) -> None: ...
def kernel_record_note(
    text: str, *, detail: str | None, images: Sequence[str | PathLike[str]], ask: bool, done: bool
) -> None: ...
def kernel_profile_mtoon_ranges(profile: str = "vrm1") -> dict[str, tuple[float | None, float | None]]: ...
def kernel_export_glb(
    parts: Mapping[str, Part],
    materials: Mapping[str, Mapping[str, Any]],
    images: Mapping[str, NDArray[np.uint8]],
    *,
    skeleton: Skeleton | None = None,
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
    spring_bones: Mapping[str, Any] | None = None,
    shading_normals: str = "bake_to_normal",
) -> tuple[bytes, list[dict[str, Any]]]: ...
def kernel_export_vrm(
    parts: Mapping[str, Part],
    materials: Mapping[str, Mapping[str, Any]],
    mtoons: Mapping[str, Mapping[str, Any]],
    images: Mapping[str, NDArray[np.uint8]],
    meta: Mapping[str, Any],
    *,
    skeleton: Skeleton | None = None,
    mapping: Mapping[str, Any] | None = None,
    drivers: Mapping[str, Any] | None = None,
    spring_bones: Mapping[str, Any] | None = None,
    profile: str = "vrm1",
    normals: str = "transform",
    shading_normals: str = "bake_to_normal",
    gaze: Mapping[str, Any] | None = None,
    first_person: Mapping[str, str] | None = None,
    look_at_output_scale: float | None = None,
    preview: bool = False,
) -> tuple[bytes, list[dict[str, Any]]]: ...
def kernel_clipped_points(positions: ArrayLike, elements: NDArray[Any], plane: Sequence[float]) -> _Floats: ...
def kernel_render(
    meshes: Mapping[str, Mapping[str, Any]],
    camera: Sequence[float] | Mapping[str, Any] | None = None,
    *,
    look: Mapping[str, Any] | None = None,
    materials: Mapping[str, Mapping[str, Any]] | None = None,
    images: Mapping[str, Any] | None = None,
    size: Sequence[int] | None = None,
) -> dict[str, Any]: ...
def kernel_garment_prepare(
    pattern: Mapping[str, Any], ids: list[int], triangles: list[list[int]], moduli: Mapping[str, Any]
) -> dict[str, Any]: ...
def kernel_garment_assemble(pattern: Mapping[str, Any], weld_seams: bool) -> tuple[Part, dict[str, Any]]: ...
def kernel_garment_align(mesh: Part, pairs: Sequence[Any]) -> tuple[Part, dict[str, Any]]: ...
def kernel_garment_fold(mesh: Part, folds: Mapping[str, Any], pinned: Sequence[int]) -> Part: ...
def kernel_garment_shell(mesh: Part, thickness_m: float) -> Part: ...
def kernel_garment_measure(
    mesh: Part,
    rest: Part,
    pattern: Mapping[str, Any] | None,
    contacts: Sequence[Mapping[str, Any]],
    colliders: Mapping[str, Part],
) -> dict[str, Any]: ...
def kernel_garment_seam_anchors(
    mesh: Part, pattern: Mapping[str, Any], seam: str, at: Sequence[float]
) -> list[dict[str, Any]]: ...
def kernel_svg_raster(
    svg: str,
    width: int,
    height: int,
    *,
    background: Sequence[int] | None = None,
) -> NDArray[np.uint8]: ...
def kernel_noise_2d(
    width: int,
    height: int,
    *,
    kind: str = "simplex",
    seed: int = 0,
    frequency: float = 4.0,
    octaves: int = 1,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    scale: Sequence[float] | None = None,
    offset: Sequence[float] | None = None,
) -> NDArray[np.float32]: ...
def kernel_uv_mask(uvs: ArrayLike, triangles: ArrayLike, width: int, height: int) -> NDArray[np.uint8]: ...
def kernel_uv_bleed(pixels: ArrayLike, mask: ArrayLike, *, radius: int = 16) -> NDArray[np.float32]: ...
def kernel_uv_wireframe(
    uvs: ArrayLike,
    edges: ArrayLike,
    width: int,
    height: int,
    *,
    line_color: Sequence[int] | None = None,
    background: Sequence[int] | None = None,
    fill_mask: ArrayLike | None = None,
    fill_color: Sequence[int] | None = None,
) -> NDArray[np.uint8]: ...
def kernel_uv_bake_attribute(
    uvs: ArrayLike,
    values: ArrayLike,
    triangles: ArrayLike,
    width: int,
    height: int,
    *,
    bleed_radius: int = 8,
    background: Sequence[float] | None = None,
) -> NDArray[np.float32]: ...
def kernel_uv_bake_maps(
    positions: ArrayLike,
    corner_points: ArrayLike,
    corner_uvs: ArrayLike,
    corner_triangles: ArrayLike,
    maps: Sequence[str],
    width: int,
    height: int,
    *,
    corner_normals: ArrayLike | None = None,
    corner_tangents: ArrayLike | None = None,
    high_positions: ArrayLike | None = None,
    high_triangles: ArrayLike | None = None,
    high_corner_normals: ArrayLike | None = None,
    occluder_positions: ArrayLike | None = None,
    occluder_triangles: ArrayLike | None = None,
    samples: int = 32,
    max_distance_m: float = 0.25,
    ray_distance_m: float = 0.05,
    cage_distance_m: float | None = None,
    bias_m: float | None = None,
    supersample: int = 1,
    bleed_px: int = 0,
    seed: int = 0,
) -> tuple[dict[str, NDArray[np.float32]], NDArray[np.uint8], dict[str, Any]]: ...
def kernel_bake_shadow_sdf(
    positions: ArrayLike,
    corner_points: ArrayLike,
    corner_uvs: ArrayLike,
    corner_triangles: ArrayLike,
    width: int,
    height: int,
    angles_deg: Sequence[float],
    *,
    corner_normals: ArrayLike | None = None,
    use_geometric_normals: bool = False,
    corner_bias: ArrayLike | None = None,
    occluder_positions: ArrayLike | None = None,
    occluder_triangles: ArrayLike | None = None,
    keyframe_angles: Sequence[float] | None = None,
    keyframe_masks: ArrayLike | None = None,
    keyframe_mode: str = "replace",
    keyframe_blend: float = 1.0,
    elevation_deg: float = 0.0,
    frame_right: Sequence[float] | None = None,
    frame_up: Sequence[float] | None = None,
    frame_forward: Sequence[float] | None = None,
    self_shadow: bool = False,
    shadow_bias_m: float = 1e-3,
    smooth_sigma_px: float = 1.5,
    monotonic: str = "first_shadow",
    mirror_u: bool = True,
    bleed_px: int = 0,
) -> tuple[NDArray[np.float32], NDArray[np.uint8], dict[str, Any]]: ...
def kernel_bake_threshold_map(
    masks: ArrayLike,
    thresholds: Sequence[float],
    *,
    monotonic: str = "first_shadow",
    uv_mask: ArrayLike | None = None,
    bleed_radius: int = 0,
) -> tuple[NDArray[np.float32], dict[str, Any]]: ...
def kernel_bake_ao(
    positions: ArrayLike,
    faces: ArrayLike,
    *,
    occluder_positions: ArrayLike | None = None,
    occluder_faces: ArrayLike | None = None,
    rays: int = 32,
    max_distance_m: float = 0.25,
    seed: int = 0,
) -> NDArray[np.float32]: ...
def kernel_coverage_raycast(
    base_positions: ArrayLike,
    base_faces: ArrayLike,
    cover_positions: ArrayLike,
    cover_faces: ArrayLike,
    *,
    sample_vertices: ArrayLike | None = None,
    max_distance_m: float = 0.05,
) -> dict[str, Any]: ...
def kernel_uv_unwrap(
    positions: ArrayLike,
    face_sizes: ArrayLike,
    corners: ArrayLike,
    *,
    seam_edges: ArrayLike | None = None,
    method: str = "slim",
    margin: float = 0.004,
    rotation: str = "cardinal",
    align: str = "min_bbox",
    equalize_scale: bool = True,
    iterations: int = 20,
    grid_size: int = 512,
    pack: bool = True,
) -> tuple[NDArray[np.float32], dict[str, Any]]: ...
def kernel_uv_pack(
    positions: ArrayLike,
    face_sizes: ArrayLike,
    corners: ArrayLike,
    corner_uvs: ArrayLike,
    *,
    regions: Mapping[str, ArrayLike] | None = None,
    region_weights: Mapping[str, float] | None = None,
    margin: float = 0.004,
    rotation: str = "cardinal",
    align: str = "keep",
    target_texel_density: float | None = None,
    grid_size: int = 512,
    udim: bool = False,
    stack_mirrors: bool = False,
    stack_groups: Sequence[Sequence[str]] | None = None,
    stack_offset_u: float = 0.0,
) -> tuple[NDArray[np.float32], dict[str, Any]]: ...
def kernel_uv_pack_boxes(
    uvs: ArrayLike,
    triangles: ArrayLike,
    items: Sequence[Mapping[str, Any]],
    *,
    pins: Sequence[Mapping[str, Any]] | None = None,
    bounds: Sequence[float] = ...,
    margin: float = 0.004,
    rotation: str = "none",
    grid_size: int = 512,
    stack_offset_u: float = 0.0,
) -> NDArray[np.float64]: ...
def kernel_uv_rectify(
    positions: ArrayLike,
    face_sizes: ArrayLike,
    corners: ArrayLike,
    *,
    existing_uvs: ArrayLike | None = None,
    selected_faces: ArrayLike | None = None,
    seam_edges: ArrayLike | None = None,
    axis: str = "longest",
    spacing: str = "arc_length",
    preserve_aspect: bool = True,
    handle_tri_tips: bool = True,
) -> tuple[NDArray[np.float32], dict[str, Any]]: ...
def kernel_uv_inspect(
    positions: ArrayLike,
    face_sizes: ArrayLike,
    corners: ArrayLike,
    corner_uvs: ArrayLike,
    *,
    regions: Mapping[str, ArrayLike] | None = None,
    face_mask: ArrayLike | None = None,
    resolution: int = 2048,
) -> dict[str, Any]: ...
