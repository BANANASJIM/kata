"""Declared argument constraints on direct calls, recipe edits and replay."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal, NotRequired, TypedDict

import numpy as np
import pytest

import kata
from kata.algorithms import curve, garment, hair, rig, texture
from kata.core.algorithm import registered
from kata.core.arguments import Length, NonNegativeInt, Positive, Range
from tests.core import toy

if TYPE_CHECKING:
    from pathlib import Path


def test_ranges_in_specs() -> None:
    pack = kata.spec("uv_pack")["parameters"]
    assert pack["margin"] == {"type": "float", "range": "[0, 0.25)", "default": 0.004}
    assert pack["grid_size"]["range"] == "[64, 2048]"
    assert pack["target_texel_density"] == {"type": "float | None", "range": "> 0", "default": None}
    assert kata.spec("image_solid")["parameters"]["colorspace"]["options"] == ["srgb", "linear"]
    assert kata.spec("hair_cards")["parameters"]["release_rings"]["range"] == "[1, 64]"
    assert kata.spec("garment_prepare_soft")["parameters"]["guide_n_m"]["range"] == ">= 0"
    assert kata.spec("curl_noise_3d")["parameters"]["octaves"]["range"] == ">= 1"


@pytest.mark.parametrize(
    ("name", "given", "expected"),
    [
        ("width", True, "an integer >= 1"),
        ("width", np.bool_(0), "an integer >= 1"),
        ("height", 2.0, "an integer >= 1"),
        ("width", np.int32(0), "an integer >= 1"),
        ("colorspace", "xyz", "one of ['srgb', 'linear']"),
        ("colorspace", None, "one of ['srgb', 'linear']"),
    ],
)
def test_direct_apply_and_revise_agree(tmp_path: Path, name: str, given: object, expected: str) -> None:
    char = kata.Character(toy.library(tmp_path))
    params: dict[str, Any] = {"width": np.int64(1), "height": 2, "color": [1.0]}
    valid = char.apply(texture.image_solid, "image", **params)
    image = valid["image"]
    assert isinstance(image, kata.Image)
    np.testing.assert_array_equal(image.pixels, texture.image_solid(**params).pixels)
    bad = {name: given}
    with pytest.raises((TypeError, ValueError)) as direct:
        texture.image_solid(**(params | bad))
    with pytest.raises(kata.Refused) as apply:
        char.apply(texture.image_solid, "image", **(params | bad))
    with pytest.raises(kata.Refused) as revise:
        valid.revise("image_solid", **bad)
    assert str(direct.value).startswith(f"parameter {name!r} of 'image_solid' must be {expected}, got {given!r}")
    assert str(direct.value) == str(apply.value) == str(revise.value)


def _sample(
    weight: Annotated[float, Range(gt=0, le=1)],
    count: Annotated[int | None, Range(ge=2)] = None,
    mode: Literal[1, 2] | None = None,
) -> kata.Data:
    return kata.Data([weight, count, mode])


def test_positional_optional_and_typed_choices() -> None:
    alg = kata.algorithm.Algorithm("sample", 1, _sample, "0" * 64)
    assert alg(np.float32(0.5), None, None).value == (0.5, None, None)
    assert alg(1, np.int64(2), np.int32(1)).value == (1.0, 2, 1)
    with pytest.raises(ValueError, match=r"weight.*\(0, 1\], got 0"):
        alg(0)
    with pytest.raises(ValueError, match=r"count.*>= 2 or None, got 1"):
        alg(1, 1)
    with pytest.raises(ValueError, match=r"mode.*one of \[1, 2, None\], got True"):
        alg(1, mode=True)


@pytest.mark.parametrize("bad", [np.float32(np.nan), float("inf"), -float("inf"), True, "2"])
def test_finite_check_precedes_recipe_storage(tmp_path: Path, bad: object) -> None:
    with pytest.raises((TypeError, ValueError)) as direct:
        curve.curve_knot(radius_m=bad)
    with pytest.raises(kata.Refused) as built:
        kata.Character(toy.library(tmp_path)).apply(curve.curve_knot, "knot", radius_m=bad)
    assert str(direct.value) == str(built.value)
    assert f"finite real number > 0, got {bad!r}" in str(built.value)


def test_query_checks_numbers_and_choices() -> None:
    with pytest.raises(ValueError, match=r"octaves.*integer >= 1, got 0"):
        curve.curl_noise_3d([], octaves=0)
    with pytest.raises(ValueError, match=r"kind.*one of .*got 'unknown'"):
        curve.curl_noise_3d([], kind="unknown")  # type: ignore[arg-type]


def test_replay_checks_resolved_shared_parameters(tmp_path: Path) -> None:
    c = kata.Character(toy.library(tmp_path))
    image = c.apply(texture.image_solid, "image", width=1, height=2, color=[1.0])
    shared = image.share(
        "tile", parameters={"size": {"default": 1, "targets": [["image_solid", "width"]]}}, **toy.ABOUT
    )
    with pytest.raises(kata.Failed, match=r"width.*integer >= 1, got -1"):
        c.use(shared, size=-1)


def test_half_open_range_and_integer_valued_offsets() -> None:
    assert texture.uv_pack.check_argument("margin", 0) == 0.0
    with pytest.raises(ValueError, match=r"margin.*\[0, 0.25\), got 0.25"):
        texture.uv_pack.check_argument("margin", 0.25)
    assert texture.uv_pack.check_argument("stack_offset_u", -1.0) == -1.0
    with pytest.raises(ValueError, match=r"stack_offset_u.*integer-valued.*0.5"):
        texture.uv_pack.check_argument("stack_offset_u", 0.5)


def test_annotated_inputs_and_literal_still_work(tmp_path: Path) -> None:
    def move(
        mesh: Annotated[kata.Geometry, "the mesh"],
        *,
        mode: Annotated[Literal["a", "b"], "how"] = "a",
    ) -> kata.Geometry:
        return mesh.replace(whole={"mode": mode})

    alg = kata.algorithm.Algorithm("move", 1, move, "0" * 64)
    assert alg.spec["inputs"]["mesh"]["type"] == ["Geometry"]
    assert alg.spec["parameters"]["mode"]["options"] == ["a", "b"]
    char = kata.Character(toy.library(tmp_path)).apply(curve.curve_knot, "knot")
    assert char.step(alg, "out", mesh=kata.Live("knot")).live["mesh"] == "knot"
    with pytest.raises(kata.Refused, match=r"mode.*one of.*bad"):
        char.apply(alg, "out", mesh=kata.Live("knot"), mode="bad")


def test_range_checks_the_numeric_branches_of_a_union() -> None:
    def sample(
        radius: Annotated[float, Range(gt=0)] | Sequence[float],
        scale: Annotated[int | float, Range(ge=0)],
        step: Annotated[float, Range(gt=0)] | Literal["auto"] = "auto",
    ) -> kata.Data:
        return kata.Data([radius, scale, step])

    alg = kata.algorithm.Algorithm("sample", 1, sample, "0" * 64)
    params = alg.spec["parameters"]
    assert params["radius"]["range"] == "> 0"
    assert "Sequence[float]" in params["radius"]["type"]
    assert params["step"]["range"] == "> 0"
    assert params["step"]["options"] == ["auto"]
    assert alg([1, np.float32(0.25)], 0).value == ((1, 0.25), 0, "auto")
    with pytest.raises(ValueError, match=r"radius.*> 0.*-1"):
        alg(-1, 0)
    with pytest.raises(ValueError, match=r"radius.*\[1\].*> 0.*-1"):
        alg([1, -1], 0)
    with pytest.raises(ValueError, match=r"scale.*>= 0"):
        alg(1, -1)
    with pytest.raises(ValueError, match=r"step.*> 0.*auto"):
        alg(1, 0, -1)


def test_range_on_sequence_and_optional_items() -> None:
    def sample(radii: Annotated[Sequence[float], Range(gt=0)], counts: list[NonNegativeInt] | None = None) -> kata.Data:
        return kata.Data([radii, counts])

    alg = kata.algorithm.Algorithm("sample", 1, sample, "0" * 64)
    assert alg.spec["parameters"]["radii"]["range"] == "> 0"
    assert alg([1.0], None).value == ((1.0,), None)
    with pytest.raises(ValueError, match=r"radii.*\[0\].*> 0"):
        alg([0])
    with pytest.raises(TypeError, match=r"radii.*sequence"):
        alg(1)
    with pytest.raises(TypeError, match=r"counts.*\[1\].*integer"):
        alg([1], [2, True])


@pytest.mark.parametrize(
    "hint",
    [
        Annotated[Literal[1, 2], Range(ge=0)],
        Annotated[str, Range(gt=0)],
        Annotated[float, Range(gt=0)] | str,
        Annotated[float, Range(ge=1, le=0)],
        Annotated[float, Range(gt=1, le=1)],
        Annotated[float, Range(gt=0, ge=0)],
        Annotated[float, Range(lt=float("nan"))],
        Annotated[int, Range(gt=0, lt=1)],
        Annotated[float, Range(gt=0), Range(lt=1)],
        Annotated[Sequence[float], Range],
    ],
)
def test_unsupported_and_impossible_ranges_fail_at_registration(hint: object) -> None:
    def sample(radius: object) -> kata.Data:
        return kata.Data(radius)

    sample.__annotations__["radius"] = hint
    with pytest.raises((TypeError, ValueError), match=r"radius.*sample.*Range"):
        kata.algorithm.Algorithm("sample", 1, sample, "0" * 64)


def test_variadic_ranges_and_invalid_defaults_fail_at_registration() -> None:
    def keywords(**r: Positive) -> kata.Data:
        return kata.Data(r)

    def positional(*r: Positive) -> kata.Data:
        return kata.Data(r)

    def default(r: Positive = 0) -> kata.Data:
        return kata.Data(r)

    for function in (keywords, positional):
        with pytest.raises(TypeError, match=r"'r'.*Range"):
            kata.algorithm.Algorithm("sample", 1, function, "0" * 64)
    with pytest.raises(ValueError, match=r"r.*sample.*> 0.*0"):
        kata.algorithm.Algorithm("sample", 1, default, "0" * 64)
    with pytest.raises(ValueError, match=r"r.*invalid_query.*> 0"):
        kata.algorithm.query(id="invalid_query")(default)
    assert "invalid_query" not in kata.algorithm.QUERIES


def test_bad_calls_name_the_function_and_all_missing_arguments() -> None:
    with pytest.raises(TypeError, match=r"image_solid.*width.*height.*color"):
        texture.image_solid()
    with pytest.raises(TypeError, match=r"bake_attribute.*attribute.*width.*height"):
        texture.bake_attribute(toy.points(0))
    with pytest.raises(TypeError, match=r"image_solid.*positional"):
        texture.image_solid(1, 2)
    with pytest.raises(TypeError, match=r"curl_noise_3d.*points"):
        curve.curl_noise_3d()  # type: ignore[call-arg]


def test_errors_bound_the_size_of_a_bad_value() -> None:
    with pytest.raises(TypeError, match=r"width.*>= 1.*got") as caught:
        texture.image_solid(width=list(range(50_000)), height=1, color=[1.0])
    assert len(str(caught.value)) < 300


@pytest.mark.parametrize("seed", [2**31, -(2**31) - 1])
def test_noise_seed_limits(seed: int) -> None:
    with pytest.raises(ValueError, match=r"seed.*\[-2147483648, 2147483647\]"):
        texture.image_noise(width=1, height=1, seed=seed)
    with pytest.raises(ValueError, match=r"seed.*\[-2147483648, 2147483647\]"):
        curve.curl_noise_3d([[0, 0, 0]], seed=seed)


@pytest.mark.parametrize(
    ("alg", "name", "limit", "bad"),
    [
        (rig.spring_bones, "stiffness_force", ">= 0", -1),
        (rig.spring_bones, "gravity_power", ">= 0", (0.5, -0.1)),
        (rig.spring_bones, "hit_radius", ">= 0", {"tail": -0.1}),
        (rig.spring_bones, "drag_force", "[0, 1]", {"tail": [0.5, 1.1]}),
        (hair.hair_cards, "grooves", "[0, 4]", 5),
        (garment.garment_shell, "thickness_m", ">= 0", -0.1),
        (curve.curve_helix, "radius_m", ">= 0", [1.0, -1.0]),
        (garment.draft_from_body, "offset_m", "> 0", {"front": 0.0}),
    ],
)
def test_built_in_limits_apply_before_geometry(
    alg: kata.algorithm.Algorithm, name: str, limit: str, bad: object, tmp_path: Path
) -> None:
    assert alg.spec["parameters"][name]["range"] == limit
    params: dict[str, Any] = {name: bad}
    if alg is garment.draft_from_body:
        params["panels"] = [0]
    with pytest.raises(ValueError, match=name) as direct:
        alg(toy.points(0), **params)
    with pytest.raises(kata.Refused, match=name) as edited:
        kata.Character(toy.library(tmp_path)).apply(alg, "out", **params)
    assert str(direct.value) == str(edited.value)


def test_whole_and_endpoints_are_both_reported() -> None:
    def sample(tile: Annotated[float, Range(ge=0, le=4, whole=True)]) -> kata.Data:
        return kata.Data(tile)

    alg = kata.algorithm.Algorithm("sample", 1, sample, "0" * 64)
    assert alg.spec["parameters"]["tile"]["range"] == "integer-valued [0, 4]"
    assert alg(4.0).value == 4.0
    for bad in (0.5, 5):
        with pytest.raises(ValueError, match=r"integer-valued.*\[0, 4\]"):
            alg(bad)


def test_nested_error_names_the_offending_element() -> None:
    def carve(
        depth: Annotated[Sequence[Sequence[float]] | Mapping[str, Sequence[float]], Range(ge=0, le=1)],
    ) -> kata.Data:
        return kata.Data(depth)

    alg = kata.algorithm.Algorithm("carve", 1, carve, "0" * 64)
    with pytest.raises(ValueError, match=r"depth\['default'\]\[1\].*carve.*\[0, 1\], got -0.2"):
        alg({"default": [0.1, -0.2]})
    with pytest.raises(ValueError, match=r"depth\[0\]\[1\].*carve.*\[0, 1\], got 1.1"):
        alg([[0.2, 1.1]])


class _Stop(TypedDict):
    at: Annotated[float, Range(ge=0, le=1)]
    width: NotRequired[Positive]


class _Ramp(TypedDict):
    stops: Sequence[_Stop]


def test_checked_fields_work_in_nested_and_optional_records() -> None:
    def paint(ramp: _Ramp, stop: _Stop | None = None) -> kata.Data:
        return kata.Data([ramp, stop])

    alg = kata.algorithm.Algorithm("paint", 1, paint, "0" * 64)
    stop = alg.spec["schemas"]["_Stop"]
    assert stop["at"] == {"type": "float", "required": True, "range": "[0, 1]"}
    assert stop["width"] == {"type": "float", "required": False, "range": "> 0"}
    assert alg({"stops": [{"at": 1}]}).value[0]["stops"][0]["at"] == 1
    with pytest.raises(ValueError, match=r"ramp.stops\[0\].at.*\[0, 1\].*7"):
        alg({"stops": [{"at": 7}]})
    with pytest.raises(TypeError, match=r"stop.width.*> 0.*True"):
        alg({"stops": []}, {"at": 0.5, "width": True})


class _Point(TypedDict):
    at: Annotated[Sequence[int], Length(2)]


type _Pair[T] = Annotated[Sequence[T], Length(2)]


class _Node(TypedDict):
    child: NotRequired[_Node]
    at: _Pair[float]


def test_length_survives_generic_aliases_and_recursive_records() -> None:
    def sample(pair: Annotated[_Pair[float], "coordinates"], node: _Node) -> kata.Data:
        return kata.Data([pair, node])

    alg = kata.algorithm.Algorithm("sample", 1, sample, "0" * 64)
    assert alg.spec["parameters"]["pair"]["type"] == "tuple[float, float]"
    assert alg.spec["schemas"]["_Node"]["at"]["type"] == "tuple[float, float]"
    leaf = {"at": [1, 2]}
    assert alg([1, 2], leaf | {"child": leaf}).value[1]["child"]["at"] == (1, 2)
    with pytest.raises(ValueError, match=r"pair.*2 components.*got 1"):
        alg([7], leaf)
    with pytest.raises(ValueError, match=r"node.child.child.at.*2 components.*got 1"):
        alg([1, 2], leaf | {"child": leaf | {"child": {"at": [7]}}})


def test_literal_is_still_an_alternative_to_a_record_with_limits() -> None:
    def choose(point: _Point | Literal["auto"] = "auto") -> kata.Data:
        return kata.Data(point)

    alg = kata.algorithm.Algorithm("choose", 1, choose, "0" * 64, origin="library")
    assert alg().value == "auto"
    assert alg.spec["parameters"]["point"]["options"] == ["auto"]
    assert alg({"at": [1, 2]}).value["at"] == (1, 2)
    with pytest.raises(ValueError, match=r"point.at.*2 components"):
        alg({"at": [7]})
    with pytest.raises(ValueError, match=r"point.*auto.*manual"):
        alg("manual")


def test_length_alone_checks_sequences_and_record_fields() -> None:
    def sample(offset: Annotated[Sequence[float], Length(3)], point: _Point) -> kata.Data:
        return kata.Data([*offset, *point["at"]])

    alg = kata.algorithm.Algorithm("sample", 1, sample, "0" * 64)
    assert alg.spec["parameters"]["offset"]["type"] == "tuple[float, float, float]"
    assert alg.spec["schemas"]["_Point"]["at"]["type"] == "tuple[int, int]"
    assert alg((1, 2, 3), {"at": [4, 5]}).value == (1, 2, 3, 4, 5)
    with pytest.raises(ValueError, match=r"offset.*3 components.*got 1"):
        alg([7], {"at": [4, 5]})
    with pytest.raises(ValueError, match=r"point.at.*2 components.*got 1"):
        alg([1, 2, 3], {"at": [4]})


def test_unchecked_branches_of_a_record_union_pass_through() -> None:
    def choose(point: _Point | str | int = "origin") -> kata.Data:
        return kata.Data(point)

    alg = kata.algorithm.Algorithm("choose", 1, choose, "0" * 64)
    assert alg().value == "origin"
    assert alg(3).value == 3
    with pytest.raises(ValueError, match=r"point.at.*2 components"):
        alg({"at": [7]})


@pytest.mark.parametrize(
    "hint",
    [
        Annotated[Sequence[float], Length(0)],
        Annotated[Sequence[float], Length(count=True)],
        Annotated[Sequence[float], Length(2), Length(3)],
        Annotated[Sequence[float], Length],
        Annotated[Sequence[str], Length(2)],
        Annotated[int, Length(2)],
    ],
)
def test_invalid_length_is_refused_at_registration(hint: object) -> None:
    def sample(r: object) -> kata.Data:
        return kata.Data([r])

    sample.__annotations__["r"] = hint
    with pytest.raises(TypeError, match=r"parameter 'r'.*Length"):
        kata.algorithm.Algorithm("sample", 1, sample, "0" * 64)


@pytest.mark.parametrize("bad", [None, 3, np.array(0.5)])
def test_scalar_instead_of_a_vector_says_how_many_components(tmp_path: Path, bad: object) -> None:
    with pytest.raises(TypeError, match=r"wave_axis.*3 components.*got") as direct:
        curve.curve_field_deform(toy.points(0), wave_axis=bad)
    with pytest.raises(kata.Refused) as edited:
        kata.Character(toy.library(tmp_path)).apply(curve.curve_field_deform, "out", wave_axis=bad)
    assert str(edited.value) == str(direct.value)


def test_vector_length_names_the_callers_argument(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"wave_axis.*curve_field_deform.*3 components.*got 2") as direct:
        curve.curve_field_deform(toy.points(0), wave_axis=[1, 2])
    with pytest.raises(kata.Refused) as edited:
        kata.Character(toy.library(tmp_path)).apply(curve.curve_field_deform, "out", wave_axis=[1, 2])
    assert str(edited.value) == str(direct.value)


def test_variadic_records_with_ranges_fail_at_registration() -> None:
    def sample(**stops: _Stop) -> kata.Data:
        return kata.Data(stops)

    with pytest.raises(TypeError, match=r"stops.*Range.*named parameter"):
        kata.algorithm.Algorithm("sample", 1, sample, "0" * 64)


def test_record_checks_preserve_values_reported_by_the_call() -> None:
    def sample(stop: _Stop) -> kata.Data:
        return kata.Data(stop)

    alg = kata.algorithm.Algorithm("sample", 1, sample, "0" * 64)
    assert type(alg({"at": 1}).value["at"]) is int


def test_solver_field_and_vector_limits_precede_the_solve() -> None:
    from kata.algorithms import simulate  # noqa: PLC0415

    assert registered("soft_solve").spec["schemas"]["SoftSolverSpec"]["attempts"]["range"] == "[1, 4294967295]"
    with pytest.raises(ValueError, match=r"solver.attempts.*got 0"):
        simulate.soft_solve(bodies={}, iterations=1, tolerance_n=1e-3, solver={"attempts": 0})
    with pytest.raises(ValueError, match=r"gravity.*3 components.*got 2"):
        simulate.soft_solve(bodies={}, iterations=1, tolerance_n=1e-3, gravity=[1, 2])
