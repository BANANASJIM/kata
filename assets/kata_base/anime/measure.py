import numpy as np

import kata
from kata_base.geometry import F
from kata_base.humanoid import worlds
from kata_base.manifest import Data


def marks(part: kata.Part, prefix: str) -> F:
    names = sorted(name for name in part.landmarks if name.startswith(f"{prefix}."))
    corners = part.positions[part.indices.astype(np.int64)]
    return np.array(
        [np.einsum("i,ij->j", np.asarray(part.landmarks[n][1]), corners[part.landmarks[n][0]]) for n in names]
    )


def width(points: F, y: float, band: float) -> float:
    near = points[np.abs(points[:, 1] - y) < band]
    return float(near[:, 0].max() - near[:, 0].min())


def measure(character: kata.Character, manifest: Data) -> dict[str, float]:
    spec = manifest["measure"]
    skeleton = character.skeleton
    if skeleton is None:
        msg = "measure needs a skeleton"
        raise ValueError(msg)
    joint = dict(zip(skeleton.names, worlds(skeleton)[:, :3, 3], strict=True))
    skin = character.part(manifest["vocabulary"].s("skin"))
    points = skin.positions.astype(np.float64)
    face = points[np.unique(skin.indices[skin.regions["face"]])]
    upper_l, lower_l = marks(skin, "eye.L.upper"), marks(skin, "eye.L.lower")
    inner = np.linalg.norm(marks(skin, "eye.L.upper")[0] - marks(skin, "eye.R.upper")[0])
    front = face[
        (np.abs(face[:, 0]) < spec.f("midline") * (face[:, 1].max() - face[:, 1].min()))
        & (face[:, 2] > np.median(face[:, 2]))
    ]
    chin = float(front[:, 1].min())
    crown = float(points[:, 1].max())
    head = (crown - chin) / (1 - manifest["body"].f("hair_allowance"))
    stature = chin + head
    hip, knee, ankle = (joint[f"left{n}"][1] for n in ("UpperLeg", "LowerLeg", "Foot"))
    arm = [joint[f"left{n}"] for n in ("UpperArm", "LowerArm", "Hand")]
    arm_points = points[np.unique(skin.indices[skin.regions["arm.L"]])]
    tip = float(((arm_points - arm[2]) @ ((arm[2] - arm[1]) / np.linalg.norm(arm[2] - arm[1]))).max())
    trunk = points[np.unique(skin.indices[skin.regions["torso"]])]
    legs = np.concatenate([skin.regions[name] for name in ("torso", "leg.L", "leg.R")])
    lower = points[np.unique(skin.indices[legs])]
    band = spec.f("band") * head

    def level(t: float) -> float:
        return float(hip + t * (joint["neck"][1] - hip))

    return {
        "stature": stature,
        "heads_tall": stature / head,
        "eye_line": (joint["leftEye"][1] - chin) / head,
        "mouth_line": (marks(skin, "mouth.upper")[:, 1].mean() - chin) / head,
        "eye_width": float(np.ptp(np.vstack([upper_l, lower_l])[:, 0])) / head,
        "eye_height": float(upper_l[:, 1].max() - lower_l[:, 1].min()) / head,
        "eye_gap": float(inner) / head,
        "jaw_width": width(face, chin + spec.f("jaw_at") * head, band) / head,
        "shoulder_width": float(np.linalg.norm(joint["leftUpperArm"] - joint["rightUpperArm"])) / head,
        "chest_width": width(trunk, level(spec.f("chest_at")), band) / head,
        "waist_width": min(width(trunk, level(t), band) for t in spec.v("waist_search")) / head,
        "hip_width": width(lower, level(spec.f("hip_at")), band) / head,
        "hip_joint_width": float(np.linalg.norm(joint["leftUpperLeg"] - joint["rightUpperLeg"])) / head,
        "leg_length": hip / stature,
        "leg_over_torso": hip / (joint["neck"][1] - hip),
        "thigh_over_shin": (hip - knee) / (knee - ankle),
        "upper_arm": float(np.linalg.norm(arm[1] - arm[0])) / head,
        "forearm": float(np.linalg.norm(arm[2] - arm[1])) / head,
        "hand": tip / head,
        "arm_angle": float(np.degrees(np.arctan2(arm[0][1] - arm[1][1], abs(arm[1][0] - arm[0][0])))),
    }
