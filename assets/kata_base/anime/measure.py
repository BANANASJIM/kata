import numpy as np

import kata
from kata_base.geometry import F, heads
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
    names, regions, labels = spec["joints"], spec["regions"], spec["marks"]
    joint = heads(character)
    skin = character.part(manifest["vocabulary"].s("skin"))
    points = skin.positions.astype(np.float64)

    def region(*keys: str) -> F:
        faces = np.concatenate([skin.regions[key] for key in keys])
        return np.asarray(points[np.unique(skin.indices[faces])], dtype=np.float64)

    face = region(regions.s("face"))
    upper, lower = marks(skin, labels.s("upper")), marks(skin, labels.s("lower"))
    inner = np.linalg.norm(upper[0] - marks(skin, labels.s("other"))[0])
    front = face[
        (np.abs(face[:, 0]) < spec.f("midline") * (face[:, 1].max() - face[:, 1].min()))
        & (face[:, 2] > np.median(face[:, 2]))
    ]
    chin = float(front[:, 1].min())
    head = (float(points[:, 1].max()) - chin) / (1 - manifest["body"].f("hair_allowance"))
    stature = chin + head
    hip, knee, ankle = (joint[names.s(key)][1] for key in ("hip", "knee", "ankle"))
    neck = joint[names.s("neck")][1]
    arm = [joint[name] for name in names.names("arm")]
    tip = float(((region(regions.s("arm")) - arm[2]) @ ((arm[2] - arm[1]) / np.linalg.norm(arm[2] - arm[1]))).max())
    trunk, legs = region(regions.s("trunk")), region(*regions.names("lower"))
    foot = region(*regions.names("foot"))
    band = spec.f("band") * head

    def level(t: float) -> float:
        return float(hip + t * (neck - hip))

    def apart(key: str) -> float:
        a, b = (joint[name] for name in names.names(key))
        return float(np.linalg.norm(a - b)) / head

    return {
        "stature": stature,
        "heads_tall": stature / head,
        "eye_line": (joint[names.s("eye")][1] - chin) / head,
        "mouth_line": (marks(skin, labels.s("mouth"))[:, 1].mean() - chin) / head,
        "eye_width": float(np.ptp(np.vstack([upper, lower])[:, 0])) / head,
        "eye_height": float(upper[:, 1].max() - lower[:, 1].min()) / head,
        "eye_gap": float(inner) / head,
        "jaw_width": width(face, chin + spec.f("jaw_at") * head, band) / head,
        "shoulder_width": apart("shoulders"),
        "chest_width": width(trunk, level(spec.f("chest_at")), band) / head,
        "waist_width": min(width(trunk, level(t), band) for t in spec.v("waist_search")) / head,
        "hip_width": width(legs, level(spec.f("hip_at")), band) / head,
        "hip_joint_width": apart("hips"),
        "leg_length": hip / stature,
        "leg_over_torso": hip / (neck - hip),
        "thigh_over_shin": (hip - knee) / (knee - ankle),
        "upper_arm": float(np.linalg.norm(arm[1] - arm[0])) / head,
        "forearm": float(np.linalg.norm(arm[2] - arm[1])) / head,
        "hand": tip / head,
        "foot": float(np.ptp(foot[foot[:, 1] <= ankle, 2])) / head,
        "arm_angle": float(np.degrees(np.arctan2(arm[0][1] - arm[1][1], abs(arm[1][0] - arm[0][0])))),
    }
