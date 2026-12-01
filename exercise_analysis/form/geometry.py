"""Projected measurements for motion protocols, in units of image height."""
from math import acos, atan2, degrees, hypot, isfinite

from exercise_analysis.features.joint_angles import AngleFrame, Angles


def projected(pose, aspect, visibility):
    if not isfinite(aspect) or aspect <= 0:
        raise ValueError("Frame aspect ratio must be positive and finite")
    return {name: (p.x * aspect, p.y) for name, p in pose.landmarks.items()
            if p.reliable(visibility) and 0 <= p.x <= 1 and 0 <= p.y <= 1}


def horizontal_torso(points):
    """Projected plank prerequisite shared by recognition and the counter."""
    hip, shoulder = points.get("LEFT_HIP"), points.get("LEFT_SHOULDER")
    if hip is None or shoulder is None or hip == shoulder:
        return None
    return abs(hip[0] - shoulder[0]) >= abs(hip[1] - shoulder[1])


def internal(a, vertex, b):
    if a is None or vertex is None or b is None:
        return None
    u = tuple(x-y for x, y in zip(a, vertex, strict=True))
    v = tuple(x-y for x, y in zip(b, vertex, strict=True))
    if not hypot(*u) or not hypot(*v):
        return None
    if len(u) == 2:
        return degrees(atan2(abs(u[0]*v[1] - u[1]*v[0]), u[0]*v[0] + u[1]*v[1]))
    cosine = sum(x*y for x, y in zip(u, v)) / (hypot(*u)*hypot(*v))
    return degrees(acos(max(-1., min(1., cosine))))


def motion_angles(pose, aspect, visibility, *, side="LEFT"):
    """Counting angles for one anatomical side; smoothed separately for each side."""
    if side not in ("LEFT", "RIGHT"):
        raise ValueError("side must be LEFT or RIGHT")
    get = projected(pose, aspect, visibility).get
    elbow = internal(get(side + "_SHOULDER"), get(side + "_ELBOW"), get(side + "_WRIST"))
    knee = internal(get(side + "_HIP"), get(side + "_KNEE"), get(side + "_ANKLE"))
    return AngleFrame(pose.seconds, Angles(None, elbow, None, knee, None))


def twist_geometry(points, min_torso_scale=0., center_on_shoulders=False):
    """Body-relative horizontal wrist displacement and separation.

    A slanted camera compresses apparent hip width and shifts the pelvis
    behind the hands. Anchoring the hand midpoint at the shoulder midpoint
    and using a minimum torso-based denominator makes the signed excursion
    usable in an oblique seated demo. Strict protocol stays hip-anchored.
    All points are independently observed, never synthesized.
    """
    required = ("LEFT_HIP", "RIGHT_HIP", "LEFT_SHOULDER",
                "RIGHT_SHOULDER", "LEFT_WRIST", "RIGHT_WRIST")
    if any(key not in points for key in required):
        return None
    hip = points["LEFT_HIP"]
    shoulder = points["LEFT_SHOULDER"]
    torso = hypot(hip[0] - shoulder[0], hip[1] - shoulder[1])
    hip_span = abs(hip[0] - points["RIGHT_HIP"][0])
    denominator = max(hip_span, min_torso_scale * torso)
    if not denominator:
        return None
    anchor = ("SHOULDER" if center_on_shoulders else "HIP")
    center = (points["LEFT_" + anchor][0] + points["RIGHT_" + anchor][0]) / 2
    wrist_mid = (points["LEFT_WRIST"][0] + points["RIGHT_WRIST"][0]) / 2
    gap = hypot(points["LEFT_WRIST"][0] - points["RIGHT_WRIST"][0],
                points["LEFT_WRIST"][1] - points["RIGHT_WRIST"][1])
    return ((wrist_mid - center) / denominator,
            gap / denominator, gap / torso if torso else float("inf"))


def thigh_inclination(hip, knee):
    if hip == knee:
        return None
    return degrees(atan2(knee[1]-hip[1], abs(knee[0]-hip[0])))
