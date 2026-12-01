"""Cycle-local proxies from a fixed, level, front camera and monocular world landmarks."""
from math import atan2, degrees, dist, hypot, isfinite, remainder

from exercise_analysis.form.geometry import internal


def headings_from_pose(world, points, min_span):
    """Return shoulder heading and shoulder-minus-pelvis heading in the camera x-z plane."""
    headings = []
    for joint in ("SHOULDER", "HIP"):
        left, right = "LEFT_" + joint, "RIGHT_" + joint
        if any(k not in world or k not in points for k in (left, right)):
            return None
        dx = world[right][0] - world[left][0]
        dz = world[right][2] - world[left][2]
        if not isfinite(dx) or not isfinite(dz) or hypot(dx, dz) < min_span:
            return None
        headings.append(degrees(atan2(dz, dx)))
    return headings[0], remainder(headings[0] - headings[1], 360)


def seated(world, points, feet, torso, cfg):
    """Bent knees, near hip-height knees, feet below knees and stationary in the image."""
    checks = []
    for side in ("LEFT_", "RIGHT_"):
        joints = [side + k for k in ("HIP", "KNEE", "ANKLE", "SHOULDER")]
        if feet is None or any(k not in points or k not in world for k in joints):
            return None
        hip, knee, ankle, shoulder = (world[k] for k in joints)
        length = dist(shoulder, hip)
        if length < cfg["twist_min_world_span_m"] or not all(isfinite(v) for k in joints for v in world[k]):
            return None
        angle = internal(hip, knee, ankle)
        if angle is None:
            return None
        # A controlled V-sit with elevated feet is a legitimate Russian
        # Twist variant. The strict profile still requires ankles below
        # knees; demo mode accepts raised feet but still requires BOTH bent
        # knees, torso-level knees and limited ankle drift.
        ankle_posture = (ankle[1] > knee[1]
                         or bool(cfg.get("twist_allow_raised_feet", 0)))
        checks.extend((angle <= cfg["twist_max_knee_deg"], ankle_posture,
                       abs(knee[1]-hip[1]) <= length * cfg["twist_knee_height_torsos"],
                       dist(points[joints[2]], feet[joints[2]]) <= torso * cfg["twist_foot_drift_torsos"]))
    return float(all(checks))


class TwistEvidence:
    def __init__(self):
        self.neutral = self.feet = self.filtered = None
        self.neutral_2d = None
        self.used_2d = False

    def samples(self, pose, points, cfg, offset, at_start, at_endpoint):
        world = pose.world
        headings = headings_from_pose(world, points, cfg["twist_min_world_span_m"])
        if at_start:
            if headings is not None and abs(headings[1]) <= cfg["twist_neutral_limit_deg"]:
                self.neutral = headings
            keys = ("LEFT_ANKLE", "RIGHT_ANKLE")
            if all(k in points for k in keys):
                self.feet = {k: points[k] for k in keys}
        torso = dist(points["LEFT_SHOULDER"], points["LEFT_HIP"])
        values = {"seated_support": seated(world, points, self.feet, torso, cfg)}
        shoulder_mid = (points["LEFT_SHOULDER"][0] + points["RIGHT_SHOULDER"][0]) / 2
        hip_mid = (points["LEFT_HIP"][0] + points["RIGHT_HIP"][0]) / 2
        shift = (shoulder_mid - hip_mid) / torso if torso else None
        if at_start and shift is not None:
            self.neutral_2d = shift
        if at_start and (self.neutral is not None
                         or cfg.get("twist_allow_2d_rotation_proxy", 0)):
            # True world-frame 3D torso lean is independently measurable
            # even if shoulder/hip transverse headings are degenerate.
            keys = tuple(s + "_" + joint for s in ("LEFT", "RIGHT")
                         for joint in ("SHOULDER", "HIP"))
            if all(key in world for key in keys):
                shoulders = [world[s+"_SHOULDER"] for s in ("LEFT", "RIGHT")]
                hips = [world[s+"_HIP"] for s in ("LEFT", "RIGHT")]
                dy = sum(h[1]-s[1] for h, s in zip(hips, shoulders))
                dz = sum(s[2]-h[2] for h, s in zip(hips, shoulders))
                values["twist_start_lean_deg"] = degrees(atan2(dz, dy)) if dy > 0 else None
            else:
                values["twist_start_lean_deg"] = None
        shoulder_turn = delta = None
        if headings is not None and self.neutral is not None:
            shoulder_turn = remainder(headings[0] - self.neutral[0], 360)
            delta = remainder(headings[1] - self.neutral[1], 360)
        if delta is None or max(abs(shoulder_turn), abs(delta)) > cfg["twist_max_delta_deg"]:
            self.filtered = None
            delta = None
        else:
            alpha = cfg["twist_rotation_alpha"]
            self.filtered = delta if self.filtered is None else alpha*delta + (1-alpha)*self.filtered
        projected_rotation = None
        if (cfg.get("twist_allow_2d_rotation_proxy", 0)
                and self.neutral_2d is not None and shift is not None):
            projected_rotation = degrees(atan2(shift - self.neutral_2d, 1.))
        if at_endpoint:
            values["twist_center_rotation_deg"] = (
                max(abs(delta), abs(shoulder_turn)) if delta is not None
                else abs(projected_rotation) if projected_rotation is not None else None)
            if delta is None and projected_rotation is not None:
                self.used_2d = True
        if abs(offset) + 1e-9 >= cfg["twist_reach_hip_widths"]:
            side, sign = ("right", 1) if offset > 0 else ("left", -1)
            # Keep genuine signed 3D shoulder/pelvis yaw whenever measurable.
            if delta is not None:
                value = min(sign*shoulder_turn, sign*delta, sign*self.filtered)
            elif projected_rotation is not None:
                # Weakly informative classroom proxy, only when real 3D
                # headings are unavailable. It is not a spinal-yaw estimate.
                value = sign * projected_rotation
                self.used_2d = True
            else:
                value = None
            values[f"twist_{side}_rotation_deg"] = value
        return values
