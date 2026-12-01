"""Accumulate fixed-protocol evidence over one movement, independently of counting."""
from collections import Counter
from dataclasses import dataclass
from math import atan2, degrees, dist, isfinite

from exercise_analysis.counting.cycles import CompletedCycle, FLEXION
from exercise_analysis.form.twist import TwistEvidence
from exercise_analysis.form.geometry import internal, projected, thigh_inclination, motion_angles, twist_geometry


@dataclass(frozen=True)
class Rule:
    key: str
    reduction: str
    bound: str
    cue: str
    essential: bool = True
    peak_target: bool = False


RULES = {
    "Squat": (
        Rule("squat_thigh_deg", "min_pair", "at_most", "Lower hips to parallel", peak_target=True),
        Rule("squat_standing_deg", "endpoints", "at_least", "Return to upright standing"),
        Rule("squat_upright", "endpoints", "true", "Stand upright at both ends"),
        Rule("squat_heel_travel_torsos", "max_pair", "at_most", "Keep feet planted", False)),
    "Push-up": (
        Rule("push_flex_deg", "min_pair", "at_most", "Lower your chest further", peak_target=True),
        Rule("push_extension_deg", "endpoints", "at_least", "Extend both ends of the movement"),
        Rule("push_alignment_deg", "min_pair", "at_least", "Keep shoulders, hips and ankles aligned"),
        Rule("push_plank_knee_deg", "min_pair", "at_least", "Extend legs in the plank"),
        Rule("push_knee_clearance_torsos", "min_pair", "at_least", "Keep knees clear in a full plank")),
    "Pull-up": (
        Rule("pull_extension_deg", "endpoints", "at_least", "Extend arms in the hang"),
        Rule("chin_over_bar", "max_pair", "true", "Raise chin above the bar", peak_target=True),
        Rule("chin_in_hang", "endpoints", "true", "Check bar calibration and show the hang"),
        Rule("pull_max_swing_torsos", "max_pair", "at_most", "Reduce horizontal swing")),
    "Jumping Jack": (
        Rule("jack_overhead", "max_pair", "true", "Raise both wrists above your head", peak_target=True),
        Rule("jack_open_hip_widths", "max_pair", "at_least", "Open feet wider", peak_target=True),
        Rule("jack_together_at_peak", "max_pair", "true", "Open feet as both arms reach overhead", peak_target=True),
        Rule("jack_closed_hip_widths", "endpoints_max", "at_most", "Close feet with both arms down"),
        Rule("jack_mismatch_fraction", "mean", "at_most", "Move arms and legs together")),
    "Russian Twist": (
        Rule("twist_right_reach", "max", "at_least", "Reach to the right"),
        Rule("twist_left_reach", "max", "at_least", "Reach to the left"),
        Rule("twist_center_hip_widths", "endpoints_max", "at_most", "Return hands to center"),
        Rule("twist_right_rotation_deg", "max_pair", "at_least", "Turn shoulders toward the right", peak_target=True),
        Rule("twist_left_rotation_deg", "max_pair", "at_least", "Turn shoulders toward the left", peak_target=True),
        Rule("twist_center_rotation_deg", "endpoints_max", "at_most", "Return shoulders to center"),
        Rule("seated_support", "min_pair", "true", "Sit with bent knees and stable feet"),
        Rule("twist_start_lean_deg", "max", "lean_range", "Start upright with a slight backward lean"),
        Rule("twist_hand_gap_hip_widths", "max_pair", "at_most", "Move hands together", False)),
}
LIMITATIONS = {
    "Squat": "Level side view; projected thigh depth. Frontal knee alignment unavailable.",
    "Push-up": "Level side view; visible plank and knee clearance approximate support. Load unavailable.",
    "Pull-up": "Projected chin clearance requires a calibrated fixed bar and visible face; out-of-plane swing is unavailable.",
    "Jumping Jack": "Front view; overhead reach uses a conservative eye-to-shoulder head estimate.",
    "Russian Twist": "Monocular shoulder-pelvis yaw and seated posture are proxies; foot contact force is unavailable.",
}


# All measurements are explicitly sided; never manufacture a hidden joint
# by copying the opposite limb. Existing LEFT-based form rules can instead
# consume valid RIGHT points under equivalent names when the view permits.
FORM_SIDE_JOINTS = {
    "Squat": ("SHOULDER", "HIP", "KNEE", "ANKLE"),
    "Push-up": ("SHOULDER", "HIP", "ELBOW", "WRIST", "KNEE", "ANKLE", "FOOT_INDEX"),
    "Pull-up": ("SHOULDER", "HIP", "ELBOW", "WRIST"),
}


def form_side_points(points, side):
    """Use one anatomically consistent side with legacy LEFT form-rule names.

    Swap labels, not x/y coordinates. This works for either camera-facing
    side without reflecting the image, and preserves optional heel/toe data.
    """
    if side == "LEFT":
        return points
    if side != "RIGHT":
        raise ValueError("side must be LEFT or RIGHT")
    swapped = {}
    for key, point in points.items():
        if key.startswith("LEFT_"):
            key = "RIGHT_" + key[5:]
        elif key.startswith("RIGHT_"):
            key = "LEFT_" + key[6:]
        swapped[key] = point
    return swapped


def preferred_form_side(points, exercise, count_side):
    """Prefer the counter's reliable side, or a more complete other side."""
    if exercise not in FORM_SIDE_JOINTS:
        return "LEFT"
    if count_side not in ("LEFT", "RIGHT"):
        raise ValueError("Unknown measurement side")
    required = FORM_SIDE_JOINTS[exercise]
    other = "RIGHT" if count_side == "LEFT" else "LEFT"
    primary = sum(count_side + "_" + joint in points for joint in required)
    alternate = sum(other + "_" + joint in points for joint in required)
    # Only switch for an entirely measurable substitute; a partially visible
    # alternate would lose the counting-side evidence.
    return other if alternate == len(required) and alternate > primary else count_side


def pullup_nose_grip_clearance(points):
    """Image-height difference between a *measured* hand and nose.

    Positive means the visible NOSE is higher than the grip. This is a
    classroom demo proxy, NOT a measured chin and NOT a located bar.
    Never extrapolate missing landmarks or evaluate wrists far below the
    shoulders. When hands disagree wildly, the grip line is uncertain.
    """
    nose = points.get("NOSE")
    shoulders = [points.get(side + "_SHOULDER") for side in ("LEFT", "RIGHT")]
    grips = []
    for side in ("LEFT", "RIGHT"):
        wrist = points.get(side + "_WRIST")
        shoulder = points.get(side + "_SHOULDER")
        hip = points.get(side + "_HIP")
        if wrist is None or shoulder is None or hip is None:
            continue
        torso = dist(shoulder, hip)
        if torso and wrist[1] <= shoulder[1] + .15 * torso:
            grips.append(wrist[1])
    if nose is None or not grips:
        return None
    if len(grips) == 2:
        torso_sizes = [dist(shoulders[i], points.get(("LEFT", "RIGHT")[i] + "_HIP"))
                       for i in range(2)
                       if shoulders[i] is not None
                       and points.get(("LEFT", "RIGHT")[i] + "_HIP") is not None]
        if torso_sizes and abs(grips[0] - grips[1]) > .35 * max(torso_sizes):
            return None
    return min(grips) - nose[1]


def overhead(points, shoulder_y, wrist_y, margin):
    eyes = [points.get(side + "_EYE") for side in ("LEFT", "RIGHT")]
    if None in eyes:
        return None
    eye_y = min(p[1] for p in eyes)
    height = shoulder_y - eye_y
    if height <= 0:
        return None
    if wrist_y >= eye_y:
        return 0.
    if eye_y - wrist_y + 1e-9 >= margin * height:
        return 1.
    return None  # Between the eyes and estimated crown.


def knee_clearance(points, torso, max_tilt):
    wrist, toe, knee, ankle = [points.get("LEFT_" + joint) for joint in ("WRIST", "FOOT_INDEX", "KNEE", "ANKLE")]
    if None in (wrist, toe, knee, ankle):
        return None
    dx, dy = toe[0]-wrist[0], toe[1]-wrist[1]
    if abs(dx) < torso or degrees(atan2(abs(dy), abs(dx))) > max_tilt:
        return None
    fraction = (knee[0]-wrist[0])/dx
    if not 0 < fraction < 1 or ankle[1] > toe[1]:
        return None
    return (wrist[1] + fraction * dy - knee[1])/torso


def samples(state, points, angles, cfg, start_heel, endpoint):
    """None marks eligible but unobservable evidence. Absent keys are out of phase."""
    hip, shoulder = points["LEFT_HIP"], points["LEFT_SHOULDER"]
    torso = dist(hip, shoulder)
    values = {}
    if state.exercise == "Squat":
        values["squat_trunk_deg"] = degrees(atan2(abs(shoulder[0]-hip[0]), hip[1]-shoulder[1]))
        if state.phase == "Attempt depth":
            values["squat_thigh_deg"] = thigh_inclination(hip, points["LEFT_KNEE"])
        if endpoint:
            # Reacquisition can start mid-descent. Only an observed upright start
            # establishes the initial posture. A later depth violation stands on its own.
            knee = angles.Knee_Angle
            acquired = state.event is not None or knee + 1e-9 >= cfg["squat_standing_deg"]
            values["squat_standing_deg"] = knee if acquired else None
            values["squat_upright"] = float(shoulder[1] < hip[1] < points["LEFT_KNEE"][1]
                                             < points["LEFT_ANKLE"][1]) if acquired else None
        heel = points.get("LEFT_HEEL")
        values["squat_heel_travel_torsos"] = dist(start_heel, heel)/torso if start_heel and heel else None
    elif state.exercise == "Push-up":
        if state.phase == "Bent":
            values["push_flex_deg"] = internal(shoulder, points["LEFT_ELBOW"], points["LEFT_WRIST"])
        if endpoint:
            values["push_extension_deg"] = angles.Elbow_Angle
        ankle = points.get("LEFT_ANKLE")
        alignment = internal(shoulder, hip, ankle)
        values["push_alignment_deg"] = alignment
        if alignment is not None:
            # Positive for sag irrespective of which direction the participant faces.
            dx, dy = ankle[0]-shoulder[0], ankle[1]-shoulder[1]
            below = (dx*(hip[1]-shoulder[1]) - dy*(hip[0]-shoulder[0])) * dx > 0
            values["push_sag_deg"] = 180-alignment if below else 0.
            values["push_pike_deg"] = 0. if below else 180-alignment
        values["push_plank_knee_deg"] = internal(hip, points.get("LEFT_KNEE"), ankle)
        values["push_knee_clearance_torsos"] = knee_clearance(points, torso, cfg["push_max_support_tilt_deg"])
    elif state.exercise == "Pull-up":
        values["pull_min_elbow_deg"] = internal(shoulder, points["LEFT_ELBOW"], points["LEFT_WRIST"])
        if endpoint:
            values["pull_extension_deg"] = angles.Elbow_Angle
    else:
        span = abs(hip[0]-points["RIGHT_HIP"][0])
        left, right = points.get("LEFT_WRIST"), points.get("RIGHT_WRIST")
        if state.exercise == "Jumping Jack":
            feet = abs(points["LEFT_ANKLE"][0]-points["RIGHT_ANKLE"][0])/span
            shoulders_y = min(shoulder[1], points["RIGHT_SHOULDER"][1])
            wrists_y = max(left[1], right[1])
            open_feet = feet + 1e-9 >= cfg["jack_open_hip_widths"]
            spread_midpoint = (cfg["jack_closed_hip_widths"] + cfg["jack_open_hip_widths"]) / 2
            values["jack_mismatch_fraction"] = float((wrists_y < shoulders_y) != (feet >= spread_midpoint))
            if state.phase == "Open":
                arms = overhead(points, shoulders_y, wrists_y, cfg["jack_head_margin"])
                values.update(jack_overhead=arms, jack_open_hip_widths=feet,
                              jack_together_at_peak=arms if open_feet else 0.)
            if endpoint:
                values["jack_closed_hip_widths"] = feet
        else:
            geometry = twist_geometry(
                points, cfg.get("twist_geometry_torso_scale", 0.),
                bool(cfg.get("twist_center_on_shoulders", 0)))
            if geometry is None:
                # The DEMO counter may provide a measured, pair-calibrated
                # single-wrist excursion. This is explicitly tagged proxy
                # evidence; do not pretend two wrists were measured or score
                # hand-spacing when a hand is hidden.
                offset = (state.twist_offset if cfg.get("twist_allow_single_wrist", 0)
                          and getattr(state, "twist_source", "").startswith("single_")
                          else None)
                gap = None
            else:
                offset, gap, _ = geometry
            values.update(twist_right_reach=offset,
                          twist_left_reach=-offset if offset is not None else None,
                          twist_hand_gap_hip_widths=gap)
            if endpoint:
                values["twist_center_hip_widths"] = (
                    abs(offset) if offset is not None else None)
    return values


@dataclass
class Metric:
    eligible: int = 0
    observed: int = 0
    previous: float | None = None
    value: float | None = None
    target_seen: bool = False

    def add(self, sample, reduction):
        self.eligible += 1
        previous, self.previous = self.previous, sample
        if sample is None:
            return
        self.observed += 1
        if reduction.endswith("_pair"):
            if previous is None:
                return
            sample = max(previous, sample) if reduction == "min_pair" else min(previous, sample)
        if self.value is None:
            self.value = sample
        elif reduction == "mean":
            self.value += (sample-self.value)/self.observed
        elif reduction in ("min_pair", "endpoints"):
            self.value = min(self.value, sample)
        else:
            self.value = max(self.value, sample)

    def evidence(self):
        return dict(eligible=self.eligible, observed=self.observed, value=self.value)


@dataclass(frozen=True)
class Assessment:
    cycle: CompletedCycle
    status: str
    satisfied: list[str]
    failed: list[str]
    unavailable: list[str]
    feedback: str
    evidence: dict
    limitation: str


class FormAssessor:
    def __init__(self, config, visibility, *, bar_y=None):
        if bar_y is not None and not 0 < bar_y < 1:
            raise ValueError("bar_y must be strictly between zero and one")
        self.bar_y = bar_y
        if not all(isfinite(value) and value >= 0 for value in config.values()):
            raise ValueError("Form settings must be finite and nonnegative")
        if not 0 < config["twist_rotation_alpha"] <= 1:
            raise ValueError("Twist rotation EMA alpha must be in (0, 1]")
        if not 0 < config["min_coverage"] <= 1 or config["min_valid_frames"] < 1:
            raise ValueError("Invalid form observation coverage")
        if config.get("allow_missing_push_knee_clearance", 0) not in (0, 1):
            raise ValueError("Invalid push-up clearance evidence policy")
        self.cfg = config
        self.visibility = visibility
        self.totals = {name: Counter() for name in RULES}
        self.last = {}
        self.reset(None)

    def reset(self, key):
        self.key = key
        self.frames = self.valid = 0
        self.right_fallback_seen = False
        self.form_side = None
        self.pull_proxy_seen = False
        self.twist_hand_proxy_seen = False
        self.metrics = {}
        self.start_heel = self.start_hip_x = None
        self.twist = TwistEvidence()
        self.feedback = "Find start posture"
        self.until = 0.

    def passes(self, rule, value):
        if rule.bound == "true":
            return value == 1
        key = "twist_reach_hip_widths" if rule.key in ("twist_right_reach", "twist_left_reach") else rule.key
        if key in ("twist_left_rotation_deg", "twist_right_rotation_deg"):
            key = "twist_rotation_deg"
        if rule.bound == "lean_range":
            return -self.cfg["twist_forward_tolerance_deg"] <= value <= self.cfg["twist_max_lean_deg"]
        threshold = self.cfg[key]
        return value <= threshold + 1e-9 if rule.bound == "at_most" else value >= threshold - 1e-9

    def observe(self, state, pose, angles, aspect, started, *,
                motion_left=None, motion_right=None):
        self.frames += 1
        if state.warning:
            self.twist.filtered = None
            phases = {"chin_over_bar": "Upper", "squat_thigh_deg": "Attempt depth", "push_flex_deg": "Bent",
                      "jack_overhead": "Open", "jack_open_hip_widths": "Open", "jack_together_at_peak": "Open"}
            for rule in RULES[state.exercise]:
                metric = self.metrics.setdefault(rule.key, Metric())
                if (rule.key != "twist_start_lean_deg" and not rule.reduction.startswith("endpoints")
                        and phases.get(rule.key, state.phase) == state.phase):
                    metric.add(None, rule.reduction)
            for metric in self.metrics.values():
                metric.previous = None
            self.feedback, self.until = state.warning, 0.
            return
        raw_points = projected(pose, aspect, self.visibility)
        side = preferred_form_side(raw_points, state.exercise, getattr(state, "side", "LEFT"))
        points = form_side_points(raw_points, side) if state.exercise in FLEXION else raw_points
        if self.form_side is not None and side != self.form_side:
            # Consecutive-pair evidence cannot be formed from two different
            # limbs. A change of form side cannot silently create a peak.
            for metric in self.metrics.values():
                metric.previous = None
            self.start_heel = self.start_hip_x = None
        self.form_side = side
        self.right_fallback_seen |= side == "RIGHT"
        if state.exercise in FLEXION:
            chosen = (motion_right if side == "RIGHT" else motion_left)
            if chosen is None:
                # Direct FormAssessor callers (unit tests/pose demo) may not
                # provide both independently smoothed streams.
                chosen = motion_angles(pose, aspect, self.visibility, side=side)
                if side == getattr(state, "side", "LEFT"):
                    chosen = None
            if chosen is not None:
                angles = chosen.angles

        mandatory = {
            "Squat": ("LEFT_HIP", "LEFT_SHOULDER", "LEFT_KNEE", "LEFT_ANKLE"),
            "Push-up": ("LEFT_HIP", "LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"),
            "Pull-up": ("LEFT_HIP", "LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"),
            "Jumping Jack": ("LEFT_HIP", "LEFT_SHOULDER", "RIGHT_HIP", "RIGHT_SHOULDER",
                            "LEFT_WRIST", "RIGHT_WRIST", "LEFT_ANKLE", "RIGHT_ANKLE"),
            "Russian Twist": ("LEFT_HIP", "LEFT_SHOULDER", "RIGHT_HIP",
                              "RIGHT_SHOULDER"),
        }[state.exercise]
        if state.exercise == "Russian Twist":
            paired = "LEFT_WRIST" in points and "RIGHT_WRIST" in points
            single = (self.cfg.get("twist_allow_single_wrist", 0)
                      and getattr(state, "twist_source", "").startswith("single_")
                      and getattr(state, "twist_offset", None) is not None
                      and ("LEFT_WRIST" in points or "RIGHT_WRIST" in points))
            if not (paired or single):
                self.feedback = "Form needs visible calibrated wrist geometry"
                for metric in self.metrics.values():
                    metric.previous = None
                return
            self.twist_hand_proxy_seen |= bool(single and not paired)
        if any(name not in points for name in mandatory):
            self.feedback = "Form needs visible joint geometry on either side"
            for metric in self.metrics.values():
                metric.previous = None
            return
        endpoint = state.event is not None or pose.seconds == started
        if pose.seconds == started:
            self.start_heel = points.get("LEFT_HEEL")
        values = samples(state, points, angles, self.cfg, self.start_heel, endpoint)
        if (state.exercise in ("Push-up", "Pull-up") and state.event is not None
                and getattr(state, "completion_side", None) in ("LEFT", "RIGHT")
                and state.completion_side != side
                and state.completion_angle is not None):
            # Counter independently validated a real opposite elbow through
            # multiple near-extended frames. Use that measured endpoint only;
            # keep all other form evidence anatomical and side-consistent.
            key = ("push_extension_deg" if state.exercise == "Push-up"
                   else "pull_extension_deg")
            values[key] = state.completion_angle
        valid_view = True
        if state.exercise in FLEXION:
            shoulder, hip = points["LEFT_SHOULDER"], points["LEFT_HIP"]
            opposite_shoulder = points.get("RIGHT_SHOULDER")
            opposite_hip = points.get("RIGHT_HIP")
            limit = self.cfg["max_side_width_over_torso"] * dist(shoulder, hip)
            if state.exercise == "Pull-up" and self.cfg.get("pull_allow_front_view", 0):
                # Full-face pull-ups have visible grip and upper body but can
                # exceed the squat/push-up SIDE-view shoulder-width cutoff.
                # Mandatory single-side landmarks were verified above.
                valid_view = True
            elif side == "LEFT":
                # Preserve the strict side-view check for squat, push-up and
                # the opt-in strict pull-up protocol.
                valid_view = (opposite_shoulder is not None and opposite_hip is not None
                              and abs(shoulder[0]-opposite_shoulder[0]) <= limit
                              and abs(hip[0]-opposite_hip[0]) <= limit)
            else:
                # Counter already checked the same-side torso and side view.
                # A hidden opposite hip must not block RIGHT form assessment.
                valid_view = True
        if state.exercise == "Pull-up":
            # In the start/return hang the chin must be clearly below the supplied bar.
            chin = pose.chin_y
            calibrated = self.bar_y is not None and chin is not None and 0 <= chin <= 1
            if calibrated:
                clearance = self.bar_y - chin
                margin = self.cfg["pull_bar_margin_image_heights"]
                hang_margin = margin
            elif self.bar_y is None and self.cfg.get("pull_allow_nose_grip_proxy", 0):
                # No bar/face calibration: report a *separate provenance* and
                # infer only an approximate head-above-grip from real POSE
                # landmarks. Never claim this is literal chin-over-bar.
                clearance = pullup_nose_grip_clearance(raw_points)
                margin = self.cfg.get("pull_proxy_top_margin", .015)
                hang_margin = self.cfg.get("pull_proxy_hang_margin", .025)
                if clearance is not None:
                    self.pull_proxy_seen = True
                    self.metrics.setdefault("pull_nose_over_grip", Metric()).add(
                        clearance, "max_pair")
            else:
                clearance = None
                margin = hang_margin = self.cfg["pull_bar_margin_image_heights"]
            if endpoint:
                # A missing or ambiguous hang must NOT become a confident
                # BAD: preserve strict protocol's abstention semantics.
                values["chin_in_hang"] = (1. if clearance is not None
                                          and clearance <= -hang_margin else None)
            if state.phase == "Upper":
                values["chin_over_bar"] = (None if clearance is None or abs(clearance) < margin
                                           else float(clearance >= margin))
            if pose.seconds == started and valid_view:
                self.start_hip_x = hip[0]
            values["pull_max_swing_torsos"] = (None if self.start_hip_x is None else
                                                abs(hip[0]-self.start_hip_x)/dist(shoulder, hip))
        elif state.exercise == "Russian Twist":
            values.update(self.twist.samples(pose, points, self.cfg, values["twist_right_reach"],
                                             pose.seconds == started, endpoint))
        self.valid += int(valid_view)
        rules = RULES[state.exercise]
        cue = None
        for rule in rules:
            metric = self.metrics.setdefault(rule.key, Metric())
            if rule.key not in values:
                metric.previous = None
                continue
            sample = values[rule.key] if valid_view else None
            metric.add(sample, rule.reduction)
            if sample is None:
                continue
            if self.passes(rule, sample):
                metric.target_seen = True
            elif not cue and rule.key not in ("twist_left_reach", "twist_right_reach"):
                cue = rule.cue
        for key, reduction in (("squat_trunk_deg", "max_pair"), ("pull_min_elbow_deg", "min_pair"), ("push_sag_deg", "max_pair"),
                               ("push_pike_deg", "max_pair")):
            if key in values:
                self.metrics.setdefault(key, Metric()).add(values[key] if valid_view else None, reduction)
            elif key in self.metrics:
                self.metrics[key].previous = None
        if not valid_view:
            self.feedback = "Show both shoulders and hips from the side"
        elif pose.seconds >= self.until:
            self.feedback = cue or "Follow the movement"
            self.until = pose.seconds + self.cfg["feedback_hold_seconds"]

    def verdict(self, event):
        name = event.exercise
        # Right-side measurements now use the same exercise rules. A RIGHT
        # fallback is recorded as provenance, not automatically disqualified.
        satisfied, failed, unavailable = [], [], []
        essential_failed, essential_missing = [], []
        rules = RULES[name]
        # On a side webcam, knee-to-floor-line clearance often cannot be
        # inferred because the toe and wrist projection are ambiguous. In
        # demo mode, absence of JUST this one metric may be tolerated *only*
        # if the independently measured straight knee and body alignment
        # satisfy their thresholds. A measured knee-clearance violation is
        # still an essential BAD; insufficient main evidence still abstains.
        allow_missing_clearance = False
        if name == "Push-up" and self.cfg.get("allow_missing_push_knee_clearance", 0):
            alignment = self.metrics.get("push_alignment_deg", Metric())
            knee = self.metrics.get("push_plank_knee_deg", Metric())
            allow_missing_clearance = (
                alignment.value is not None and knee.value is not None
                and alignment.observed >= 2 and knee.observed >= 2
                and alignment.value + 1e-9 >= self.cfg["push_alignment_deg"]
                and knee.value + 1e-9 >= self.cfg["push_plank_knee_deg"]
            )
        for rule in rules:
            metric = self.metrics.get(rule.key, Metric())
            # A peak is existential. A consecutive reliable pair proves attainment
            # even if another part of the phase is hidden. A hidden peak cannot
            # prove failure. Whole-cycle, endpoint and continuous rules stay separate.
            paired_peak = rule.peak_target and metric.value is not None and self.passes(rule, metric.value)
            uncertain_peak = rule.peak_target and not paired_peak and (
                metric.target_seen or metric.observed < metric.eligible)
            if (metric.value is None or uncertain_peak
                    or (not paired_peak and metric.observed < self.cfg["min_coverage"] * metric.eligible)
                    or (rule.reduction.startswith("endpoints") and metric.observed != 2)):
                unavailable.append(rule.key)
                if rule.essential and not (
                    rule.key == "push_knee_clearance_torsos" and allow_missing_clearance
                ):
                    essential_missing.append(rule)
            elif self.passes(rule, metric.value):
                satisfied.append(rule.key)
            else:
                failed.append(rule.key)
                if rule.essential:
                    essential_failed.append(rule)
        evidence = {key: metric.evidence() for key, metric in self.metrics.items()}
        evidence.update(frames=self.frames, valid_frames=self.valid,
                        right_side_fallback=self.right_fallback_seen,
                        measurement_side=self.form_side,
                        missing_knee_clearance_tolerated=(
                            allow_missing_clearance and "push_knee_clearance_torsos" in unavailable
                        ),
                        pull_height_source=("nose_vs_wrist_proxy" if name == "Pull-up"
                                            and self.pull_proxy_seen else
                                            "calibrated_chin" if name == "Pull-up"
                                            and self.bar_y is not None else
                                            "unavailable" if name == "Pull-up" else None),
                        twist_rotation_source=(
                            "projected_shoulder_shift_proxy" if self.twist.used_2d
                            else "world_shoulder_vs_pelvis"
                            if self.twist.neutral is not None else "unavailable"
                        ) if name == "Russian Twist" else None,
                        twist_hand_source=(
                            "calibrated_single_wrist_proxy" if self.twist_hand_proxy_seen
                            else "measured_both_wrists") if name == "Russian Twist" else None)
        if self.valid < self.cfg["min_valid_frames"] or self.valid < self.cfg["min_coverage"] * self.frames:
            unavailable.append("cycle_coverage")
            status, feedback = "UNASSESSABLE", "Insufficient reliable cycle coverage"
        elif name in ("Pull-up", "Russian Twist") and essential_missing:
            status = "UNASSESSABLE"
            feedback = "Show the face, calibrated bar and full hang" if name == "Pull-up" else "Show trunk, hips and seated legs"
            if name == "Pull-up" and self.metrics.get("pull_min_elbow_deg", Metric()).value is not None:
                feedback += f" (elbow {self.metrics['pull_min_elbow_deg'].value:.0f} deg)"
        elif essential_failed:
            status, feedback = "BAD", essential_failed[0].cue
            if essential_failed[0].key == "push_alignment_deg":
                sag = self.metrics["push_sag_deg"].value
                pike = self.metrics["push_pike_deg"].value
                feedback = "Lift hips toward body line" if sag > pike else "Lower hips toward body line"
        elif essential_missing:
            status, feedback = "UNASSESSABLE", "Show required joints and the prescribed view"
        else:
            status, feedback = "GOOD", "Protocol targets met"
        if name == "Pull-up" and self.pull_proxy_seen:
            if status == "GOOD":
                feedback = "Demo proxy passed (face above grip; bar not calibrated)"
            limitation = (LIMITATIONS[name] +
                          " DEMO ONLY: used measured nose vs wrist height; "
                          "this does not verify chin crossing the physical bar.")
        else:
            limitation = LIMITATIONS[name]
        if name == "Russian Twist" and self.twist.used_2d:
            limitation += (" DEMO ONLY: lateral shoulder displacement was used as a "
                           "2D proxy where 3D rotation was unavailable; not spinal yaw.")
            if status == "GOOD":
                feedback = "Demo shoulder-shift proxy passed"
        if name == "Russian Twist" and self.twist_hand_proxy_seen:
            limitation += (" DEMO ONLY: calibrated single-wrist travel was used "
                           "during opposite-hand occlusion; hidden wrist was not observed.")
            if status == "GOOD":
                feedback = "Demo single-wrist motion proxy passed"
        return Assessment(event, status, satisfied, failed, unavailable, feedback, evidence, limitation)

    def update(self, state, pose, smooth, aspect, *,
               motion_left=None, motion_right=None):
        event = state.event
        name = state.exercise
        if event and event.number <= sum(self.totals[name].values()):
            return None
        started = event.started if event else state.cycle_started
        key = (name, started) if name and started is not None else None
        if key != self.key:
            self.reset(key)
        if key is None:
            self.feedback = state.warning or "Find start posture"
            return None
        self.observe(state, pose, smooth.angles, aspect, started,
                     motion_left=motion_left, motion_right=motion_right)
        if not event:
            return None
        result = self.verdict(event)
        self.totals[name][result.status] += 1
        self.last[name] = result
        # The return posture can seed the next repetition.
        self.reset((name, pose.seconds))
        self.observe(state, pose, smooth.angles, aspect, pose.seconds,
                     motion_left=motion_left, motion_right=motion_right)
        self.feedback = result.feedback
        self.until = pose.seconds + self.cfg["feedback_hold_seconds"]
        return result
