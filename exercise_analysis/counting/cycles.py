"""Per-exercise finite state machines and session-level counting continuity."""

from collections import deque
from dataclasses import dataclass
from math import dist, isfinite
from statistics import median

from exercise_analysis.confidence.recognition import Decision
from exercise_analysis.features.joint_angles import AngleFrame
from exercise_analysis.pose import PoseFrame
from exercise_analysis.form.geometry import horizontal_torso, twist_geometry


# Arithmetic tolerance for inclusive boundaries in degrees or normalized widths.
EPSILON = 1e-9
# Require several consecutive, correctly viewed frames before allowing the
# other elbow to confirm the top of a push-up. This is completion-only: the
# selected elbow must still establish the start, descent and bottom.
PUSHUP_ALTERNATE_FRAMES = 3
PUSHUP_ALTERNATE_SECONDS = .03


FLEXION = {
    "Squat": ("Standing", "Descending", "Attempt depth"),
    "Push-up": ("Extended", "Lowering", "Bent"),
    "Pull-up": ("Hanging", "Pulling", "Upper"),
}


class Movement:
    def __init__(self, exercise, config):
        self.name = exercise
        self.limits = config[exercise]
        self.min_duration = config["min_cycle_seconds"]
        self.reset()

    def reset(self):
        self.phase = "Find start"
        self.direction = 0
        self.progress = 0.0
        self.started = None

    def observe(self, value, now):
        """Return a start timestamp once, on completion of the observed cycle."""
        start = self.started
        if self.name in FLEXION:
            finished = self.flex(value, now)
        elif self.name == "Jumping Jack":
            finished = self.jack(value, now)
        else:
            finished = self.twist(value, now)
        return start if finished and now - start + EPSILON >= self.min_duration else None

    def flex(self, angle, now):
        ready, moving, peak = FLEXION[self.name]
        limits = self.limits
        self.progress = max(0., min(1., (limits["start_deg"] - angle) /
                                    (limits["start_deg"] - limits["peak_deg"])))
        if angle + EPSILON >= limits["start_deg"]:
            finished = self.phase in (peak, "Returning")
            self.phase = ready
            self.started = now
            return finished
        if self.phase == "Find start" and angle + EPSILON >= limits.get("acquire_deg", limits["start_deg"]):
            self.phase, self.started = ready, now
        if self.phase == ready and angle <= limits["depart_deg"] + EPSILON:
            self.phase = moving
        if self.phase == moving and angle <= limits["peak_deg"] + EPSILON:
            self.phase = peak
        elif self.phase == peak and angle + EPSILON >= limits["depart_deg"]:
            self.phase = "Returning"
        return False

    def jack(self, posture, now):
        if posture == "closed":
            finished = self.phase in ("Open", "Closing")
            self.phase, self.progress, self.started = "Closed", 0., now
            return finished
        if self.phase != "Find start" and posture == "open":
            self.phase, self.progress = "Open", 1.
        elif self.phase == "Closed" and posture == "between":
            self.phase, self.progress = "Opening", .5
        elif self.phase == "Open" and posture == "between":
            self.phase, self.progress = "Closing", .5
        return False

    def twist(self, offset, now):
        if abs(offset) <= self.limits["center_span"] + EPSILON:
            if self.phase == "First side":
                return False  # Center is crossed on the way to the opposite side.
            finished = self.phase == "Opposite side"
            self.phase, self.progress, self.started = "Center", 0., now
            return finished
        if abs(offset) + EPSILON >= self.limits["side_span"]:
            sign = 1 if offset > 0 else -1
            if self.phase == "Center":
                self.phase, self.progress, self.direction = "First side", .5, sign
            elif self.phase == "First side" and sign != self.direction:
                self.phase, self.progress = "Opposite side", 1.
        return False


def measurement(exercise, pose, angles, config, visibility, aspect, *, side="LEFT"):
    """Projected counting geometry. Flexion movements use a *single* chosen side."""
    if side not in ("LEFT", "RIGHT"):
        raise ValueError("side must be LEFT or RIGHT")

    def get(name, *, required=True):
        p = pose.landmarks.get(name)
        if p is None or not p.reliable(visibility) or not (0 <= p.x <= 1 and 0 <= p.y <= 1):
            if required:
                part, joint = name.split("_", 1)
                return None, f"{part.title()} {joint.title()} unreliable - adjust camera"
            return None, ""
        return (p.x * aspect, p.y), ""

    if exercise in FLEXION:
        required = [side + "_HIP", side + "_SHOULDER"]
        required += ([side + "_KNEE", side + "_ANKLE"] if exercise == "Squat"
                     else [side + "_ELBOW", side + "_WRIST"])
        points = {}
        for name in required:
            point, warning = get(name)
            if warning:
                return None, warning
            points[name] = point

        hip, shoulder = points[side + "_HIP"], points[side + "_SHOULDER"]
        torso = dist(hip, shoulder)
        if not torso:
            return None, "Torso not measurable"
        other = "LEFT" if side == "RIGHT" else "RIGHT"
        other_hip, _ = get(other + "_HIP", required=False)
        other_shoulder, _ = get(other + "_SHOULDER", required=False)
        if other_hip is not None:
            span = abs(hip[0] - other_hip[0])
        elif other_shoulder is not None:
            span = abs(shoulder[0] - other_shoulder[0])
        else:
            return None, "Need both hips or shoulders to confirm side view"
        width_limit = config["max_side_hip_width_over_torso"]
        if exercise == "Pull-up":
            # Bar exercises can be viewed front-on. Keep a finite body-width
            # sanity check, but do not apply the squat/push-up side-view rule.
            width_limit = config["Pull-up"].get("max_frontal_hip_width_over_torso",
                                                 width_limit)
        if span > width_limit * torso:
            return None, ("Keep full pull-up body and grip in view" if exercise == "Pull-up"
                          else "Use a side view")

        if exercise == "Push-up" and not horizontal_torso(
                {"LEFT_HIP": hip, "LEFT_SHOULDER": shoulder}):
            return None, "Need horizontal torso"
        if exercise == "Pull-up":
            # A frontal or slightly oblique pull-up is valid as long as an
            # actual measured wrist remains near/above shoulder height. Pose
            # trackers often project the wrist a few pixels below the shoulder
            # at the top of a pull-up or occlude one hand behind the bar.
            # Do NOT synthesize an arm: the selected side still needs a
            # complete, reliable shoulder/elbow/wrist angle.
            slack = config["Pull-up"].get("grip_below_shoulder_torsos", 0.) * torso
            grips = [points[side + "_WRIST"][1] <= shoulder[1] + slack]
            other_wrist, _ = get(other + "_WRIST", required=False)
            if other_wrist is not None:
                other_shoulder, _ = get(other + "_SHOULDER", required=False)
                reference = other_shoulder[1] if other_shoulder is not None else shoulder[1]
                grips.append(other_wrist[1] <= reference + slack)
            if not any(grips):
                return None, "Need visible overhead grip"
        angle = angles.Knee_Angle if exercise == "Squat" else angles.Elbow_Angle
        if angle is None or not isfinite(angle):
            angle_name = "Knee" if exercise == "Squat" else "Elbow"
            return None, f"{side.title()} {angle_name} angle unavailable"
        return angle, ""

    # Jumping Jack and Russian Twist require truly bilateral landmarks to
    # measure width and hand position. A single opposite limb is insufficient.
    required = ["LEFT_HIP", "RIGHT_HIP", "LEFT_SHOULDER",
                "RIGHT_SHOULDER"]
    if exercise == "Jumping Jack":
        required += ["LEFT_WRIST", "RIGHT_WRIST", "LEFT_ANKLE", "RIGHT_ANKLE"]
    points = {}
    for key in required:
        p, warning = get(key)
        if warning:
            return None, warning
        points[key] = p

    hip, shoulder = points["LEFT_HIP"], points["LEFT_SHOULDER"]
    torso = dist(hip, shoulder)
    hip_span = abs(hip[0] - points["RIGHT_HIP"][0])
    if not torso:
        return None, "Torso not measurable"
    limits = config[exercise]
    minimum_view_span = (limits.get("min_hip_width_torsos",
                                   config["min_front_hip_width_over_torso"])
                         if exercise == "Russian Twist" else config["min_front_hip_width_over_torso"])
    if hip_span < minimum_view_span * torso:
        return None, "Use a front or oblique view with both hips visible"
    if exercise == "Russian Twist":
        # A medicine ball can hide one wrist for seconds. A single measured
        # wrist is compatible with the seated class, but count requires
        # calibration from valid two-wrist frames (TwistWristTracker).
        available = []
        for hand in ("LEFT_WRIST", "RIGHT_WRIST"):
            value, _ = get(hand, required=False)
            if value is not None:
                points[hand] = value
                available.append(hand)
        if not available:
            return None, "Show at least one visible wrist for Russian Twist"
        geometry = twist_geometry(
            points, limits.get("scale_torsos", 0.),
            bool(limits.get("center_on_shoulders", 0)))
        if geometry is not None:
            offset, hand_gap, hand_gap_torso = geometry
            if (hand_gap > limits["max_hand_span"]
                    or hand_gap_torso > limits.get("max_hand_gap_torsos", float("inf"))):
                return None, "Keep hands together"
            return offset, ""
        scale = max(hip_span, limits.get("scale_torsos", 0.) * torso)
        if scale <= 0:
            return None, "Twist hand and torso geometry unavailable"
        center_joint = "SHOULDER" if limits.get("center_on_shoulders") else "HIP"
        mid = (points["LEFT_" + center_joint][0] +
               points["RIGHT_" + center_joint][0]) / 2
        wrist_x = points[available[0]][0]
        return (wrist_x - mid) / scale, ""
    left, right = points["LEFT_WRIST"], points["RIGHT_WRIST"]
    span = abs(points["LEFT_ANKLE"][0] - points["RIGHT_ANKLE"][0]) / hip_span
    arm_gate = (min(shoulder[1], points["RIGHT_SHOULDER"][1]) + min(hip[1], points["RIGHT_HIP"][1])) / 2
    if span + EPSILON >= limits["open_span"] and max(left[1], right[1]) <= arm_gate + EPSILON:
        return "open", ""
    if span <= limits["closed_span"] + EPSILON and min(left[1], right[1]) + EPSILON >= max(hip[1], points["RIGHT_HIP"][1]):
        return "closed", ""
    return "between", ""

class TwistWristTracker:
    """Track actual one-wrist movement calibrated against previously visible pairs.

    The medicine ball may hide the opposite wrist, but we never invent
    a hidden landmark or silently treat one hand as two. The result carries
    explicit single_left/single_right provenance to form and diagnostics.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.bias = {"LEFT": deque(maxlen=25), "RIGHT": deque(maxlen=25)}
        self.last_pair_time = None

    def observe(self, pose, cfg, visibility, aspect):
        value, warning = measurement("Russian Twist", pose, None, cfg,
                                     visibility, aspect)
        if value is None:
            return None, warning, "unavailable"
        limits = cfg["Russian Twist"]
        points = pose.landmarks
        good = {}
        for side in ("LEFT", "RIGHT"):
            key = side + "_WRIST"
            p = points.get(key)
            if (p is not None and p.reliable(visibility)
                    and 0 <= p.x <= 1 and 0 <= p.y <= 1):
                good[side] = p.x * aspect
        hip = points["LEFT_HIP"]
        shoulder = points["LEFT_SHOULDER"]
        torso = dist((hip.x * aspect, hip.y),
                     (shoulder.x * aspect, shoulder.y))
        span = abs(points["LEFT_HIP"].x - points["RIGHT_HIP"].x) * aspect
        scale = max(span, limits.get("scale_torsos", 0.) * torso)
        if not scale:
            return None, "Twist scale unavailable", "unavailable"
        base = "SHOULDER" if limits.get("center_on_shoulders") else "HIP"
        anchor = (points["LEFT_" + base].x +
                  points["RIGHT_" + base].x) * aspect / 2
        if len(good) == 2:
            for side, wrist in good.items():
                self.bias[side].append(value - (wrist - anchor) / scale)
            self.last_pair_time = pose.seconds
            return value, "", "both"
        side, wrist = next(iter(good.items()))
        if (not self.bias[side] or self.last_pair_time is None
                or pose.seconds - self.last_pair_time >
                limits.get("single_wrist_calibration_seconds", 3.0)):
            return None, "Show both wrists briefly to calibrate Russian Twist", "uncalibrated"
        proxy = (wrist - anchor) / scale + median(self.bias[side])
        return proxy, "", "single_" + side.lower()


@dataclass(frozen=True)
class CompletedCycle:
    exercise: str
    number: int
    started: float
    completed: float


@dataclass(frozen=True)
class CountState:
    exercise: str | None
    phase: str
    progress: float
    total: int
    warning: str
    event: CompletedCycle | None
    cycle_started: float | None = None
    side: str = "LEFT"
    completion_side: str | None = None
    completion_angle: float | None = None
    twist_offset: float | None = None
    twist_source: str = ""


class SessionCounter:
    def __init__(self, config, visibility):
        for name in FLEXION:
            limits = config[name]
            acquire = limits.get("acquire_deg", limits["start_deg"])
            if not 0 <= limits["peak_deg"] < limits["depart_deg"] < acquire <= limits["start_deg"] <= 180:
                raise ValueError(f"Invalid flexion thresholds for {name}")
        jack, twist = config["Jumping Jack"], config["Russian Twist"]
        if not 0 < jack["closed_span"] < jack["open_span"]:
            raise ValueError("Invalid jumping jack span thresholds")
        if not 0 <= twist["center_span"] < twist["side_span"] or twist["max_hand_span"] <= 0:
            raise ValueError("Invalid twist span thresholds")
        for key in ("min_cycle_seconds", "max_gap_seconds", "switch_confirm_seconds", "max_side_hip_width_over_torso",
                    "min_front_hip_width_over_torso"):
            if not isfinite(config[key]) or config[key] <= 0:
                raise ValueError(f"{key} must be finite and positive")
        self.config = config
        self.visibility = visibility
        self.machines = {name: Movement(name, config)
                         for name in (*FLEXION, "Jumping Jack", "Russian Twist")}
        self.totals = dict.fromkeys(self.machines, 0)
        self.active = self.mode = self.candidate = None
        self.last_valid = self.last_time = -float("inf")
        self.candidate_since = 0.
        self.measure_side = None
        self.alternate_started = None
        self.alternate_frames = 0
        self.twist_tracking = TwistWristTracker()

    def reset_alternate(self):
        self.alternate_started = None
        self.alternate_frames = 0

    def update(self, decision: Decision, pose: PoseFrame, smooth: AngleFrame, aspect: float,
               *, side="LEFT", alternate: AngleFrame | None = None) -> CountState:
        now = pose.seconds
        if side not in ("LEFT", "RIGHT"):
            raise ValueError("side must be LEFT or RIGHT")
        if (not isfinite(now) or now <= self.last_time or smooth.seconds != now
                or (alternate is not None and alternate.seconds != now)):
            raise ValueError("Counting needs synchronized, strictly increasing timestamps")
        self.last_time = now
        if self.mode != decision.mode:
            self.active = self.candidate = None
            self.mode = decision.mode
            self.reset_alternate()
        if self.active and now - self.last_valid > self.config["max_gap_seconds"]:
            self.machines[self.active].reset()
            self.active = self.measure_side = None
            self.reset_alternate()
            self.twist_tracking.reset()
        name = decision.active
        warning = ""
        if name == "Unknown":
            self.candidate = None
            warning = "Recognition gap"
        elif name != self.active:
            if name != self.candidate:
                self.candidate, self.candidate_since = name, now
            if self.active and self.mode == "Auto" and now - self.candidate_since < self.config["switch_confirm_seconds"]:
                warning = "Confirming exercise"
            else:
                self.active, self.candidate = name, None
                self.machines[name].reset()
                self.measure_side = None
                self.reset_alternate()
                self.twist_tracking.reset()
        else:
            self.candidate = None

        if not self.active:
            return CountState(None, "Find start", 0., 0, warning, None)
        machine = self.machines[self.active]
        # Never finish a cycle using opposite-side angles from a different
        # measurement viewpoint. Reacquire the start posture after a switch.
        current_side = side if self.active in FLEXION else "LEFT"
        if self.measure_side is not None and current_side != self.measure_side:
            machine.reset()
            self.reset_alternate()
        self.measure_side = current_side
        event = None
        completion_side = completion_angle = None
        twist_offset = None
        twist_source = ""
        if not warning:
            if self.active == "Russian Twist":
                value, warning, twist_source = self.twist_tracking.observe(
                    pose, self.config, self.visibility, aspect)
                twist_offset = value
            else:
                value, warning = measurement(self.active, pose, smooth.angles, self.config,
                                             self.visibility, aspect, side=current_side)
            if value is not None:
                self.last_valid = now
                start = machine.observe(value, now)
                if start is not None:
                    completion_side, completion_angle = current_side, value
                    self.reset_alternate()
                elif (self.active in ("Push-up", "Pull-up")
                      and machine.phase == "Returning" and alternate is not None):
                    # An occluded elbow may appear bent when the participant
                    # actually returns to the top/hang. The real opposite arm
                    # can CORROBORATE the end after a completed descent/peak
                    # and a visible partial recovery of the original arm.
                    # Never start or reach the peak on alternate evidence.
                    other_side = "LEFT" if current_side == "RIGHT" else "RIGHT"
                    opposite, opposite_warning = measurement(
                        self.active, pose, alternate.angles, self.config, self.visibility,
                        aspect, side=other_side)
                    limits = self.config[self.active]
                    recovery = (limits["depart_deg"] if self.active == "Pull-up"
                                else limits["peak_deg"])
                    qualifying = (
                        not opposite_warning and opposite is not None
                        and opposite + EPSILON >= limits["start_deg"]
                        and value + EPSILON >= recovery
                    )
                    if qualifying:
                        if self.alternate_started is None:
                            self.alternate_started = now
                            self.alternate_frames = 0
                        self.alternate_frames += 1
                        if (self.alternate_frames >= PUSHUP_ALTERNATE_FRAMES
                                and now - self.alternate_started + EPSILON >= PUSHUP_ALTERNATE_SECONDS
                                and machine.started is not None
                                and now - machine.started + EPSILON >= machine.min_duration):
                            start = machine.started
                            # Equivalent to the regular flexion endpoint, but
                            # with *independent confirmed* extension evidence.
                            machine.phase, machine.started, machine.progress = FLEXION[self.active][0], now, 0.
                            completion_side, completion_angle = other_side, opposite
                            self.reset_alternate()
                    else:
                        self.reset_alternate()
                else:
                    self.reset_alternate()
                if start is not None:
                    self.totals[self.active] += 1
                    event = CompletedCycle(self.active, self.totals[self.active], start, now)
            else:
                self.reset_alternate()
        else:
            self.reset_alternate()
        return CountState(self.active, machine.phase, machine.progress, self.totals[self.active],
                          warning, event, machine.started, current_side,
                          completion_side, completion_angle, twist_offset, twist_source)
