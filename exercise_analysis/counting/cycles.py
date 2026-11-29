"""Per-exercise finite state machines and session-level counting continuity."""

from dataclasses import dataclass
from math import dist, isfinite

from exercise_analysis.confidence.recognition import Decision
from exercise_analysis.features.joint_angles import AngleFrame
from exercise_analysis.pose import PoseFrame
from exercise_analysis.form.geometry import horizontal_torso


# Arithmetic tolerance for inclusive boundaries in degrees or normalized widths.
EPSILON = 1e-9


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


class SquatMovement(Movement):
    """Allow a corroborated return to the observed standing leg height."""

    def reset(self):
        super().reset()
        self.standing_height = self.bottom_height = None
        self.recovered_start = False
        self.interrupt_samples()

    def interrupt_samples(self):
        self.previous_low = None
        self.return_angle = None
        self.return_confirmed = False

    def flex(self, value, now):
        angle, height = value
        finished = super().flex(angle, now)
        if self.phase == "Standing":
            # A knee dip alone after a soft endpoint could be jitter around the
            # same standing posture. Require a fresh hip descent in that case.
            if finished and self.recovered_start:
                finished = self.has_excursion()
            if self.started == now:
                self.standing_height = height if angle + EPSILON >= self.limits["start_deg"] else None
                self.recovered_start = False
            self.bottom_height = None
            self.interrupt_samples()
        elif self.phase == "Attempt depth":
            if self.previous_low is not None:
                low_pair = max(self.previous_low, height)
                self.bottom_height = low_pair if self.bottom_height is None else min(self.bottom_height, low_pair)
            self.previous_low = height
        elif self.phase == "Returning" and self.has_excursion():
            excursion = self.standing_height - self.bottom_height
            in_return_band = angle >= self.limits["depart_deg"]
            restored = in_return_band and height >= self.bottom_height + self.limits["height_recovery_share"] * excursion
            # Two observations establish height recovery. A plateau or first
            # falling knee angle confirms the top while still in the return band.
            if in_return_band and self.return_angle is not None and angle <= self.return_angle and (
                    self.return_confirmed or restored):
                self.phase, self.started, self.progress = "Standing", now, 0.
                self.recovered_start = True
                self.bottom_height = None
                self.interrupt_samples()
                return True
            self.return_confirmed = restored and self.return_angle is not None
            self.return_angle = angle if restored else None
        return finished

    def has_excursion(self):
        return (self.standing_height is not None and self.bottom_height is not None and
                self.standing_height - self.bottom_height >= self.limits.get("min_height_excursion", float("inf")))


def measurement(exercise, pose, angles, config, visibility, aspect):
    """Project normalized landmarks into image-height units for counting geometry."""
    required = ["LEFT_HIP", "RIGHT_HIP", "LEFT_SHOULDER"]
    if exercise == "Squat":
        required += ["LEFT_KNEE", "LEFT_ANKLE"]
    elif exercise in ("Push-up", "Pull-up"):
        required += ["LEFT_ELBOW", "LEFT_WRIST"]
    else:
        required += ["RIGHT_SHOULDER", "LEFT_WRIST", "RIGHT_WRIST"]
        if exercise == "Jumping Jack":
            required += ["LEFT_ANKLE", "RIGHT_ANKLE"]
    points = {}
    for key in required:
        p = pose.landmarks.get(key)
        if p is None or not p.reliable(visibility) or not (0 <= p.x <= 1 and 0 <= p.y <= 1):
            return None, "Required joints unreliable"
        points[key] = (p.x * aspect, p.y)
    hip, shoulder = points["LEFT_HIP"], points["LEFT_SHOULDER"]
    torso = dist(hip, shoulder)
    hip_span = abs(hip[0] - points["RIGHT_HIP"][0])
    if torso == 0:
        return None, "Torso not measurable"
    if exercise in FLEXION:
        if hip_span > config["max_side_hip_width_over_torso"] * torso:
            return None, "Use a side view"
        if exercise == "Push-up" and not horizontal_torso(points):
            return None, "Need horizontal torso"
        if exercise == "Pull-up" and points["LEFT_WRIST"][1] >= shoulder[1]:
            return None, "Need visible overhead grip"
        angle = angles.Knee_Angle if exercise == "Squat" else angles.Elbow_Angle
        if angle is None or not isfinite(angle):
            return None, "Angle unavailable"
        if exercise == "Squat":
            knee, ankle = points["LEFT_KNEE"], points["LEFT_ANKLE"]
            length = dist(hip, knee) + dist(knee, ankle)
            if length == 0:
                return None, "Leg not measurable"
            return (angle, (ankle[1] - hip[1]) / length), ""
        return angle, ""
    if hip_span < config["min_front_hip_width_over_torso"] * torso:
        return None, "Use a front view"
    limits = config[exercise]
    left, right = points["LEFT_WRIST"], points["RIGHT_WRIST"]
    if exercise == "Russian Twist":
        if dist(left, right) > limits["max_hand_span"] * hip_span:
            return None, "Keep hands together"
        offset = (left[0] + right[0] - hip[0] - points["RIGHT_HIP"][0]) / (2 * hip_span)
        return offset, ""
    span = abs(points["LEFT_ANKLE"][0] - points["RIGHT_ANKLE"][0]) / hip_span
    arm_gate = (min(shoulder[1], points["RIGHT_SHOULDER"][1]) + min(hip[1], points["RIGHT_HIP"][1])) / 2
    if span + EPSILON >= limits["open_span"] and max(left[1], right[1]) <= arm_gate + EPSILON:
        return "open", ""
    if span <= limits["closed_span"] + EPSILON and min(left[1], right[1]) + EPSILON >= max(hip[1], points["RIGHT_HIP"][1]):
        return "closed", ""
    return "between", ""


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
    reset_reason: str = ""


class SessionCounter:
    def __init__(self, config, visibility):
        for name in FLEXION:
            limits = config[name]
            acquire = limits.get("acquire_deg", limits["start_deg"])
            if not 0 <= limits["peak_deg"] < limits["depart_deg"] < acquire <= limits["start_deg"] <= 180:
                raise ValueError(f"Invalid flexion thresholds for {name}")
        height_keys = {"min_height_excursion", "height_recovery_share"}
        configured = height_keys.intersection(config["Squat"])
        if configured and configured != height_keys:
            raise ValueError("Squat height recovery needs both excursion and recovery settings")
        for key in configured:
            if not 0 < config["Squat"][key] <= 1:
                raise ValueError(f"Invalid squat {key}")
        self.squat_pause = config["Squat"].get("max_recognition_pause_seconds", config["max_gap_seconds"])
        if not isfinite(self.squat_pause) or self.squat_pause <= 0:
            raise ValueError("Invalid squat recognition pause")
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
        self.machines = {"Squat": SquatMovement("Squat", config)}
        for name in ("Push-up", "Pull-up", "Jumping Jack", "Russian Twist"):
            self.machines[name] = Movement(name, config)
        self.totals = dict.fromkeys(self.machines, 0)
        self.active = self.mode = self.candidate = None
        self.last_squat_gap_sample = -float("inf")
        self.last_valid = self.last_time = -float("inf")
        self.candidate_since = 0.

    def update(self, decision: Decision, pose: PoseFrame, smooth: AngleFrame, aspect: float) -> CountState:
        now = pose.seconds
        if not isfinite(now) or now <= self.last_time or smooth.seconds != now:
            raise ValueError("Counting needs synchronized, strictly increasing timestamps")
        self.last_time = now
        reset_reason = ""
        if self.mode != decision.mode:
            if self.active:
                reset_reason = "Mode changed"
            self.active = self.candidate = None
            self.mode = decision.mode
        gap = self.config["max_gap_seconds"]
        tracked_pause = (self.active == "Squat" and self.last_squat_gap_sample > self.last_valid
                         and now - self.last_squat_gap_sample <= gap
                         and now - self.last_valid <= self.squat_pause)
        if self.active and now - self.last_valid > gap and not tracked_pause:
            reset_reason = "Observation gap expired"
            self.machines[self.active].reset()
            self.active = None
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
                if self.active:
                    reset_reason = "Exercise switched"
                self.active, self.candidate = name, None
                self.machines[name].reset()
                self.last_squat_gap_sample = -float("inf")
        else:
            self.candidate = None

        if not self.active:
            return CountState(None, "Find start", 0., 0, warning, None, reset_reason=reset_reason)
        machine = self.machines[self.active]
        event = None
        if not warning:
            value, warning = measurement(self.active, pose, smooth.angles, self.config,
                                         self.visibility, aspect)
            if value is not None:
                self.last_valid = now
                start = machine.observe(value, now)
                if start is not None:
                    self.totals[self.active] += 1
                    event = CompletedCycle(self.active, self.totals[self.active], start, now)
        if warning and self.active == "Squat":
            machine.interrupt_samples()
            if (self.mode == "Auto" and warning in ("Recognition gap", "Confirming exercise")
                    and machine.phase not in ("Standing", "Find start")):
                value, _ = measurement("Squat", pose, smooth.angles, self.config, self.visibility, aspect)
                if value is not None:
                    # Preserve ownership only. Ambiguous frames supply neither
                    # phase transitions nor successful form observations.
                    self.last_squat_gap_sample = now
        return CountState(self.active, machine.phase, machine.progress, self.totals[self.active],
                          warning, event, machine.started, reset_reason)
