"""Geometry-conditioned evidence and cycle-aware stabilization for AUTO mode.

Geometry is used to veto impossible *views*, not to certify exercise identity.
Forest confidence displayed to the user remains the original uncalibrated
single-frame confidence. Conditional probabilities here only drive voting.
"""
from dataclasses import dataclass
from math import isfinite

from exercise_analysis.classification.prediction import Prediction
from exercise_analysis.confidence.recognition import Decision
from exercise_analysis.counting.cycles import FLEXION, measurement


MIN_RAW_SUPPORT = .12
UNKNOWN_BRIDGE_SECONDS = 1.15
CHALLENGER_SECONDS = .80
MAX_MOVING_LOCK_SECONDS = 3.0
MOVING_PHASES = {
    "Descending", "Attempt depth", "Returning",
    "Lowering", "Bent", "Pulling", "Upper",
    "Opening", "Open", "Closing", "First side", "Opposite side",
}


@dataclass(frozen=True)
class GeometricEvidence:
    prediction: Prediction
    compatible: tuple[str, ...]
    plausible: tuple[str, ...]


def _plausible(name, pose, side, aspect, visibility):
    """Additional physical checks beyond the counter's view prerequisites."""
    if name not in ("Squat", "Pull-up"):
        return True
    shoulder = pose.landmarks.get(side + "_SHOULDER")
    hip = pose.landmarks.get(side + "_HIP")
    if shoulder is None or hip is None:
        return False
    dx = (shoulder.x - hip.x) * aspect
    dy = shoulder.y - hip.y
    if not isfinite(dx) or not isfinite(dy) or abs(dy) < .7 * abs(dx):
        return False
    if name == "Pull-up":
        wrist = pose.landmarks.get(side + "_WRIST")
        if wrist is None or wrist.y > shoulder.y - .16 * abs(dy):
            return False
    return True


def condition_on_geometry(prediction, pose, left, right, aspect, visibility,
                          counting_config, *, raw_support=MIN_RAW_SUPPORT):
    """Filter RF scores to physically plausible countable views.

    Reject top-class scores from a demonstrably wrong camera/body geometry.
    Preserve the raw score object separately in the Session dashboard. Do
    not create recognition evidence if *none* of the forest's raw class
    probabilities supports an admissible class.
    """
    if prediction.missing_input or not prediction.scores:
        return GeometricEvidence(prediction, (), ())
    valid = []
    for name in prediction.scores:
        if name in FLEXION:
            sides = (("LEFT", left), ("RIGHT", right))
        else:
            sides = (("LEFT", left),)
        for side, angles in sides:
            value, error = measurement(
                name, pose, angles.angles, counting_config, visibility, aspect, side=side)
            if value is not None and not error and _plausible(
                    name, pose, side, aspect, visibility):
                valid.append(name)
                break
    supported = {name: max(0., prediction.scores[name])
                 for name in valid if prediction.scores[name] >= raw_support}
    if not supported:
        # Keep a nonmissing RF frame, but do not feed a class vote.
        return GeometricEvidence(
            Prediction(prediction.exercise, prediction.scores, 0., 0.),
            tuple(valid), ())
    total = sum(supported.values())
    conditioned = {name: score / total for name, score in supported.items()}
    ranked = sorted(conditioned, key=conditioned.get, reverse=True)
    label = ranked[0]
    second = conditioned[ranked[1]] if len(ranked) > 1 else 0.
    return GeometricEvidence(
        Prediction(label, conditioned, conditioned[label], conditioned[label] - second),
        tuple(valid), tuple(supported))


class CycleAwareTracker:
    """Hold an already-confirmed exercise through short RF flicker.

    It cannot create a first classification, bridge missing pose inputs or
    make bad geometry countable. A new class requires actual RF consensus and
    a sustained challenger (unless the old exercise view is no longer valid).
    """
    def __init__(self, *, bridge_seconds=UNKNOWN_BRIDGE_SECONDS,
                 challenger_seconds=CHALLENGER_SECONDS,
                 moving_lock_seconds=MAX_MOVING_LOCK_SECONDS):
        self.bridge_seconds = bridge_seconds
        self.challenger_seconds = challenger_seconds
        self.moving_lock_seconds = moving_lock_seconds
        self.reset()

    def reset(self):
        self.active = None
        self.last_agree = -float("inf")
        self.pending = None
        self.pending_since = -float("inf")

    def update(self, proposal: Decision, seconds: float, *,
               compatible: tuple[str, ...] = (), phase: str = "Find start") -> Decision:
        if proposal.mode == "Manual":
            self.reset()
            return proposal
        if not proposal.features_valid:
            self.pending = None
            return proposal

        if self.active is None:
            if proposal.active != "Unknown":
                self.active, self.last_agree = proposal.active, seconds
            return proposal

        if proposal.active == self.active:
            self.last_agree = seconds
            self.pending = None
            return proposal

        # Do not keep a stale class whose physical view is no longer supported.
        if self.active not in compatible:
            self.pending = None
            if proposal.active != "Unknown":
                self.active, self.last_agree = proposal.active, seconds
            return proposal

        if proposal.active == "Unknown":
            self.pending = None
            if seconds - self.last_agree <= self.bridge_seconds:
                return Decision(self.active, "Auto", "Brief RF uncertainty; retaining exercise", True)
            return proposal

        if self.pending != proposal.active:
            self.pending, self.pending_since = proposal.active, seconds
        moving = phase in MOVING_PHASES
        if moving and seconds - self.last_agree <= self.moving_lock_seconds:
            return Decision(self.active, "Auto", "Continuing in-progress cycle", True)
        if seconds - self.pending_since < self.challenger_seconds:
            return Decision(self.active, "Auto", "Confirming different exercise", True)
        self.active, self.last_agree = proposal.active, seconds
        self.pending = None
        return Decision(self.active, "Auto", "Confirmed exercise transition", True)
