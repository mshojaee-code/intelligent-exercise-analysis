"""Geometry-conditioned evidence and cycle-aware stabilization for AUTO mode.

Geometry is used to veto impossible *views*, not to certify exercise identity.
Forest confidence displayed to the user remains the original uncalibrated
single-frame confidence. Conditional probabilities here only drive voting.
"""
from dataclasses import dataclass
from math import hypot, isfinite

from exercise_analysis.classification.prediction import Prediction
from exercise_analysis.confidence.recognition import Decision
from exercise_analysis.counting.cycles import FLEXION, measurement
from exercise_analysis.form.geometry import internal


MIN_RAW_SUPPORT = .12
# Of the five trained classes, Russian Twist is the seated feet-forward one.
# Once this exact geometry is verified, accept smaller but still positive RF
# support; the original RF probabilities remain displayed and unmodified.
SEATED_TWIST_MIN_RAW_SUPPORT = .02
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


def seated_twist_geometry(pose, aspect, visibility):
    """Check a real bent-knee, feet-forward seated V-sit; no class label input.

    A vertical upper body by itself resembles a squat to a frame RF. The
    ankle/knee displacement and bent knee distinguish a seated Russian
    Twist from an upright or deep squat, without needing ground contact.
    Require one complete independently measured leg, not invented joints.
    """
    for side in ("LEFT", "RIGHT"):
        keys = (side + "_SHOULDER", side + "_HIP",
                side + "_KNEE", side + "_ANKLE")
        if any(key not in pose.landmarks for key in keys):
            continue
        shoulder, hip, knee, ankle = [pose.landmarks[key] for key in keys]
        if any(not p.reliable(visibility) or
               not 0 <= p.x <= 1 or not 0 <= p.y <= 1
               for p in (shoulder, hip, knee, ankle)):
            continue
        a = (shoulder.x * aspect, shoulder.y)
        h = (hip.x * aspect, hip.y)
        k = (knee.x * aspect, knee.y)
        f = (ankle.x * aspect, ankle.y)
        torso = hypot(h[0] - a[0], h[1] - a[1])
        bend = internal(h, k, f)
        if torso and bend is not None and bend <= 165 and (
            abs(k[1] - h[1]) <= 1.0 * torso
            and min(k[1] - h[1], f[1] - h[1]) >= -0.65 * torso
            and (max(abs(k[0] - h[0]), abs(f[0] - h[0])) >= .29 * torso)
            # A seated twist has feet near hip height (on the floor in
            # front, or lifted). A standing/deep squat has ankles far
            # BELOW the hip even when knees are bent and reach forward.
            # The former 1.50 torso cutoff also matched squat bottoms.
            and abs(f[1] - h[1]) <= .85 * torso
        ):
            return True
    return False


def _plausible(name, pose, side, aspect, visibility, movement_angle=None,
               *, seated=False):
    """Additional physical checks beyond the counter's view prerequisites."""
    if name == "Russian Twist":
        return seated
    if name == "Squat" and seated:
        # A visible, bent-knee feet-forward V-sit is not a standing squat.
        return False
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
    if name == "Squat":
        # A person suspended from an overhead bar can look like a vertical
        # standing squat to the RF, particularly across edited camera cuts.
        # When BOTH independently observed wrists stay at/above the shoulder
        # line, it is not a suitable regular bodyweight-squat viewpoint.
        overhead = []
        nose = pose.landmarks.get("NOSE")
        head_visible = (nose is not None and nose.reliable(visibility)
                        and 0 <= nose.x <= 1 and 0 <= nose.y <= 1)
        for limb in ("LEFT", "RIGHT"):
            arm_shoulder = pose.landmarks.get(limb + "_SHOULDER")
            wrist = pose.landmarks.get(limb + "_WRIST")
            if (arm_shoulder is None or wrist is None
                    or not arm_shoulder.reliable(visibility)
                    or not wrist.reliable(visibility)
                    or not 0 <= wrist.y <= 1):
                continue
            # A bar grip is genuinely ABOVE THE HEAD. Squat hands held
            # in front of the face or just above the shoulders are normal
            # and must never suppress knee flexion/counting evidence.
            # If the head is hidden, require a much larger measured
            # shoulder-to-wrist elevation before vetoing Squat.
            limit = (min(arm_shoulder.y - .30 * abs(dy),
                         nose.y - .02 * abs(dy))
                     if head_visible else
                     arm_shoulder.y - .65 * abs(dy))
            overhead.append(wrist.y <= limit)
        # Both genuine overhead grips, or one plus straight legs, support
        # suspension rather than ordinary squat. They do not prove a bar.
        if (len(overhead) == 2 and all(overhead)) or (
                overhead and any(overhead)
                and movement_angle is not None and movement_angle >= 155):
            return False
    # Pull-up overhead grip was already validated by measurement(), using
    # either *real* wrist with a small pull-up-specific perspective tolerance.
    # Do not impose a second, incompatible, stricter wrist gate here.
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
    seated = seated_twist_geometry(pose, aspect, visibility)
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
                    name, pose, side, aspect, visibility, value, seated=seated):
                valid.append(name)
                break
    supported = {
        name: max(0., prediction.scores[name])
        for name in valid
        if prediction.scores[name] >= (
            min(raw_support, SEATED_TWIST_MIN_RAW_SUPPORT)
            if name == "Russian Twist" and seated else raw_support)
    }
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
