"""Conservative bilateral backup for the five raw random-forest features.

The forest was trained on LEFT angles. Substituted RIGHT angles preserve the
unsigned 2D formula but remain out-of-training-distribution approximations.
This gate does not prove that an occlusion (rather than a pose error) occurred.
"""
from dataclasses import dataclass

from exercise_analysis.classification.prediction import Prediction
from exercise_analysis.features.joint_angles import Angles, RawAngleFrame, extract_side
from exercise_analysis.pose import PoseFrame

ANGLE_JOINTS = {
    "Shoulder": ("HIP", "SHOULDER", "ELBOW"),
    "Elbow": ("SHOULDER", "ELBOW", "WRIST"),
    "Hip": ("SHOULDER", "HIP", "KNEE"),
    "Knee": ("HIP", "KNEE", "ANKLE"),
    "Ankle": ("KNEE", "ANKLE"),  # The second ray is a fixed vertical reference.
}
REQUIRED_JOINTS = tuple("LEFT_" + name for name in
                        dict.fromkeys(joint for joints in ANGLE_JOINTS.values() for joint in joints))
FRAME_MARGIN = .015


def _joint_ok(pose, name, visibility, margin=0.):
    point = pose.landmarks.get(name)
    return (point is not None and point.reliable(visibility)
            and margin <= point.x <= 1 - margin and margin <= point.y <= 1 - margin)


def full_body_evidence(pose: PoseFrame, visibility: float) -> bool:
    """Conservative *framing proxy*, not a proof of occlusion or anatomical visibility.

    Require visible head and a reliable in-frame landmark for every body
    segment. One side may be hidden, so do not insist both sides are reliable.
    """
    if not _joint_ok(pose, "NOSE", visibility, FRAME_MARGIN):
        return False
    return all(any(_joint_ok(pose, side + "_" + joint, visibility, FRAME_MARGIN)
                   for side in ("LEFT", "RIGHT"))
               for joint in ("SHOULDER", "ELBOW", "WRIST", "HIP", "KNEE", "ANKLE"))


@dataclass(frozen=True)
class InputQuality:
    missing_angles: tuple[str, ...]
    unreliable_joints: tuple[str, ...]
    features: RawAngleFrame | None = None
    sources: tuple[str | None, ...] = ()
    replaced_angles: tuple[str, ...] = ()
    full_body: bool = False
    fallback_allowed: bool = False

    @property
    def ready(self) -> bool:
        return not self.missing_angles

    @property
    def fallback_used(self) -> bool:
        return bool(self.replaced_angles)

    @property
    def angles_text(self) -> str:
        return "Missing RF angles: " + ", ".join(self.missing_angles)

    @property
    def action_text(self) -> str:
        if not self.fallback_allowed and not self.ready:
            if self.full_body:
                return "RIGHT fallback disabled or LEFT side leaves frame; show LEFT joints"
            return "Show whole body (head to feet) and keep joints inside frame"
        if self.unreliable_joints:
            names = ", ".join(joint.removeprefix("LEFT_").replace("_", " ")
                              for joint in self.unreliable_joints)
            return "Show LEFT joints: " + names
        return "Angles unclear - separate joints / adjust camera"

    @property
    def feedback(self) -> str:
        if self.ready:
            return ""
        return self.angles_text + " | " + self.action_text

    @property
    def source_for(self):
        return dict(zip(ANGLE_JOINTS, self.sources))


def inspect_input(pose: PoseFrame, raw: RawAngleFrame, min_visibility: float, *, allow_fallback=True) -> InputQuality:
    """Fill unavailable left features from right only if framing permits it."""
    if not 0 <= min_visibility <= 1:
        raise ValueError("Visibility threshold must be between zero and one")
    if not isinstance(raw, RawAngleFrame):
        raise ValueError("Expected raw LEFT-side RF features")

    unreliable = tuple(name for name in REQUIRED_JOINTS
                       if not _joint_ok(pose, name, min_visibility))
    missing_left = {name for name, value in zip(ANGLE_JOINTS, raw.angles, strict=True)
                    if value is None or any("LEFT_" + part in unreliable for part in ANGLE_JOINTS[name])}
    framed = full_body_evidence(pose, min_visibility) if missing_left else False

    # A left point whose estimate actually leaves the frame is evidence of
    # cropping, not safe evidence of overlap. Missing or low-visibility points
    # *inside* the frame may instead be occluded.
    cropped_left = any(
        name in pose.landmarks
        and not (FRAME_MARGIN <= pose.landmarks[name].x <= 1 - FRAME_MARGIN
                 and FRAME_MARGIN <= pose.landmarks[name].y <= 1 - FRAME_MARGIN)
        for name in unreliable
    )
    allow_right = allow_fallback and framed and not cropped_left
    right = extract_side(pose, min_visibility, "RIGHT") if allow_right else None
    right_invalid = set()
    if allow_right:
        right_invalid = {
            name for name, parts in ANGLE_JOINTS.items()
            if any(not _joint_ok(pose, "RIGHT_" + part, min_visibility) for part in parts)
        }

    chosen, sources, replaced, missing = [], [], [], []
    for i, name in enumerate(ANGLE_JOINTS):
        if name not in missing_left:
            chosen.append(raw.angles[i])
            sources.append("LEFT")
        elif right is not None and name not in right_invalid and right.angles[i] is not None:
            chosen.append(right.angles[i])
            sources.append("RIGHT")
            replaced.append(name)
        else:
            chosen.append(None)
            sources.append(None)
            missing.append(name)
    features = RawAngleFrame(raw.seconds, Angles(*chosen))
    return InputQuality(tuple(missing), unreliable, features, tuple(sources),
                        tuple(replaced), framed, allow_right)


def predict_if_ready(classifier, pose: PoseFrame, raw: RawAngleFrame, min_visibility: float, *, allow_fallback=True):
    """Use a full five-angle vector or abstain; never feed None to the forest."""
    quality = inspect_input(pose, raw, min_visibility, allow_fallback=allow_fallback)
    if not quality.ready:
        return quality, Prediction(None, {}, None, None)
    return quality, classifier.predict_scored(quality.features)
