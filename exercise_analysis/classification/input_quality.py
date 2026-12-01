"""Check that every RF input angle is actually observable before inference.

The trained classifier has five LEFT-side angle inputs for every exercise.
This gate does not certify angle accuracy or the class predicted by the forest.
"""

from dataclasses import dataclass

from exercise_analysis.classification.prediction import Prediction
from exercise_analysis.features.joint_angles import RawAngleFrame
from exercise_analysis.pose import PoseFrame


ANGLE_JOINTS = {
    "Shoulder": ("LEFT_HIP", "LEFT_SHOULDER", "LEFT_ELBOW"),
    "Elbow": ("LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"),
    "Hip": ("LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE"),
    "Knee": ("LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"),
    "Ankle": ("LEFT_KNEE", "LEFT_ANKLE"),  # Final ray is a synthetic vertical reference.
}
REQUIRED_JOINTS = tuple(dict.fromkeys(joint for joints in ANGLE_JOINTS.values() for joint in joints))


@dataclass(frozen=True)
class InputQuality:
    missing_angles: tuple[str, ...]
    unreliable_joints: tuple[str, ...]

    @property
    def ready(self) -> bool:
        return not self.missing_angles

    @property
    def angles_text(self) -> str:
        return "Missing RF angles: " + ", ".join(self.missing_angles)

    @property
    def action_text(self) -> str:
        if self.unreliable_joints:
            names = ", ".join(joint.removeprefix("LEFT_").replace("_", " ") for joint in self.unreliable_joints)
            return "Show LEFT joints: " + names
        return "Angles unclear - separate joints / adjust camera"

    @property
    def feedback(self) -> str:
        if self.ready:
            return ""
        return self.angles_text + " | " + self.action_text


def inspect_input(pose: PoseFrame, raw: RawAngleFrame, min_visibility: float) -> InputQuality:
    """Catch missing, low-visibility, off-frame and degenerate classifier features."""
    if not 0 <= min_visibility <= 1:
        raise ValueError("Visibility threshold must be between zero and one")
    unreliable = []
    for name in REQUIRED_JOINTS:
        point = pose.landmarks.get(name)
        if (point is None or not point.reliable(min_visibility)
                or not 0 <= point.x <= 1 or not 0 <= point.y <= 1):
            unreliable.append(name)
    unreliable_set = set(unreliable)
    missing = []
    for name, angle in zip(ANGLE_JOINTS, raw.angles, strict=True):
        if angle is None or any(joint in unreliable_set for joint in ANGLE_JOINTS[name]):
            missing.append(name)
    return InputQuality(tuple(missing), tuple(unreliable))


def predict_if_ready(classifier, pose: PoseFrame, raw: RawAngleFrame, min_visibility: float):
    """Never pass incomplete or off-frame joint inputs to the random forest."""
    quality = inspect_input(pose, raw, min_visibility)
    if not quality.ready:
        return quality, Prediction(None, {}, None, None)
    return quality, classifier.predict_scored(raw)
