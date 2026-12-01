"""Classifier input gate tests; no real video or trained forest required."""

import unittest
from unittest.mock import Mock

from exercise_analysis.classification.input_quality import (
    ANGLE_JOINTS, REQUIRED_JOINTS, inspect_input, predict_if_ready,
)
from exercise_analysis.classification.prediction import Prediction
from exercise_analysis.features.joint_angles import extract
from exercise_analysis.pose import Landmark, PoseFrame


POINTS = {
    "LEFT_SHOULDER": (.40, .30),
    "LEFT_ELBOW": (.52, .40),
    "LEFT_WRIST": (.58, .49),
    "LEFT_HIP": (.40, .55),
    "LEFT_KNEE": (.44, .72),
    "LEFT_ANKLE": (.50, .90),
}


def pose_with(changes=None):
    points = {name: Landmark(*xy, 1.) for name, xy in POINTS.items()}
    for name, value in (changes or {}).items():
        if value is None:
            points.pop(name, None)
        else:
            points[name] = value
    return PoseFrame(.1, points)


class InputQualityTests(unittest.TestCase):
    def evaluate(self, pose):
        return inspect_input(pose, extract(pose, .5), .5)

    def test_five_complete_angles_are_passed_to_the_forest(self):
        pose = pose_with()
        raw = extract(pose, .5)
        expected = Prediction("Squat", {"Squat": .9}, .9, .7)
        classifier = Mock(predict_scored=Mock(return_value=expected))
        quality, predicted = predict_if_ready(classifier, pose, raw, .5)
        self.assertTrue(quality.ready)
        self.assertEqual(quality.missing_angles, ())
        self.assertEqual(quality.unreliable_joints, ())
        self.assertEqual(predicted, expected)
        classifier.predict_scored.assert_called_once_with(raw)

    def test_each_missing_left_joint_names_the_affected_angles_and_blocks_inference(self):
        for joint in REQUIRED_JOINTS:
            with self.subTest(joint=joint):
                pose = pose_with({joint: None})
                classifier = Mock()
                quality, prediction = predict_if_ready(classifier, pose, extract(pose, .5), .5)
                expected = tuple(name for name, joints in ANGLE_JOINTS.items() if joint in joints)
                self.assertEqual(quality.unreliable_joints, (joint,))
                self.assertEqual(quality.missing_angles, expected)
                self.assertIn(joint.removeprefix("LEFT_"), quality.action_text)
                self.assertTrue(prediction.missing_input)
                classifier.predict_scored.assert_not_called()

    def test_low_visibility_is_not_a_valid_angle(self):
        pose = pose_with({"LEFT_WRIST": Landmark(.58, .49, .49)})
        quality = self.evaluate(pose)
        self.assertEqual(quality.missing_angles, ("Elbow",))
        self.assertEqual(quality.unreliable_joints, ("LEFT_WRIST",))

    def test_off_frame_left_joint_blocks_forest_even_when_raw_geometry_exists(self):
        pose = pose_with({"LEFT_ANKLE": Landmark(1.15, .90, 1.)})
        raw = extract(pose, .5)
        # Raw Kaggle-style extraction may compute from off-frame coordinates;
        # inference must not use those angles in a live camera session.
        self.assertIsNotNone(raw.angles.Knee_Angle)
        self.assertIsNotNone(raw.angles.Ankle_Angle)
        quality, prediction = predict_if_ready(Mock(), pose, raw, .5)
        self.assertEqual(quality.missing_angles, ("Knee", "Ankle"))
        self.assertEqual(quality.unreliable_joints, ("LEFT_ANKLE",))
        self.assertTrue(prediction.missing_input)

    def test_degenerate_geometry_gives_angle_warning_without_a_false_joint_label(self):
        pose = pose_with({"LEFT_ELBOW": Landmark(.4, .3, 1.)})
        quality = self.evaluate(pose)
        self.assertFalse(quality.ready)
        self.assertIn("Elbow", quality.missing_angles)
        self.assertEqual(quality.unreliable_joints, ())
        self.assertIn("Angles unclear", quality.action_text)

    def test_empty_pose_asks_for_the_whole_left_side(self):
        pose = PoseFrame(.1, {})
        quality = self.evaluate(pose)
        self.assertEqual(quality.missing_angles, tuple(ANGLE_JOINTS))
        self.assertEqual(quality.unreliable_joints, REQUIRED_JOINTS)

    def test_visibility_parameter_validated(self):
        pose = pose_with()
        with self.assertRaises(ValueError):
            inspect_input(pose, extract(pose, .5), 1.1)


if __name__ == "__main__":
    unittest.main()
