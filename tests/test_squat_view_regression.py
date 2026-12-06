"""Squat counting regression after the pull-up/twist AUTO geometry changes.

The original side-view demo has hands in front of the face at depth and
ankles well below the hips. Those features must not be interpreted as a
suspended pull-up or a seated V-sit. This test exercises AUTO through two
full repetitions, not only the isolated squat counter.
"""
import unittest
from unittest.mock import Mock, patch

from exercise_analysis.classification.prediction import Prediction
from exercise_analysis.confidence.auto_tracking import (
    condition_on_geometry, seated_twist_geometry)
from exercise_analysis.features.joint_angles import AngleFrame, Angles
from exercise_analysis.pose import Landmark, PoseFrame
from exercise_analysis.session import Session, config
from test_right_fallback import person
from test_pullup_webcam_recovery import exercise_pose
from test_russian_twist_oblique import oblique_pose


SCORES = {"Squat": .80, "Russian Twist": .04, "Push-up": .06,
          "Pull-up": .06, "Jumping Jack": .04}


def demo_squat_pose(t, *, bent, nose=True):
    points = dict(person().landmarks)
    if bent:
        # A normal knee-forward side squat, not a V-sit: the ankles are
        # far below the hip despite the knee being horizontally forward.
        points.update({
            "LEFT_SHOULDER": Landmark(.46, .36, 1),
            "RIGHT_SHOULDER": Landmark(.50, .36, 1),
            "LEFT_HIP": Landmark(.46, .61, 1),
            "RIGHT_HIP": Landmark(.50, .61, 1),
            "LEFT_KNEE": Landmark(.62, .67, 1),
            "RIGHT_KNEE": Landmark(.64, .67, 1),
            "LEFT_ANKLE": Landmark(.62, .91, 1),
            "RIGHT_ANKLE": Landmark(.64, .91, 1),
        })
    # Hands near the FACE and in front of the shoulders are standard for
    # a bodyweight squat; they do not prove an overhead bar grip.
    points["LEFT_ELBOW"] = Landmark(.43, .30 if bent else .26, 1)
    points["RIGHT_ELBOW"] = Landmark(.54, .30 if bent else .26, 1)
    points["LEFT_WRIST"] = Landmark(.40, .18, 1)
    points["RIGHT_WRIST"] = Landmark(.58, .18, 1)
    if not nose:
        points.pop("NOSE", None)
    return PoseFrame(t, points)


class SquatAutoViewRegressionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = config("counting")

    def test_squat_depth_is_not_mistaken_for_seated_v_sit(self):
        deep = demo_squat_pose(.1, bent=True)
        self.assertFalse(seated_twist_geometry(deep, 1., .5))
        # The old broad feet-to-hip distance gate accepted this posture
        # as Russian Twist despite clearly lowered (grounded) ankles.
        hip = deep.landmarks["LEFT_HIP"]
        ankle = deep.landmarks["LEFT_ANKLE"]
        self.assertGreater(ankle.y, hip.y)

    def test_squat_with_hands_at_face_height_is_allowed_at_both_endpoints(self):
        for bent, knee in ((False, 165), (True, 110)):
            for nose in (True, False):
                with self.subTest(bent=bent, nose=nose):
                    pose = demo_squat_pose(.1, bent=bent, nose=nose)
                    a = AngleFrame(.1, Angles(None, 165, None, knee, None))
                    raw = Prediction("Squat", SCORES, .8, .74)
                    outcome = condition_on_geometry(raw, pose, a, a, 1, .5, self.cfg)
                    self.assertIn("Squat", outcome.compatible)
                    self.assertEqual(outcome.prediction.exercise, "Squat")
                    self.assertEqual(raw.exercise, "Squat")

    def test_overhead_bar_still_rejects_spurious_squat(self):
        pose, a = exercise_pose(.1, 165)
        raw = Prediction("Squat", SCORES, .8, .74)
        outcome = condition_on_geometry(raw, pose, a, a, 1, .5, self.cfg)
        self.assertNotIn("Squat", outcome.compatible)

    def test_seated_oblique_twist_still_rejects_spurious_squat(self):
        pose, a = oblique_pose(.1, .7, raised=True)
        self.assertTrue(seated_twist_geometry(pose, 1, .5))
        raw = Prediction("Squat", SCORES, .8, .74)
        outcome = condition_on_geometry(raw, pose, a, a, 1, .5, self.cfg)
        self.assertNotIn("Squat", outcome.compatible)
        self.assertIn("Russian Twist", outcome.compatible)

    def test_original_squat_counter_thresholds_not_modified(self):
        self.assertEqual(self.cfg["Squat"],
                         dict(acquire_deg=150, start_deg=160,
                              depart_deg=145, peak_deg=135))

    def test_two_auto_squat_repetitions_survive_deep_posture_and_raised_hands(self):
        # First partial rise is ignored; the two subsequent complete
        # standing -> bottom -> standing movements must both be counted.
        sequence = (110, 165, 165, 165, 145, 120, 110, 120, 145, 165,
                    165, 145, 120, 110, 120, 145, 165)
        prediction = Prediction("Squat", SCORES, .8, .74)
        classifier = Mock(predict_scored=Mock(return_value=prediction))
        session = Session(classifier, dict(config("pose"), ema_alpha=1.0),
                          config("display"))

        def synthetic_angles(pose, aspect, visibility, *, side="LEFT"):
            i = round(pose.seconds * 10) - 1
            knee = sequence[i]
            return AngleFrame(pose.seconds, Angles(None, 165, None, knee, None))

        results = []
        with patch("exercise_analysis.session.motion_angles",
                   side_effect=synthetic_angles):
            for i, knee in enumerate(sequence, 1):
                pose = demo_squat_pose(i / 10, bent=knee <= 145)
                results.append(session.step(pose, 1))
        self.assertEqual(results[-1].completed, 2)
        self.assertEqual(results[-1].decision.active, "Squat")
        self.assertEqual(session.counter.totals["Squat"], 2)
        self.assertEqual(sum(r.count.event is not None for r in results), 2)
        self.assertTrue(all(r.decision.active in ("Unknown", "Squat")
                            for r in results))
        self.assertEqual(classifier.predict_scored.call_count, len(sequence))


if __name__ == "__main__":
    unittest.main()
