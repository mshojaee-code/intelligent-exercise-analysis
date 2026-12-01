"""Auto mode: verify geometric filtering and temporal counting under RF flicker."""
import unittest
from unittest.mock import Mock, patch

from exercise_analysis.classification.prediction import Prediction
from exercise_analysis.confidence.auto_tracking import (
    CycleAwareTracker, condition_on_geometry)
from exercise_analysis.confidence.recognition import Decision
from exercise_analysis.features.joint_angles import AngleFrame, Angles, extract
from exercise_analysis.pose import Landmark, PoseFrame
from exercise_analysis.session import Session, config
from test_counting import frame
from test_right_fallback import person


def scored(primary, probabilities):
    values = sorted(probabilities.values(), reverse=True)
    return Prediction(primary, probabilities, values[0], values[0] - values[1])


class GeometryAutoTests(unittest.TestCase):
    def setUp(self):
        self.counter_config = config("counting")

    def test_side_view_rejects_high_confidence_jumping_jack_and_pushup(self):
        pose = person({"LEFT_KNEE": Landmark(.49, .72, .1)})
        both = extract(pose, .0)
        # Motion values only need to be measurable; the shape is right-side.
        right = AngleFrame(pose.seconds, Angles(None, 140, None, 130, None))
        left = AngleFrame(pose.seconds, Angles(None, None, None, None, None))
        raw = scored("Jumping Jack", {
            "Squat": .22, "Push-up": .42, "Pull-up": .08,
            "Jumping Jack": .23, "Russian Twist": .05})
        result = condition_on_geometry(raw, pose, left, right, 1, .5, self.counter_config)
        self.assertIn("Squat", result.compatible)
        self.assertNotIn("Push-up", result.compatible)
        self.assertNotIn("Jumping Jack", result.compatible)
        self.assertEqual(result.prediction.exercise, "Squat")
        self.assertEqual(result.prediction.top_score, 1.0)
        self.assertEqual(raw.exercise, "Jumping Jack")  # Raw RF remains unchanged.

    def test_horizontal_pushup_remains_eligible(self):
        pose, angles = frame("Push-up", 160, .1)
        raw = scored("Push-up", {
            "Squat": .23, "Push-up": .66, "Pull-up": .06,
            "Jumping Jack": .03, "Russian Twist": .02})
        result = condition_on_geometry(raw, pose, angles, angles, 1, .5, self.counter_config)
        self.assertIn("Push-up", result.compatible)
        self.assertNotIn("Squat", result.compatible)
        self.assertEqual(result.prediction.exercise, "Push-up")

    def test_frontal_jumping_jack_remains_eligible(self):
        pose, angles = frame("Jumping Jack", 0, .1)
        raw = scored("Jumping Jack", {
            "Squat": .05, "Push-up": .05, "Pull-up": .05,
            "Jumping Jack": .70, "Russian Twist": .15})
        result = condition_on_geometry(raw, pose, angles, angles, 1, .5, self.counter_config)
        self.assertIn("Jumping Jack", result.compatible)
        self.assertEqual(result.prediction.exercise, "Jumping Jack")

    def test_no_geometry_and_missing_features_do_not_forge_confidence(self):
        pose = person({"LEFT_KNEE": Landmark(.49, .72, .1)})
        frame_angles = AngleFrame(.1, Angles(None, None, None, None, None))
        raw = scored("Jumping Jack", {
            "Squat": .05, "Push-up": .03, "Pull-up": .01,
            "Jumping Jack": .89, "Russian Twist": .02})
        result = condition_on_geometry(raw, pose, frame_angles, frame_angles, 1, .5,
                                       self.counter_config)
        self.assertEqual(result.prediction.top_score, 0)
        missing = Prediction(None, {}, None, None)
        self.assertEqual(condition_on_geometry(missing, pose, frame_angles, frame_angles, 1,
                                               .5, self.counter_config).prediction, missing)


class CycleAwareTrackerTests(unittest.TestCase):
    def test_bridges_flicker_but_not_invalid_pose_or_infinite_unknown(self):
        tracker = CycleAwareTracker()
        squat = Decision("Squat", "Auto", "Majority vote", True)
        unknown = Decision("Unknown", "Auto", "Low score", True)
        self.assertEqual(tracker.update(squat, .2, compatible=("Squat",)).active, "Squat")
        self.assertEqual(tracker.update(unknown, .5, compatible=("Squat",),
                                        phase="Descending").active, "Squat")
        self.assertEqual(tracker.update(unknown, 1.5, compatible=("Squat",),
                                        phase="Descending").active, "Unknown")
        invalid = Decision("Unknown", "Auto", "Missing landmarks", False)
        self.assertEqual(tracker.update(invalid, 1.6, compatible=("Squat",)).active, "Unknown")

    def test_sustained_challenger_switches_only_after_cycle_or_lock_timeout(self):
        tracker = CycleAwareTracker()
        tracker.update(Decision("Squat", "Auto", "", True), .1, compatible=("Squat",))
        rival = Decision("Jumping Jack", "Auto", "Majority vote", True)
        for t in (.2, .5, 1.1):
            kept = tracker.update(rival, t, compatible=("Squat", "Jumping Jack"),
                                  phase="Attempt depth")
            self.assertEqual(kept.active, "Squat")
        self.assertEqual(tracker.update(rival, 1.15,
                                        compatible=("Squat", "Jumping Jack"),
                                        phase="Standing").active, "Jumping Jack")
        tracker.reset()
        self.assertEqual(tracker.update(rival, 1.2, compatible=("Jumping Jack",)).active,
                         "Jumping Jack")

    def test_no_holding_when_camera_or_figure_incompatible(self):
        tracker = CycleAwareTracker()
        tracker.update(Decision("Squat", "Auto", "", True), .1, compatible=("Squat",))
        jack = Decision("Jumping Jack", "Auto", "", True)
        self.assertEqual(tracker.update(jack, .2, compatible=("Jumping Jack",),
                                        phase="Descending").active, "Jumping Jack")


class AutoIntegrationTests(unittest.TestCase):
    def test_partial_then_two_real_cycles_survive_wrong_rf_labels_and_low_scores(self):
        # A partial rise at the start is not a repetition.
        sequence = (95, 160, 165, 140, 110, 140, 165, 165, 140, 110, 140, 165)
        predictions = []
        for i in range(len(sequence)):
            if i in (5, 6, 9):
                probs = {"Squat": .10, "Push-up": .01, "Pull-up": .01,
                         "Jumping Jack": .86, "Russian Twist": .02}
                predictions.append(scored("Jumping Jack", probs))
            else:
                probs = {"Squat": .22, "Push-up": .43, "Pull-up": .07,
                         "Jumping Jack": .23, "Russian Twist": .05}
                predictions.append(scored("Push-up", probs))
        classifier = Mock(predict_scored=Mock(side_effect=predictions))
        session = Session(classifier, dict(config("pose"), ema_alpha=1.0), config("display"))

        def synthetic_motion(pose, aspect, visibility, *, side="LEFT"):
            angle = sequence[round(pose.seconds * 10) - 1]
            return AngleFrame(pose.seconds, Angles(
                None, 165 if side == "RIGHT" else None,
                None, angle if side == "RIGHT" else None, None))

        states = []
        with patch("exercise_analysis.session.motion_angles", side_effect=synthetic_motion):
            for i, _ in enumerate(sequence, 1):
                start = person({"LEFT_KNEE": Landmark(.49, .72, .1)})
                pose = PoseFrame(i / 10, start.landmarks)
                states.append(session.step(pose, 1))

        self.assertEqual(states[0].completed, 0)
        self.assertEqual(states[-1].completed, 2)
        self.assertEqual(states[-1].decision.active, "Squat")
        self.assertEqual(states[-1].count.side, "RIGHT")
        self.assertEqual(states[-1].quality["UNASSESSABLE"], 2)
        self.assertTrue(all(s.decision.active in ("Unknown", "Squat") for s in states))
        self.assertTrue(any(s.prediction.exercise == "Jumping Jack" and
                            s.decision.active == "Squat" for s in states))
        self.assertTrue(all(s.input_quality.ready for s in states))
        self.assertEqual(classifier.predict_scored.call_count, len(sequence))


if __name__ == "__main__":
    unittest.main()
