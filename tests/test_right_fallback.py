"""Synthetic regression tests for conservative RIGHT-side occlusion fallback."""
import unittest
from unittest.mock import Mock, patch

from exercise_analysis.classification.input_quality import inspect_input, predict_if_ready
from exercise_analysis.classification.prediction import Prediction
from exercise_analysis.confidence.recognition import Decision
from exercise_analysis.counting.cycles import SessionCounter
from exercise_analysis.features.joint_angles import Angles, AngleFrame, extract
from exercise_analysis.form.geometry import motion_angles
from exercise_analysis.pose import Landmark, PoseFrame
from exercise_analysis.session import Session, config
from test_counting import frame


POINTS = {
    "NOSE": (.5, .12),
    "LEFT_SHOULDER": (.48, .3),
    "LEFT_ELBOW": (.47, .39),
    "LEFT_WRIST": (.48, .48),
    "LEFT_HIP": (.48, .55),
    "LEFT_KNEE": (.49, .72),
    "LEFT_ANKLE": (.49, .90),
    "RIGHT_SHOULDER": (.52, .3),
    "RIGHT_ELBOW": (.53, .39),
    "RIGHT_WRIST": (.52, .48),
    "RIGHT_HIP": (.52, .55),
    "RIGHT_KNEE": (.51, .72),
    "RIGHT_ANKLE": (.51, .90),
}


def person(changes=None):
    points = {k: Landmark(*v, 1.) for k, v in POINTS.items()}
    for key, value in (changes or {}).items():
        if value is None:
            points.pop(key, None)
        else:
            points[key] = value
    return PoseFrame(.1, points)


class BilateralFallbackTests(unittest.TestCase):
    def quality(self, pose):
        return inspect_input(pose, extract(pose, .5), .5)

    def test_prefers_left_when_all_left_angles_present(self):
        quality = self.quality(person())
        self.assertTrue(quality.ready)
        self.assertFalse(quality.fallback_used)
        self.assertEqual(quality.sources, ("LEFT",) * 5)

    def test_right_knee_replaces_all_dependent_features_when_in_frame(self):
        pose = person({"LEFT_KNEE": Landmark(.49, .72, .1)})
        quality = self.quality(pose)
        self.assertTrue(quality.full_body)
        self.assertTrue(quality.ready)
        self.assertEqual(quality.missing_angles, ())
        self.assertEqual(quality.replaced_angles, ("Hip", "Knee", "Ankle"))
        self.assertEqual(quality.sources, ("LEFT", "LEFT", "RIGHT", "RIGHT", "RIGHT"))
        self.assertAlmostEqual(quality.features.angles.Hip_Angle,
                               extract_side_right(pose).angles.Hip_Angle)

    def test_right_elbow_feature_is_selected_and_forest_receives_complete_vector(self):
        pose = person({"LEFT_ELBOW": Landmark(.47, .39, .1)})
        expected = Prediction("Squat", {"Squat": .9}, .9, .8)
        clf = Mock(predict_scored=Mock(return_value=expected))
        quality, pred = predict_if_ready(clf, pose, extract(pose, .5), .5)
        self.assertTrue(quality.ready)
        self.assertEqual(quality.replaced_angles, ("Shoulder", "Elbow"))
        self.assertEqual(pred, expected)
        passed = clf.predict_scored.call_args.args[0]
        self.assertEqual(tuple(passed.angles), tuple(quality.features.angles))
        self.assertNotIn(None, passed.angles)

    def test_out_of_frame_left_joint_is_not_assumed_occluded(self):
        pose = person({"LEFT_KNEE": Landmark(1.2, .72, .1)})
        quality, pred = predict_if_ready(Mock(), pose, extract(pose, .5), .5)
        self.assertFalse(quality.fallback_allowed)
        self.assertFalse(quality.ready)
        self.assertEqual(quality.missing_angles, ("Hip", "Knee", "Ankle"))
        self.assertTrue(pred.missing_input)

    def test_cropped_head_or_ankles_blocks_right_substitution(self):
        for changes in ({"NOSE": None},
                        {"NOSE": Landmark(.5, -.1, 1.)},
                        {"LEFT_ANKLE": None, "RIGHT_ANKLE": None}):
            with self.subTest(changes=changes):
                pose = person({**changes, "LEFT_KNEE": Landmark(.49, .72, .1)})
                quality = self.quality(pose)
                self.assertFalse(quality.fallback_allowed)
                self.assertFalse(quality.ready)

    def test_missing_right_counterpart_preserves_warning(self):
        pose = person({"LEFT_KNEE": Landmark(.49, .72, .1),
                       "RIGHT_KNEE": Landmark(.51, .72, .1)})
        quality = self.quality(pose)
        self.assertFalse(quality.ready)
        self.assertIn("Knee", quality.missing_angles)

    def test_right_counting_completes_squat_and_switch_resets_partial(self):
        counter = SessionCounter(config("counting"), .5)
        for t, value in ((.1, 165), (.2, 110), (.3, 140), (.4, 165)):
            pose, _ = frame("Squat", value, t)
            pose.landmarks.update({
                "RIGHT_SHOULDER": Landmark(.51, .3, 1.),
                "RIGHT_KNEE": Landmark(.52, .7, 1.),
                "RIGHT_ANKLE": Landmark(.52, .9, 1.),
                "LEFT_KNEE": Landmark(.5, .7, .1),
            })
            motion = AngleFrame(t, Angles(None, None, None, value, None))
            state = counter.update(Decision("Squat", "Auto", "", True), pose, motion, 1, side="RIGHT")
        self.assertEqual(state.total, 1)
        self.assertEqual(state.side, "RIGHT")
        self.assertIsNotNone(state.event)

        # A flip back to LEFT cannot complete the half-cycle started on RIGHT.
        for t, value, side in ((.5, 165, "RIGHT"), (.6, 110, "RIGHT"), (.7, 165, "LEFT")):
            pose, _ = frame("Squat", value, t)
            pose.landmarks.update({
                "RIGHT_SHOULDER": Landmark(.51, .3, 1.),
                "RIGHT_KNEE": Landmark(.52, .7, 1.),
                "RIGHT_ANKLE": Landmark(.52, .9, 1.),
            })
            state = counter.update(Decision("Squat", "Auto", "", True), pose,
                                   AngleFrame(t, Angles(None, None, None, value, None)),
                                   1, side=side)
        self.assertIsNone(state.event)
        self.assertEqual(state.total, 1)

    def test_short_right_counted_cycle_still_requires_quality_coverage(self):
        from exercise_analysis.form.assessment import FormAssessor
        assessor = FormAssessor(config("form"), .5)
        counter = SessionCounter(config("counting"), .5)
        results = []
        for t, value in ((.1, 165), (.2, 110), (.3, 140), (.4, 165)):
            pose, _ = frame("Squat", value, t)
            pose.landmarks.update({
                "RIGHT_SHOULDER": Landmark(.51, .3, 1.),
                "RIGHT_KNEE": Landmark(.52, .7, 1.),
                "RIGHT_ANKLE": Landmark(.52, .9, 1.),
                "LEFT_KNEE": Landmark(.5, .7, .1),
            })
            motion = AngleFrame(t, Angles(None, None, None, value, None))
            state = counter.update(Decision("Squat", "Auto", "", True), pose, motion, 1, side="RIGHT")
            result = assessor.update(state, pose, motion, 1)
            if result:
                results.append(result)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].status, "UNASSESSABLE")
        self.assertIn("cycle_coverage", results[0].unavailable)
        self.assertNotIn("right_side_fallback", results[0].unavailable)
        self.assertTrue(results[0].evidence["right_side_fallback"])


    def test_end_to_end_auto_recognition_and_counting_can_use_right(self):
        classifier = Mock(predict_scored=Mock(
            return_value=Prediction("Squat", {"Squat": .95}, .95, .7)))
        settings = dict(config("pose"), ema_alpha=1.0)
        session = Session(classifier, settings, config("display"))
        left_only = Session(Mock(predict_scored=Mock(
            return_value=Prediction("Squat", {"Squat": .95}, .95, .7))),
            settings, config("display"), allow_fallback=False)
        sequence = (165, 165, 165, 110, 140, 165)

        def counting_angles(pose, aspect, visibility, *, side="LEFT"):
            angle = sequence[round(pose.seconds * 10) - 1]
            return AngleFrame(pose.seconds, Angles(None, None, None,
                angle if side == "RIGHT" else None, None))

        with patch("exercise_analysis.session.motion_angles", side_effect=counting_angles):
            for i, _ in enumerate(sequence, 1):
                source = person({"LEFT_KNEE": Landmark(.49, .72, .1)})
                pose = PoseFrame(i / 10, source.landmarks)
                state = session.step(pose, 1)
                baseline = left_only.step(pose, 1)
        self.assertTrue(state.input_quality.fallback_used)
        self.assertEqual(state.input_quality.source_for["Knee"], "RIGHT")
        self.assertEqual(state.decision.active, "Squat")
        self.assertEqual(state.completed, 1)
        self.assertEqual(state.count.side, "RIGHT")
        self.assertIsNotNone(state.count.event)
        self.assertEqual(state.quality["UNASSESSABLE"], 1)
        self.assertEqual(baseline.decision.active, "Unknown")
        self.assertEqual(baseline.completed, 0)
        left_only.classifier.predict_scored.assert_not_called()
        self.assertEqual(classifier.predict_scored.call_count, len(sequence))


def extract_side_right(pose):
    from exercise_analysis.features.joint_angles import extract_side
    return extract_side(pose, .5, "RIGHT")


if __name__ == "__main__":
    unittest.main()
