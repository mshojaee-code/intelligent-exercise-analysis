"""RIGHT-side form quality uses actual right landmarks, not a forced verdict.

The movement-count cycle stays the same; only its optional form evidence may
come from the other anatomically consistent side when the left is occluded.
"""
import unittest

from exercise_analysis.confidence.recognition import Decision
from exercise_analysis.counting.cycles import SessionCounter
from exercise_analysis.features.joint_angles import AngleFrame, Angles
from exercise_analysis.form.assessment import FormAssessor, form_side_points, preferred_form_side
from exercise_analysis.pose import Landmark
from exercise_analysis.session import config
from test_counting import frame


class FormSideFallbackTests(unittest.TestCase):
    def _squat(self, depth_y, *, counting_side="RIGHT"):
        counter = SessionCounter(config("counting"), .5)
        form = FormAssessor(config("form"), .5)
        final = None
        for i, knee_angle in enumerate((170, 145, 105, 100, 145, 170), 1):
            t = i / 20
            pose, _ = frame("Squat", knee_angle, t)
            knee_y = .72 if knee_angle >= 150 else depth_y
            pose.landmarks.update({
                "RIGHT_SHOULDER": Landmark(.51, .30, 1),
                "RIGHT_HIP": Landmark(.51, .55, 1),
                "RIGHT_KNEE": Landmark(.62, knee_y, 1),
                "RIGHT_ANKLE": Landmark(.62, .90, 1),
                "RIGHT_HEEL": Landmark(.62, .90, 1),
                "LEFT_KNEE": Landmark(.60, .70, .1),
            })
            smooth = AngleFrame(t, Angles(None, None, None, knee_angle, None))
            decision = Decision("Squat", "Manual", "Test", True)
            state = counter.update(decision, pose, smooth, 1., side=counting_side)
            final = form.update(state, pose, smooth, 1.,
                                motion_left=smooth, motion_right=smooth) or final
        return counter, form, final

    def test_right_visible_full_squat_good_is_not_unassessable(self):
        counter, assessor, result = self._squat(.55)
        self.assertIsNotNone(result)
        self.assertEqual(counter.totals["Squat"], 1)
        self.assertEqual(result.status, "GOOD")
        self.assertEqual(assessor.totals["Squat"], {"GOOD": 1})
        self.assertTrue(result.evidence["right_side_fallback"])
        self.assertEqual(result.evidence["measurement_side"], "RIGHT")
        self.assertIn("squat_thigh_deg", result.satisfied)
        self.assertNotIn("right_side_fallback", result.unavailable)

    def test_right_visible_shallow_squat_receives_bad_not_good(self):
        counter, assessor, result = self._squat(.63)
        self.assertEqual(counter.totals["Squat"], 1)
        self.assertEqual(result.status, "BAD")
        self.assertIn("squat_thigh_deg", result.failed)
        self.assertEqual(assessor.totals["Squat"], {"BAD": 1})
        self.assertTrue(result.evidence["right_side_fallback"])

    def _pushup(self, *, count_side="RIGHT", occlude="LEFT_ELBOW"):
        counter = SessionCounter(config("counting"), .5)
        form = FormAssessor(config("form"), .5)
        event = result = None
        for i, angle in enumerate((170, 140, 90, 90, 140, 170), 1):
            t = i / 20
            pose, smooth = frame("Push-up", angle, t)
            original = list(pose.landmarks.items())
            for name, point in original:
                if name.startswith("LEFT_"):
                    pose.landmarks["RIGHT_" + name[5:]] = Landmark(point.x + .03, point.y, 1.)
            # FULL right side remains observable even when one left point is not.
            point = pose.landmarks[occlude]
            pose.landmarks[occlude] = Landmark(point.x, point.y, .1)
            state = counter.update(Decision("Push-up", "Manual", "Test", True),
                                   pose, smooth, 1., side=count_side)
            event = state.event or event
            result = form.update(state, pose, smooth, 1.,
                                 motion_left=smooth, motion_right=smooth) or result
        return counter, form, event, result

    def test_right_counted_pushup_has_real_quality_verdict(self):
        counter, assessor, event, result = self._pushup()
        self.assertIsNotNone(event)
        self.assertEqual(result.status, "GOOD")
        self.assertTrue(result.evidence["right_side_fallback"])
        self.assertEqual(assessor.totals["Push-up"], {"GOOD": 1})

    def test_left_counting_with_missing_left_form_joint_uses_complete_right(self):
        counter, assessor, event, result = self._pushup(count_side="LEFT", occlude="LEFT_ANKLE")
        self.assertIsNotNone(event)
        self.assertEqual(counter.totals["Push-up"], 1)
        self.assertEqual(result.status, "GOOD")
        self.assertTrue(result.evidence["right_side_fallback"])
        self.assertEqual(result.evidence["measurement_side"], "RIGHT")

    def _pullup(self, bar=.25):
        counter = SessionCounter(config("counting"), .5)
        form = FormAssessor(config("form"), .5, bar_y=bar)
        result = None
        for i, angle in enumerate((165, 135, 80, 80, 135, 165), 1):
            t = i / 20
            pose, smooth = frame("Pull-up", angle, t)
            pose.landmarks.update({
                "RIGHT_SHOULDER": Landmark(.51, .30, 1),
                "RIGHT_HIP": Landmark(.51, .55, 1),
                "RIGHT_ELBOW": Landmark(.43, .20, 1),
                "RIGHT_WRIST": Landmark(.43, .10, 1),
                "LEFT_WRIST": Landmark(.40, .10, .1),
            })
            from dataclasses import replace
            pose = replace(pose, chin_y=.20 if angle == 80 else .36)
            state = counter.update(Decision("Pull-up", "Manual", "Test", True),
                                   pose, smooth, 1., side="RIGHT")
            result = form.update(state, pose, smooth, 1.,
                                 motion_left=smooth, motion_right=smooth) or result
        return counter, form, result

    def test_right_visible_pullup_good_with_calibrated_bar(self):
        counter, assessor, result = self._pullup()
        self.assertEqual(counter.totals["Pull-up"], 1)
        self.assertEqual(result.status, "GOOD")
        self.assertTrue(result.evidence["right_side_fallback"])
        self.assertIn("chin_over_bar", result.satisfied)
        self.assertEqual(assessor.totals["Pull-up"], {"GOOD": 1})

    def test_right_visible_pullup_without_bar_still_unassessable(self):
        counter, assessor, result = self._pullup(bar=None)
        self.assertEqual(counter.totals["Pull-up"], 1)
        self.assertEqual(result.status, "UNASSESSABLE")
        self.assertTrue(result.evidence["right_side_fallback"])
        self.assertIn("chin_over_bar", result.unavailable)

    def test_only_complete_opposite_side_is_used(self):
        points = {
            "LEFT_SHOULDER": (0, 0), "LEFT_HIP": (0, 1),
            "LEFT_ELBOW": (1, 0), "LEFT_WRIST": (1, 1),
            "RIGHT_SHOULDER": (2, 0), "RIGHT_HIP": (2, 1),
            "RIGHT_ELBOW": (3, 0), "RIGHT_WRIST": (3, 1),
            "RIGHT_KNEE": (2, 2), "RIGHT_ANKLE": (2, 3),
            "RIGHT_FOOT_INDEX": (2, 4)
        }
        self.assertEqual(preferred_form_side(points, "Push-up", "LEFT"), "RIGHT")
        self.assertEqual(form_side_points(points, "RIGHT")["LEFT_KNEE"], (2, 2))
        del points["RIGHT_FOOT_INDEX"]
        self.assertEqual(preferred_form_side(points, "Push-up", "LEFT"), "LEFT")
        with self.assertRaises(ValueError):
            form_side_points(points, "OTHER")


if __name__ == "__main__":
    unittest.main()
