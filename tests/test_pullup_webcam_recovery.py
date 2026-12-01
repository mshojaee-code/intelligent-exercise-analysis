"""Frontal/side-view pull-up scoring, detection and counting regressions.

No rendered landmarks are fabricated by the production implementation.
Synthetic pose coordinates here emulate a visible front/side pull-up to
test geometric gates; real video accuracy is a separate manual evaluation.
"""
from dataclasses import replace
import unittest

from exercise_analysis.classification.prediction import Prediction
from exercise_analysis.confidence.auto_tracking import condition_on_geometry
from exercise_analysis.confidence.recognition import Decision
from exercise_analysis.counting.cycles import SessionCounter, measurement
from exercise_analysis.features.joint_angles import AngleFrame, Angles
from exercise_analysis.form.assessment import FormAssessor
from exercise_analysis.pose import Landmark
from exercise_analysis.session import config
from test_counting import frame


def exercise_pose(t, angle, *, upper=False, face=True, frontal=True, hip_shift=0):
    pose, smooth = frame("Pull-up", angle, t)
    p = pose.landmarks
    p["LEFT_SHOULDER"] = Landmark(.43, .32, 1)
    p["RIGHT_SHOULDER"] = Landmark(.57 if frontal else .45, .32, 1)
    p["LEFT_HIP"] = Landmark(.47 + hip_shift, .55, 1)
    p["RIGHT_HIP"] = Landmark(.53 + hip_shift if frontal else .49 + hip_shift, .55, 1)
    p["LEFT_WRIST"] = Landmark(.35, .20, 1)
    p["RIGHT_WRIST"] = Landmark(.65 if frontal else .40, .20, 1)
    p["LEFT_ELBOW"] = Landmark(.39, .26, 1)
    p["RIGHT_ELBOW"] = Landmark(.61 if frontal else .42, .26, 1)
    if face:
        p["NOSE"] = Landmark(.50, .17 if upper else .37, 1)
    return pose, smooth


class PullupDemoRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.counter = SessionCounter(config("counting"), .5)

    def test_frontal_near_shoulder_wrist_allowed_but_really_low_grip_rejected(self):
        pose, angle = exercise_pose(.1, 150)
        p = pose.landmarks
        p["LEFT_WRIST"] = Landmark(.35, .343, 1)
        value, warning = measurement("Pull-up", pose, angle.angles,
                                     config("counting"), .5, 1, side="LEFT")
        self.assertIsNotNone(value, warning)
        p["LEFT_WRIST"] = Landmark(.35, .49, 1)
        p["RIGHT_WRIST"] = Landmark(.65, .49, 1)
        value, warning = measurement("Pull-up", pose, angle.angles,
                                     config("counting"), .5, 1, side="LEFT")
        self.assertIsNone(value)
        self.assertEqual(warning, "Need visible overhead grip")

    def test_frontal_hip_width_passes_only_pullup_view_gate(self):
        pose, a = exercise_pose(.1, 165, frontal=True)
        pose.landmarks["RIGHT_HIP"] = Landmark(.70, .55, 1)
        pull, pull_warning = measurement("Pull-up", pose, a.angles,
                                          config("counting"), .5, 1)
        squat, squat_warning = measurement("Squat", pose, a.angles,
                                            config("counting"), .5, 1)
        self.assertIsNotNone(pull, pull_warning)
        self.assertIsNone(squat)
        self.assertEqual(squat_warning, "Use a side view")

    def test_unmistakable_overhead_suspension_is_not_squat(self):
        pose, _ = exercise_pose(.1, 165, frontal=True)
        a = AngleFrame(.1, Angles(None, 165, None, 170, None))
        raw = Prediction("Squat", {
            "Squat": .65, "Push-up": .02, "Pull-up": .31,
            "Jumping Jack": .01, "Russian Twist": .01}, .65, .34)
        conditioned = condition_on_geometry(raw, pose, a, a, 1, .5,
                                             config("counting"))
        self.assertNotIn("Squat", conditioned.compatible)
        self.assertIn("Pull-up", conditioned.compatible)
        self.assertEqual(conditioned.prediction.exercise, "Pull-up")
        self.assertEqual(raw.exercise, "Squat")

    def test_full_front_pullup_demo_quality_without_face_model_or_bar(self):
        quality = FormAssessor(config("form_demo"), .5)
        result = None
        for i, angle in enumerate((165, 135, 80, 80, 135, 165), 1):
            t = i / 20
            pose, a = exercise_pose(t, angle, upper=(angle==80), frontal=True)
            count = self.counter.update(Decision("Pull-up", "Manual", "", True),
                                        pose, a, 1)
            result = quality.update(count, pose, a, 1) or result
        self.assertEqual(self.counter.totals["Pull-up"], 1)
        self.assertIsNotNone(result)
        self.assertEqual(result.status, "GOOD")
        self.assertEqual(result.evidence["pull_height_source"], "nose_vs_wrist_proxy")
        self.assertIn("proxy", result.feedback.lower())
        self.assertIn("does not verify chin", result.limitation)

    def test_strict_no_bar_and_demo_missing_nose_do_not_claim_good(self):
        for strict, face in ((True, True), (False, False)):
            with self.subTest(strict=strict, face=face):
                counter = SessionCounter(config("counting"), .5)
                assessor = FormAssessor(config("form" if strict else "form_demo"), .5)
                for i, angle in enumerate((165, 135, 80, 80, 135, 165), 1):
                    t = i / 20
                    pose, a = exercise_pose(t, angle, upper=angle == 80, face=face)
                    state = counter.update(Decision("Pull-up","Manual","",True),pose,a,1)
                    result = assessor.update(state,pose,a,1)
                self.assertEqual(counter.totals["Pull-up"], 1)
                self.assertEqual(result.status, "UNASSESSABLE")
                self.assertIn("chin_over_bar", result.unavailable)

    def test_proxy_still_rejects_repeated_sustained_swing(self):
        assessor = FormAssessor(config("form_demo"), .5)
        trace = (165, 135, 80, 80, 135, 165)
        for i, angle in enumerate(trace, 1):
            t = i / 20
            pose, a = exercise_pose(t, angle, upper=angle == 80,
                                    hip_shift=.38 if angle == 80 else 0.)
            state = self.counter.update(Decision("Pull-up","Manual","",True),pose,a,1)
            result = assessor.update(state,pose,a,1)
        self.assertEqual(self.counter.totals["Pull-up"],1)
        self.assertEqual(result.status,"BAD")
        self.assertIn("pull_max_swing_torsos", result.failed)

    def test_returning_to_hang_can_be_confirmed_by_other_real_elbow(self):
        states=[]
        movements=((165,165),(130,125),(90,90),(135,135),
                   (140,155),(140,160),(140,165))
        for i, (primary, opposite) in enumerate(movements, 1):
            t=i*.05
            pose, _ = exercise_pose(t, primary)
            right = AngleFrame(t, Angles(None,primary,None,None,None))
            left = AngleFrame(t, Angles(None,opposite,None,None,None))
            states.append(self.counter.update(
                Decision("Pull-up","Manual","",True),pose,right,1,side="RIGHT",
                alternate=left))
        self.assertEqual([x.event.number for x in states if x.event], [1])
        self.assertEqual(states[-1].completion_side,"LEFT")
        self.assertEqual(states[-1].phase,"Hanging")
        for i in range(8,12):
            t=i*.05
            pose,_=exercise_pose(t,140)
            x=self.counter.update(Decision("Pull-up","Manual","",True),pose,
                AngleFrame(t,Angles(None,140,None,None,None)),1,side="RIGHT",
                alternate=AngleFrame(t,Angles(None,165,None,None,None)))
            self.assertIsNone(x.event)
        self.assertEqual(self.counter.totals["Pull-up"],1)

    def test_alternate_arm_never_counts_incomplete_pullups(self):
        trace=((165,165),(130,125),(90,90),(115,170),(116,170),(115,170))
        for i,(primary,opposite) in enumerate(trace,1):
            t=i*.05
            pose,_=exercise_pose(t,primary)
            x=self.counter.update(Decision("Pull-up","Manual","",True),pose,
                AngleFrame(t,Angles(None,primary,None,None,None)),1,side="RIGHT",
                alternate=AngleFrame(t,Angles(None,opposite,None,None,None)))
        self.assertEqual(x.phase,"Upper")
        self.assertEqual(self.counter.totals["Pull-up"],0)


if __name__=="__main__":
    unittest.main()
