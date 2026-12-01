"""Real-trace-shaped twist regression: 113 of 284 frames lack the right wrist.

A hidden wrist is NEVER manufactured. Only a genuinely visible hand,
calibrated against prior measured bilateral frames, may continue an
in-progress Russian Twist cycle. Original 4 other exercise counters unchanged.
"""
from dataclasses import replace
import unittest

from exercise_analysis.classification.prediction import Prediction
from exercise_analysis.confidence.auto_tracking import condition_on_geometry
from exercise_analysis.confidence.recognition import Decision
from exercise_analysis.counting.cycles import SessionCounter, measurement
from exercise_analysis.form.assessment import FormAssessor
from exercise_analysis.pose import Landmark
from exercise_analysis.session import config
from test_russian_twist_oblique import oblique_pose


def exercise_step(counter, i, shift, *, hide=None, assessor=None, yaw=0):
    t = round(.04 * i, 3)
    pose, a = oblique_pose(t, shift, raised=True, yaw=yaw)
    if hide:
        for limb in hide:
            key=limb+"_WRIST"
            p=pose.landmarks[key]
            pose.landmarks[key] = Landmark(p.x, p.y, .01)
    count=counter.update(Decision("Russian Twist", "Manual", "", True), pose, a, 1)
    verdict=assessor.update(count, pose, a, 1) if assessor else None
    return count, verdict, pose


class TwistVisibilityRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.counter=SessionCounter(config("counting"),.5)

    def test_two_seconds_hidden_right_wrist_do_not_reset_real_twist(self):
        states=[]
        for i in range(1,111):
            if i < 16:
                shift=0.
            elif i < 28:
                shift=.44
            elif i < 36:
                shift=0.
            elif i < 82:
                shift=-.50
            else:
                shift=0.
            state,_,_=exercise_step(self.counter,i,shift,
                                   hide=("RIGHT",) if 39<=i<82 else None)
            states.append(state)
        completed=[s for s in states if s.event]
        self.assertEqual(len(completed),1)
        self.assertEqual(completed[0].event.exercise,"Russian Twist")
        self.assertEqual(self.counter.totals["Russian Twist"],1)
        self.assertTrue(any(x.twist_source=="single_left" for x in states[39:81]))
        self.assertTrue(all(not x.warning for x in states[39:81]))
        self.assertTrue(all(x.total<=1 for x in states))

    def test_single_wrist_without_prior_pair_is_not_enough(self):
        for i in range(1,22):
            state,_,_=exercise_step(self.counter,i,.6,hide=("RIGHT",))
        self.assertEqual(state.total,0)
        self.assertEqual(state.twist_source,"uncalibrated")
        self.assertIn("calibrate",state.warning)
        self.assertEqual(state.phase,"Find start")

    def test_both_wrists_hidden_yields_no_invented_motion(self):
        for i in range(1,5):
            exercise_step(self.counter,i,0.)
        state,_,_=exercise_step(self.counter,5,.8,hide=("LEFT","RIGHT"))
        self.assertEqual(state.twist_source,"unavailable")
        self.assertIsNone(state.twist_offset)
        self.assertIn("visible wrist",state.warning)

    def test_auto_geometry_keeps_twist_when_right_hand_is_behind_ball(self):
        pose,a=oblique_pose(.1,.4,raised=True)
        p=pose.landmarks["RIGHT_WRIST"]
        pose.landmarks["RIGHT_WRIST"]=Landmark(p.x,p.y,.1)
        raw=Prediction("Squat",{"Squat":.70,"Russian Twist":.12,
                                "Push-up":.07,"Pull-up":.06,
                                "Jumping Jack":.05},.70,.58)
        conditioned=condition_on_geometry(raw,pose,a,a,1,.5,config("counting"))
        self.assertIn("Russian Twist",conditioned.compatible)
        self.assertNotIn("Squat",conditioned.compatible)
        self.assertEqual(conditioned.prediction.exercise,"Russian Twist")
        self.assertEqual(raw.exercise,"Squat")

    def test_quality_marks_real_single_wrist_evidence_without_fake_pair(self):
        assessor=FormAssessor(config("form_demo"),.5)
        last=None
        used=False
        for i in range(1,111):
            if i<16:
                shift=0
            elif i<28:
                shift=.44
            elif i<36:
                shift=0
            elif i<82:
                shift=-.50
            else:
                shift=0
            yaw=35 if shift>0 else -35 if shift<0 else 0
            state,verdict,_=exercise_step(
                self.counter,i,shift,assessor=assessor,yaw=yaw,
                hide=("RIGHT",) if 39<=i<82 else None)
            used |= state.twist_source=="single_left"
            last=verdict or last
        self.assertTrue(used)
        self.assertIsNotNone(last)
        self.assertEqual(last.evidence["twist_hand_source"],
                         "calibrated_single_wrist_proxy")
        self.assertIn("hidden wrist was not observed", last.limitation)
        self.assertEqual(sum(assessor.totals["Russian Twist"].values()),1)

    def test_strict_quality_must_not_grade_hidden_hand_as_observed(self):
        assessor=FormAssessor(config("form"),.5)
        last=None
        for i in range(1,111):
            shift=0 if i<16 or i>=82 or 28<=i<36 else (.44 if i<28 else -.50)
            yaw=35 if shift>0 else -35 if shift<0 else 0
            _,verdict,_=exercise_step(
                self.counter,i,shift,assessor=assessor,yaw=yaw,
                hide=("RIGHT",) if 39<=i<82 else None)
            last=verdict or last
        self.assertIsNotNone(last)
        self.assertNotEqual(last.evidence["twist_hand_source"],
                            "calibrated_single_wrist_proxy")


if __name__=="__main__":
    unittest.main()
