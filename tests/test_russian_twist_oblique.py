"""Regression fixtures for Russian Twist at a slanted webcam angle.

Geometry-based classification refuses a bent-knee V-sit as Squat. Real
left/right wrists, shoulder and hip points drive count and quality;
nothing is inferred from filenames, color or a preselected video class.
"""
from dataclasses import replace
from math import hypot
import unittest

from exercise_analysis.classification.prediction import Prediction
from exercise_analysis.confidence.auto_tracking import (
    condition_on_geometry, seated_twist_geometry)
from exercise_analysis.confidence.recognition import Decision
from exercise_analysis.counting.cycles import SessionCounter, measurement
from exercise_analysis.features.joint_angles import AngleFrame, Angles
from exercise_analysis.form.assessment import FormAssessor
from exercise_analysis.pose import Landmark
from exercise_analysis.session import config
from test_counting import frame
from test_source_form import seated_world


def oblique_pose(t, shift=0., *, raised=False, yaw=0., feet_move=False):
    pose, angles = frame("Russian Twist", 0, t)
    p = pose.landmarks
    # In a three-quarter view the pelvis is narrow, while feet project
    # sideways in front of a stable seated torso.
    p["LEFT_HIP"] = Landmark(.46, .55, 1)
    p["RIGHT_HIP"] = Landmark(.49, .55, 1)
    p["LEFT_SHOULDER"] = Landmark(.47, .30, 1)
    p["RIGHT_SHOULDER"] = Landmark(.53, .30, 1)
    p["LEFT_KNEE"] = Landmark(.29, .60, 1)
    p["RIGHT_KNEE"] = Landmark(.32, .60, 1)
    p["LEFT_ANKLE"] = Landmark(.18 + (.1 if feet_move else 0), .69, 1)
    p["RIGHT_ANKLE"] = Landmark(.21 + (.1 if feet_move else 0), .69, 1)
    p["LEFT_FOOT_INDEX"] = Landmark(.14, .70, 1)
    p["RIGHT_FOOT_INDEX"] = Landmark(.17, .70, 1)
    torso = hypot(p["LEFT_HIP"].x - p["LEFT_SHOULDER"].x,
                  p["LEFT_HIP"].y - p["LEFT_SHOULDER"].y)
    center = (p["LEFT_SHOULDER"].x + p["RIGHT_SHOULDER"].x) / 2
    displacement = shift * max(p["RIGHT_HIP"].x - p["LEFT_HIP"].x, .72 * torso)
    p["LEFT_WRIST"] = Landmark(center + displacement - .015, .42, 1)
    p["RIGHT_WRIST"] = Landmark(center + displacement + .015, .42, 1)
    world = seated_world(yaw)
    if raised:
        for side in ("LEFT", "RIGHT"):
            key = side + "_ANKLE"
            x, _, z = world[key]
            world[key] = (x, -.15, z)
    return replace(pose, world=world), angles


class RussianTwistObliqueTests(unittest.TestCase):
    def test_seated_twist_vetoes_squat_despite_rf_squat_winning(self):
        pose, a = oblique_pose(.1)
        self.assertTrue(seated_twist_geometry(pose, 1, .5))
        raw = Prediction("Squat", {
            "Squat": .82, "Russian Twist": .04, "Push-up": .06,
            "Pull-up": .03, "Jumping Jack": .05}, .82, .76)
        conditioned = condition_on_geometry(raw, pose, a, a, 1, .5,
                                             config("counting"))
        self.assertNotIn("Squat", conditioned.compatible)
        self.assertIn("Russian Twist", conditioned.compatible)
        self.assertEqual(conditioned.prediction.exercise, "Russian Twist")
        self.assertEqual(raw.exercise, "Squat")

    def test_standing_squat_is_not_reclassified_as_twist(self):
        pose, a = frame("Squat", 170, .1)
        self.assertFalse(seated_twist_geometry(pose, 1, .5))
        raw = Prediction("Squat", {"Squat": .80, "Russian Twist": .08,
                                 "Push-up": .07, "Pull-up": .03,
                                 "Jumping Jack": .02}, .8, .72)
        result = condition_on_geometry(raw, pose, a, a, 1, .5,
                                        config("counting"))
        self.assertEqual(result.prediction.exercise, "Squat")
        self.assertNotIn("Russian Twist", result.compatible)

    def test_one_complete_side_to_side_seated_cycle_counts_not_two(self):
        counter = SessionCounter(config("counting"), .5)
        events = []
        for i, shift in enumerate((0, -.8, -.8, 0, .8, .8, 0, 0), 1):
            t=i*.05
            pose,a=oblique_pose(t,shift)
            count=counter.update(Decision("Russian Twist","Manual","",True),pose,a,1)
            events.append(count.event)
        self.assertEqual(sum(event is not None for event in events), 1)
        self.assertEqual(counter.totals["Russian Twist"], 1)
        self.assertEqual(events[6].number,1)
        self.assertEqual(count.phase,"Center")

    def test_one_direction_only_and_spaced_hands_do_not_count(self):
        counter = SessionCounter(config("counting"), .5)
        for i, shift in enumerate((0,.8,0,.8,0,.8,0), 1):
            t=i*.05
            pose,a=oblique_pose(t,shift)
            state=counter.update(Decision("Russian Twist","Manual","",True),pose,a,1)
            self.assertIsNone(state.event)
        self.assertEqual(counter.totals["Russian Twist"],0)
        pose,a=oblique_pose(.4, 0)
        pose.landmarks["RIGHT_WRIST"]=Landmark(.95,.90,1)
        value,warning=measurement("Russian Twist",pose,a.angles,
                                  config("counting"),.5,1)
        self.assertIsNone(value)
        self.assertIn("hands", warning.lower())

    def test_raised_feet_can_be_good_in_demo_but_strict_stays_strict(self):
        outcomes={}
        for profile in ("strict","demo"):
            counter=SessionCounter(config("counting"), .5)
            assessor=FormAssessor(config("form" if profile=="strict" else "form_demo"),.5)
            result=None
            for i,shift in enumerate((0,.85,.85,.85,0,-.85,-.85,-.85,0),1):
                t=i*.05
                pose,a=oblique_pose(t,shift,raised=True,
                                     yaw=35 if shift>0 else -35 if shift<0 else 0)
                count=counter.update(Decision("Russian Twist","Manual","",True),
                                     pose,a,1)
                result=assessor.update(count,pose,a,1) or result
            self.assertEqual(counter.totals["Russian Twist"],1)
            self.assertIsNotNone(result)
            outcomes[profile]=result
        self.assertEqual(outcomes["demo"].status,"GOOD")
        self.assertEqual(outcomes["strict"].status,"BAD")
        self.assertIn("seated_support",outcomes["strict"].failed)
        self.assertIn("seated_support",outcomes["demo"].satisfied)

    def test_explicit_2d_proxy_if_world_yaw_unavailable_not_faked(self):
        counter=SessionCounter(config("counting"),.5)
        assessor=FormAssessor(config("form_demo"),.5)
        result=None
        for i,shift in enumerate((0,.85,.85,.85,0,-.85,-.85,-.85,0),1):
            t=i*.05
            pose,a=oblique_pose(t,shift,raised=True,yaw=0)
            # World shoulder transverse span unavailable; retain all real
            # 3D body joints for the independent knee and lean requirements.
            for limb in ("LEFT","RIGHT"):
                _,y,_=pose.world[limb+"_SHOULDER"]
                pose.world[limb+"_SHOULDER"]=(0,y,.10)
            delta=.06 if shift>0 else -.06 if shift<0 else 0
            for key in ("LEFT_SHOULDER","RIGHT_SHOULDER",
                        "LEFT_WRIST","RIGHT_WRIST"):
                p=pose.landmarks[key]
                pose.landmarks[key]=Landmark(p.x+delta,p.y,1)
            state=counter.update(Decision("Russian Twist","Manual","",True),pose,a,1)
            result=assessor.update(state,pose,a,1) or result
        self.assertEqual(counter.totals["Russian Twist"],1)
        self.assertEqual(result.status,"GOOD")
        self.assertEqual(result.evidence["twist_rotation_source"],
                         "projected_shoulder_shift_proxy")
        self.assertIn("not spinal yaw", result.limitation)

    def test_arm_only_twist_fails_rotation_despite_completing_count(self):
        counter=SessionCounter(config("counting"),.5)
        assessor=FormAssessor(config("form_demo"),.5)
        for i,shift in enumerate((0,.85,.85,.85,0,-.85,-.85,-.85,0),1):
            t=i*.05
            pose,a=oblique_pose(t,shift,raised=True,yaw=0)
            count=counter.update(Decision("Russian Twist","Manual","",True),
                                 pose,a,1)
            result=assessor.update(count,pose,a,1)
        self.assertIsNotNone(result)
        self.assertEqual(result.status,"BAD")
        self.assertTrue({"twist_right_rotation_deg","twist_left_rotation_deg"}
                        & set(result.failed))


if __name__=="__main__":
    unittest.main()
