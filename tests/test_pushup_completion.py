"""Regression cases for alternate-elbow verification at the TOP of a push-up.

These tests use the real counter and assessor with known synthetic phases.
They specifically guard against counting the initial partial rise or any
single noisy elbow spike, and assert other movements are unchanged.
"""
import unittest

from exercise_analysis.confidence.recognition import Decision
from exercise_analysis.counting.cycles import SessionCounter
from exercise_analysis.features.joint_angles import AngleFrame, Angles
from exercise_analysis.form.assessment import FormAssessor
from exercise_analysis.pose import Landmark
from exercise_analysis.session import config
from test_counting import frame


def exercise_frame(exercise, timestamp, angle):
    pose, _ = frame(exercise, angle, timestamp)
    if exercise == "Push-up":
        # A properly projected side view with measured joints on both sides.
        for joint in ("SHOULDER", "ELBOW", "WRIST", "HIP", "KNEE", "ANKLE", "FOOT_INDEX"):
            primary = pose.landmarks.get("LEFT_" + joint)
            if primary is not None:
                pose.landmarks["RIGHT_" + joint] = Landmark(primary.x + .03, primary.y, 1.)
    return pose


def motion(t, elbow=None, knee=None):
    return AngleFrame(t, Angles(None, elbow, None, knee, None))


class AlternativeElbowCompletionTests(unittest.TestCase):
    def setUp(self):
        self.counter = SessionCounter(config("counting"), .5)
        self.form = FormAssessor(config("form"), .5)
        self.time = 0

    def step(self, right, left, *, name="Push-up", side="RIGHT", use_alternate=True):
        self.time += .05
        t = round(self.time, 3)
        pose = exercise_frame(name, t, right)
        original = motion(t, elbow=right, knee=right)
        other = motion(t, elbow=left, knee=left)
        state = self.counter.update(Decision(name, "Auto", "", True), pose, original, 1.,
                                    side=side, alternate=other if use_alternate else None)
        assessed = self.form.update(state, pose, original, 1.,
                                    motion_left=other, motion_right=original)
        return state, assessed

    def test_returning_right_arm_with_three_valid_left_top_frames_counts_once(self):
        trace = ((170, 170), (135, 120), (110, 110), (140, 140),
                 (142, 175), (141, 175), (140, 176))
        states = [self.step(*angles) for angles in trace]
        self.assertTrue(all(state.event is None for state, _ in states[:-1]))
        state, assessed = states[-1]
        self.assertEqual(self.counter.totals["Push-up"], 1)
        self.assertEqual(state.phase, "Extended")
        self.assertEqual(state.side, "RIGHT")
        self.assertEqual(state.completion_side, "LEFT")
        self.assertEqual(state.completion_angle, 176)
        self.assertIsNotNone(assessed)
        self.assertNotIn("push_extension_deg", assessed.failed)
        self.assertGreaterEqual(assessed.evidence["push_extension_deg"]["value"], 155)

    def test_repeated_noisy_primary_elbow_cannot_double_count(self):
        trace = ((170, 170), (135, 120), (110, 110), (140, 140),
                 (142, 175), (141, 175), (140, 176),
                 (142, 176), (142, 176), (140, 176),
                 (170, 176), (170, 176))
        states = [self.step(*angles)[0] for angles in trace]
        self.assertEqual(sum(state.event is not None for state in states), 1)
        self.assertEqual(self.counter.totals["Push-up"], 1)

    def test_one_or_two_opposite_frames_cannot_complete_a_rep(self):
        trace = ((170, 170), (135, 120), (110, 110), (140, 140),
                 (142, 176), (143, 176), (140, 120),
                 (142, 175), (142, 175), (142, 175))
        states = [self.step(*angles)[0] for angles in trace]
        self.assertEqual(sum(x.event is not None for x in states), 1)
        self.assertEqual(states[-1].completion_side, "LEFT")

    def test_partial_rise_at_start_and_no_depth_never_count(self):
        for right, left in ((110, 176), (140, 176), (140, 176), (140, 176),
                            (170, 176), (145, 176), (141, 176), (142, 176)):
            state, _ = self.step(right, left)
            self.assertIsNone(state.event)
        self.assertEqual(self.counter.totals["Push-up"], 0)

    def test_opposite_elbow_cannot_finish_if_primary_still_tightly_bent(self):
        for right, left in ((170, 170), (135, 110), (100, 110),
                            (140, 120), (100, 176), (100, 176), (100, 176)):
            state, _ = self.step(right, left)
            self.assertIsNone(state.event)
        self.assertEqual(state.phase, "Returning")

    def test_original_primary_completion_still_works_unchanged(self):
        for right, left in ((170, 170), (135, 110), (110, 110),
                            (140, 120), (160, 176), (170, 176), (170, 176)):
            state, _ = self.step(right, left)
        self.assertEqual(self.counter.totals["Push-up"], 1)
        self.assertEqual(state.completion_side, None)
        self.assertEqual(self.form.totals["Push-up"]["GOOD"] +
                         self.form.totals["Push-up"]["BAD"] +
                         self.form.totals["Push-up"]["UNASSESSABLE"], 1)

    def test_disabled_alt_keeps_previous_behavior(self):
        for right, left in ((170, 170), (135, 110), (110, 110),
                            (140, 120), (142, 176), (142, 176), (142, 176)):
            state, _ = self.step(right, left, use_alternate=False)
        self.assertEqual(state.phase, "Returning")
        self.assertEqual(self.counter.totals["Push-up"], 0)

    def test_session_auto_uses_alternate_elbow_without_changing_the_count_side(self):
        from unittest.mock import Mock, patch
        from exercise_analysis.classification.prediction import Prediction
        from exercise_analysis.pose import PoseFrame
        from exercise_analysis.session import Session

        prediction = Prediction("Push-up", {"Push-up": .93, "Squat": .02,
                              "Pull-up": .02, "Jumping Jack": .02,
                              "Russian Twist": .01}, .93, .91)
        session = Session(Mock(predict_scored=Mock(return_value=prediction)),
                          dict(config("pose"), ema_alpha=1.), config("display"))
        trace = ((170, 170), (170, 170), (170, 170), (170, 170),
                 (135, 120), (110, 110), (140, 140),
                 (142, 175), (141, 175), (140, 176))

        def extract_motion(pose, aspect, visibility, *, side="LEFT"):
            index = round(pose.seconds / .05) - 1
            right, left = trace[index]
            return motion(pose.seconds, elbow=left if side == "LEFT" else right)

        states = []
        with patch("exercise_analysis.session.motion_angles", side_effect=extract_motion):
            for i, (right, left) in enumerate(trace, 1):
                t = round(i * .05, 3)
                pose = exercise_frame("Push-up", t, right)
                pose.landmarks["NOSE"] = Landmark(.12, .48, 1.)
                if i < 8:
                    point = pose.landmarks["LEFT_ELBOW"]
                    pose.landmarks["LEFT_ELBOW"] = Landmark(point.x, point.y, .1)
                states.append(session.step(PoseFrame(t, pose.landmarks), 1.))
        last = states[-1]
        self.assertEqual(last.decision.active, "Push-up")
        self.assertEqual(last.count.side, "RIGHT")
        self.assertEqual(last.count.completion_side, "LEFT")
        self.assertEqual(last.completed, 1)
        self.assertEqual(sum(last.quality.values()), 1)
        self.assertTrue(all(x.completed == 0 for x in states[:-1]))

    def test_squat_unchanged_even_when_alternate_angle_provided(self):
        for degree in (170, 140, 110, 140, 170):
            state, _ = self.step(degree, 175, name="Squat", side="LEFT")
        self.assertEqual(state.exercise, "Squat")
        self.assertEqual(self.counter.totals["Squat"], 1)
        self.assertEqual(state.completion_side, "LEFT")

    def test_five_cycles_are_completed_at_actual_top_not_next_descent(self):
        for cycle in range(5):
            trace = ((170, 170), (135, 110), (110, 110), (140, 140),
                     (141, 176), (142, 175), (140, 176))
            for index, (right, left) in enumerate(trace):
                state, _ = self.step(right, left)
                if index == 6:
                    self.assertIsNotNone(state.event)
                    self.assertEqual(state.event.number, cycle + 1)
                else:
                    self.assertIsNone(state.event)
        self.assertEqual(self.counter.totals["Push-up"], 5)


if __name__ == "__main__":
    unittest.main()
