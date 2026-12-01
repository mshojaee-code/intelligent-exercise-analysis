"""Webcam-demo grading is more tolerant, but must not become all-GOOD.

The strict configuration remains available unchanged. These tests exercise
the *scoring policy* only, not the recognition or repetition thresholds.
"""
import unittest

from exercise_analysis.confidence.recognition import Decision
from exercise_analysis.counting.cycles import CompletedCycle, SessionCounter
from exercise_analysis.form.assessment import FormAssessor, Metric, RULES
from exercise_analysis.pose import Landmark
from exercise_analysis.session import Session, config
from test_counting import frame


class DemoProfileTests(unittest.TestCase):
    def setUp(self):
        self.strict = FormAssessor(config("form"), .5)
        self.demo = FormAssessor(config("form_demo"), .5)

    def test_all_five_exercises_have_explicit_moderate_tolerance(self):
        examples = (
            ("Squat", "squat_thigh_deg", 17),
            ("Push-up", "push_alignment_deg", 162),
            ("Pull-up", "pull_max_swing_torsos", .58),
            ("Jumping Jack", "jack_open_hip_widths", 1.9),
            ("Russian Twist", "twist_right_rotation_deg", 12),
        )
        for name, key, observed in examples:
            rule = next(rule for rule in RULES[name] if rule.key == key)
            with self.subTest(name=name):
                self.assertFalse(self.strict.passes(rule, observed))
                self.assertTrue(self.demo.passes(rule, observed))

    def test_clear_bad_movements_remain_bad_with_demo_tolerance(self):
        examples = (
            ("Squat", "squat_thigh_deg", 32),
            ("Push-up", "push_flex_deg", 145),
            ("Pull-up", "pull_max_swing_torsos", .9),
            ("Jumping Jack", "jack_open_hip_widths", 1.5),
            ("Russian Twist", "twist_right_rotation_deg", 4),
        )
        for name, key, observed in examples:
            rule = next(rule for rule in RULES[name] if rule.key == key)
            with self.subTest(name=name):
                self.assertFalse(self.demo.passes(rule, observed))

    @staticmethod
    def _assessor_with_metrics(form, *, clearance, knee=170):
        form.frames = form.valid = 10
        samples = {
            "push_flex_deg": 90,
            "push_extension_deg": 170,
            "push_alignment_deg": 175,
            "push_plank_knee_deg": knee,
            "push_knee_clearance_torsos": clearance,
        }
        for key, value in samples.items():
            form.metrics[key] = Metric(eligible=2, observed=2 if value is not None else 0,
                                       value=value)
        return form.verdict(CompletedCycle("Push-up", 1, 0., 1.))

    def test_missing_support_uses_straight_knee_and_body_as_independent_evidence(self):
        strict = self._assessor_with_metrics(self.strict, clearance=None)
        demo = self._assessor_with_metrics(self.demo, clearance=None)
        self.assertEqual(strict.status, "UNASSESSABLE")
        self.assertEqual(demo.status, "GOOD")
        self.assertIn("push_knee_clearance_torsos", demo.unavailable)
        self.assertTrue(demo.evidence["missing_knee_clearance_tolerated"])
        self.assertNotIn("push_knee_clearance_torsos", demo.satisfied)

    def test_measured_knee_clearance_violation_still_bad(self):
        demo = self._assessor_with_metrics(self.demo, clearance=.01)
        self.assertEqual(demo.status, "BAD")
        self.assertIn("push_knee_clearance_torsos", demo.failed)
        self.assertFalse(demo.evidence["missing_knee_clearance_tolerated"])

    def test_no_knee_or_body_alignment_evidence_means_unassessable_not_good(self):
        demo = self._assessor_with_metrics(self.demo, clearance=None, knee=None)
        self.assertEqual(demo.status, "UNASSESSABLE")
        self.assertIn("push_plank_knee_deg", demo.unavailable)

    def test_real_counter_and_form_differ_only_in_quality_not_reps(self):
        results = []
        for profile in ("strict", "demo"):
            counter = SessionCounter(config("counting"), .5)
            form = FormAssessor(config("form_demo" if profile == "demo" else "form"), .5)
            assessment = None
            for i, angle in enumerate((170, 140, 90, 90, 140, 170), 1):
                t = i / 20
                pose, smooth = frame("Push-up", angle, t)
                pose.landmarks["LEFT_FOOT_INDEX"] = Landmark(.93, .75, .1)
                state = counter.update(Decision("Push-up", "Manual", "", True),
                                       pose, smooth, 1)
                assessment = form.update(state, pose, smooth, 1) or assessment
            self.assertEqual(counter.totals["Push-up"], 1)
            self.assertIsNotNone(assessment)
            results.append(assessment.status)
        self.assertEqual(results, ["UNASSESSABLE", "GOOD"])

    def test_main_session_defaults_to_demo_and_strict_is_selectable(self):
        session = Session(None, config("pose"), config("display"))
        self.assertEqual(session.form_profile, "demo")
        self.assertEqual(session.assessor.cfg["push_alignment_deg"], 158)
        strict_session = Session(None, config("pose"), config("display"),
                                 form_profile="strict")
        self.assertEqual(strict_session.assessor.cfg["push_alignment_deg"], 165)
        with self.assertRaises(ValueError):
            Session(None, config("pose"), config("display"), form_profile="easy")

    def test_low_confidence_or_short_cycle_cannot_be_scored_good(self):
        form = FormAssessor(config("form_demo"), .5)
        for rule in RULES["Push-up"]:
            form.metrics[rule.key] = Metric(eligible=2, observed=2, value=180)
        form.frames = 4
        form.valid = 3
        verdict = form.verdict(CompletedCycle("Push-up", 1, 0, .3))
        self.assertEqual(verdict.status, "UNASSESSABLE")
        self.assertIn("cycle_coverage", verdict.unavailable)


if __name__ == "__main__":
    unittest.main()
