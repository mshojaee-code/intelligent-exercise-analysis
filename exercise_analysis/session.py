"""One ordered capture stream and its exercise session."""
from collections import Counter
from dataclasses import dataclass
from importlib.resources import files
import json
from uuid import uuid4

from exercise_analysis.classification.prediction import Prediction
from exercise_analysis.classification.input_quality import InputQuality, predict_if_ready
from exercise_analysis.confidence.recognition import Decision, Recognition
from exercise_analysis.confidence.auto_tracking import CycleAwareTracker, condition_on_geometry
from exercise_analysis.counting.cycles import CountState, SessionCounter, measurement, FLEXION
from exercise_analysis.features.joint_angles import Angles, extract
from exercise_analysis.form.assessment import Assessment, FormAssessor
from exercise_analysis.form.geometry import horizontal_torso, motion_angles, projected
from exercise_analysis.preprocessing.ema import AngleEMA
from exercise_analysis.reporting.summary import write_summary


def config(name):
    return json.loads(files("exercise_analysis").joinpath("config", name + ".json").read_text())


@dataclass(frozen=True)
class Snapshot:
    elapsed: float
    prediction: Prediction
    decision: Decision
    count: CountState
    angles: Angles
    completed: int
    quality: Counter
    feedback: str
    last: Assessment | None
    highlight: bool
    tracking: bool
    input_quality: InputQuality | None = None
    geometry_compatible: tuple[str, ...] = ()
    filtered_label: str | None = None
    filtered_score: float | None = None
    motion_left: Angles | None = None
    motion_right: Angles | None = None


class Session:
    def __init__(self, classifier, pose_settings, display_settings, *, bar_y=None, allow_fallback=True,
                 auto_v2=True, form_profile="demo"):
        if form_profile not in ("demo", "strict"):
            raise ValueError("Form profile must be 'demo' or 'strict'")
        self.form_profile = form_profile
        self.classifier = classifier
        self.allow_fallback = allow_fallback
        self.auto_v2 = auto_v2
        self.visibility = pose_settings["min_visibility"]
        self.ema = AngleEMA(pose_settings["ema_alpha"], pose_settings["ema_max_gap_seconds"])
        self.motion_ema = AngleEMA(pose_settings["ema_alpha"], pose_settings["ema_max_gap_seconds"])
        self.motion_ema_right = AngleEMA(pose_settings["ema_alpha"], pose_settings["ema_max_gap_seconds"])
        self.exercises = config("baseline")["exercises"]
        self.controls = Recognition(self.exercises, **config("recognition"))
        self.auto_tracker = CycleAwareTracker()
        counting = config("counting")
        self.counter = SessionCounter(counting, self.visibility)
        self.assessor = FormAssessor(config("form_demo" if form_profile == "demo" else "form"),
                                     self.visibility, bar_y=bar_y)
        self.durations = dict.fromkeys(self.exercises, 0.)
        self.session_id = uuid4().hex
        self.start = self.previous_time = self.previous_active = self.last = None
        self.frames = 0
        self.highlight_seconds = display_settings["assessment_highlight_seconds"]
        self.cue_hold_seconds = display_settings["cue_hold_seconds"]
        self.cue = self.cue_context = None
        self.cue_since = 0.
        self.report = None

    def step(self, pose, aspect):
        if self.report:
            raise ValueError("Session has ended")
        raw = extract(pose, self.visibility)
        self.ema.update(raw)
        rf_quality, prediction = predict_if_ready(self.classifier, pose, raw, self.visibility,
                                                  allow_fallback=self.allow_fallback)
        motion_left = self.motion_ema.update(motion_angles(pose, aspect, self.visibility))
        motion_right = self.motion_ema_right.update(
            motion_angles(pose, aspect, self.visibility, side="RIGHT"))
        supported = ()
        conditioned = prediction
        if self.auto_v2 and self.controls.manual is None and not prediction.missing_input:
            geom = condition_on_geometry(prediction, pose, motion_left, motion_right,
                                         aspect, self.visibility, self.counter.config)
            supported, conditioned = geom.compatible, geom.prediction
        upright = horizontal_torso(projected(pose, aspect, self.visibility)) is False
        proposed = self.controls.update(pose.seconds, conditioned, upright=upright)
        phase = (self.counter.machines[self.counter.active].phase
                 if self.counter.active else "Find start")
        decision = (self.auto_tracker.update(proposed, pose.seconds,
                                             compatible=supported, phase=phase)
                    if self.auto_v2 else proposed)
        side = "LEFT"
        if decision.active in FLEXION:
            feature = "Knee" if decision.active == "Squat" else "Elbow"
            if rf_quality.source_for.get(feature) == "RIGHT":
                side = "RIGHT"
            # During a repetition, favor the *same* measurement side even if
            # both sides become available. Crossing sides can fake a peak.
            if (self.counter.active == decision.active and
                    self.counter.measure_side in ("LEFT", "RIGHT") and
                    phase not in ("Find start", "Standing", "Extended", "Hanging")):
                old_side = self.counter.measure_side
                old_angles = motion_right if old_side == "RIGHT" else motion_left
                value, _ = measurement(decision.active, pose, old_angles.angles,
                                       self.counter.config, self.visibility, aspect,
                                       side=old_side)
                if value is not None or decision.active == "Pull-up":
                    # Never switch pull-up limbs halfway through a rep:
                    # briefly occluded elbows PAUSE rather than fusing two
                    # incompatible limb trajectories into a false cycle.
                    side = old_side
        if decision.active == "Pull-up" and phase in ("Find start", "Hanging"):
            # Select the actual visible elbow with a confirmed near-extended
            # hanging posture. RF LEFT preference is not a pose-quality vote.
            preferred = motion_right if side == "RIGHT" else motion_left
            selected, _ = measurement("Pull-up", pose, preferred.angles,
                                      self.counter.config, self.visibility, aspect,
                                      side=side)
            other_side = "LEFT" if side == "RIGHT" else "RIGHT"
            alternative = motion_left if side == "RIGHT" else motion_right
            other, _ = measurement("Pull-up", pose, alternative.angles,
                                    self.counter.config, self.visibility, aspect,
                                    side=other_side)
            if (other is not None and other >= self.counter.config["Pull-up"]["start_deg"]
                    and (selected is None or selected < self.counter.config["Pull-up"]["start_deg"])):
                side = other_side
        motion = motion_right if side == "RIGHT" else motion_left
        # The independently observed other elbow may validate the END of a
        # returning push-up/pull-up only after a real start and bottom.
        alternate = (motion_left if side == "RIGHT" else motion_right
                     ) if decision.active in ("Push-up", "Pull-up") else None
        count = self.counter.update(decision, pose, motion, aspect, side=side,
                                    alternate=alternate)
        result = self.assessor.update(count, pose, motion, aspect,
                                      motion_left=motion_left, motion_right=motion_right)
        if count.event != (result.cycle if result else None):
            raise ValueError("Incomplete session: cycle and quality events differ")
        if self.start is None:
            self.start = pose.seconds
        if self.previous_active in self.durations:
            self.durations[self.previous_active] += pose.seconds - self.previous_time
        self.previous_active, self.previous_time = decision.active, pose.seconds
        self.frames += 1
        self.last = result or self.last
        highlight = self.last is not None and pose.seconds - self.last.cycle.completed < self.highlight_seconds
        tracking = bool(pose.landmarks)
        warning = count.warning
        if not tracking:
            warning = "Tracking lost - step into view"
        elif decision.mode == "Auto" and not rf_quality.ready:
            warning = rf_quality.feedback
        elif decision.active == "Unknown":
            warning = decision.reason
        context = (decision.mode, decision.active)
        if warning or (highlight and self.last.cycle.exercise == decision.active):
            feedback = warning or self.last.feedback
            self.cue_context = None
        else:
            cue = self.assessor.feedback
            if context != self.cue_context or (
                cue != self.cue and pose.seconds - self.cue_since >= self.cue_hold_seconds
            ):
                self.cue, self.cue_since, self.cue_context = cue, pose.seconds, context
            feedback = self.cue
        quality = sum(self.assessor.totals.values(), Counter())
        return Snapshot(pose.seconds - self.start, prediction, decision, count, rf_quality.features.angles,
                        sum(self.counter.totals.values()), quality, feedback, self.last, highlight, tracking,
                        rf_quality, supported, conditioned.exercise, conditioned.top_score,
                        motion_left.angles, motion_right.angles)

    def finish(self, directory, partial=False):
        if self.report is None:
            self.report = write_summary(directory, self.session_id, self.durations, self.counter.totals,
                                        self.assessor.totals, partial)
        return self.report
