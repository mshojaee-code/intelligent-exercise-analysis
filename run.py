"""Launch the offline exercise analysis dashboard from the repository root."""
import argparse
import csv
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from time import monotonic

import cv2

from exercise_analysis.capture.video import open_frames
from exercise_analysis.classification.bundle import Classifier
from exercise_analysis.confidence.auto_tracking import seated_twist_geometry
from exercise_analysis.counting.cycles import measurement
from exercise_analysis.pose.mediapipe_adapter import DEFAULT_FACE, PoseEstimator
from exercise_analysis.session import Session, config
from exercise_analysis.ui.dashboard import render


def run(source, model, bundle, output, manual=None, headless=False, *, on_frame=None, bar_y=None, face_model=DEFAULT_FACE, allow_fallback=True, trace_csv=None, auto_v2=True, form_profile="demo"):
    if not headless and sys.platform.startswith("linux") and not os.getenv("DISPLAY"):
        raise ValueError("Open the dashboard in a desktop session or use --headless")
    settings = config("pose")
    session = Session(Classifier.load(bundle), settings, config("display"), bar_y=bar_y,
                      allow_fallback=allow_fallback, auto_v2=auto_v2, form_profile=form_profile)
    session.controls.select(manual)
    help_open = False
    last_rf_issue = None
    title = "Exercise analysis"
    try:
        with ExitStack() as resources:
            frames = resources.enter_context(open_frames(source))
            writer = None
            if trace_csv is not None:
                trace_csv = Path(trace_csv)
                trace_csv.parent.mkdir(parents=True, exist_ok=True)
                output_file = resources.enter_context(trace_csv.open("w", newline="", encoding="utf-8"))
                keys = ("time", "rf_raw", "rf_score", "view_supported", "filtered_class",
                        "filtered_support", "decision", "decision_reason", "count_exercise",
                        "count_phase", "count_side", "knee", "elbow", "count_warning",
                        "total_cycles", "right_substitutions",
                        "motion_elbow_left", "motion_elbow_right",
                        "motion_elbow_selected", "completion_side", "completion_angle",
                        "cycle_exercise", "quality_result", "quality_failed",
                        "quality_unavailable", "quality_height_source",
                        "seated_twist_geometry", "twist_hand_offset",
                        "twist_measurement_warning", "twist_rotation_source",
                        "twist_count_source", "twist_form_hand_source")
                writer = csv.DictWriter(output_file, fieldnames=keys)
                writer.writeheader()
            estimator = resources.enter_context(PoseEstimator(model, settings["detection_confidence"],
                                                settings["presence_confidence"], settings["tracking_confidence"],
                                                face_model=face_model if bar_y is not None else None,
                                                face_radius_scale=settings.get("face_radius_ear_spans"), min_visibility=settings["min_visibility"]))
            if not headless:
                cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                resources.callback(cv2.destroyAllWindows)
                cv2.resizeWindow(title, 1120, 630)
            playback_start = None
            for frame in frames:
                pose = estimator.estimate(frame)
                height, width = frame.bgr.shape[:2]
                state = session.step(pose, width / height)
                issue = None
                if state.decision.mode == "Auto" and state.input_quality is not None:
                    if not state.input_quality.ready:
                        issue = state.input_quality.feedback
                    elif state.input_quality.fallback_used:
                        issue = "RIGHT backup for RF angles: " + ", ".join(state.input_quality.replaced_angles)
                if issue != last_rf_issue:
                    if issue:
                        print(f"[{state.elapsed:.2f}s] RF input status: {issue}")
                    elif last_rf_issue is not None:
                        print(f"[{state.elapsed:.2f}s] RF input restored to LEFT-only")
                    last_rf_issue = issue
                if writer is not None:
                    twist_offset, twist_warning = measurement(
                        "Russian Twist", pose, state.angles, session.counter.config,
                        session.visibility, width / height)
                    seated = seated_twist_geometry(
                        pose, width / height, session.visibility)
                    writer.writerow({
                        "time": f"{pose.seconds:.3f}",
                        "rf_raw": state.prediction.exercise or "Unknown",
                        "rf_score": ("" if state.prediction.top_score is None else
                                     f"{state.prediction.top_score:.3f}"),
                        "view_supported": "|".join(state.geometry_compatible),
                        "filtered_class": state.filtered_label or "Unknown",
                        "filtered_support": ("" if state.filtered_score is None else
                                             f"{state.filtered_score:.3f}"),
                        "decision": state.decision.active,
                        "decision_reason": state.decision.reason,
                        "count_exercise": state.count.exercise or "Unknown",
                        "count_phase": state.count.phase,
                        "count_side": state.count.side,
                        "knee": ("" if state.angles.Knee_Angle is None else
                                 f"{state.angles.Knee_Angle:.2f}"),
                        "elbow": ("" if state.angles.Elbow_Angle is None else
                                  f"{state.angles.Elbow_Angle:.2f}"),
                        "count_warning": state.count.warning,
                        "total_cycles": state.completed,
                        "right_substitutions": "|".join(state.input_quality.replaced_angles),
                        "motion_elbow_left": ("" if state.motion_left is None or
                                                state.motion_left.Elbow_Angle is None else
                                               f"{state.motion_left.Elbow_Angle:.2f}"),
                        "motion_elbow_right": ("" if state.motion_right is None or
                                                 state.motion_right.Elbow_Angle is None else
                                                f"{state.motion_right.Elbow_Angle:.2f}"),
                        "motion_elbow_selected": (
                            "" if state.count.exercise != "Push-up" else
                            ("" if (state.motion_right if state.count.side == "RIGHT"
                                    else state.motion_left) is None else
                             f"{(state.motion_right if state.count.side == 'RIGHT'
                                    else state.motion_left).Elbow_Angle:.2f}"
                             if (state.motion_right if state.count.side == "RIGHT"
                                 else state.motion_left).Elbow_Angle is not None else "")),
                        "completion_side": state.count.completion_side or "",
                        "completion_angle": ("" if state.count.completion_angle is None else
                                             f"{state.count.completion_angle:.2f}"),
                        "cycle_exercise": (state.count.event.exercise if state.count.event else ""),
                        "quality_result": (state.last.status if state.count.event and state.last else ""),
                        "quality_failed": ("|".join(state.last.failed)
                                           if state.count.event and state.last else ""),
                        "quality_unavailable": ("|".join(state.last.unavailable)
                                                if state.count.event and state.last else ""),
                        "quality_height_source": (
                            state.last.evidence.get("pull_height_source", "")
                            if state.count.event and state.last else ""),
                        "seated_twist_geometry": int(seated),
                        "twist_hand_offset": (
                            f"{state.count.twist_offset:.3f}" if state.count.exercise == "Russian Twist"
                            and state.count.twist_offset is not None else
                            f"{twist_offset:.3f}" if state.count.exercise != "Russian Twist"
                            and twist_offset is not None else ""),
                        "twist_measurement_warning": (
                            state.count.warning if state.count.exercise == "Russian Twist"
                            else twist_warning),
                        "twist_count_source": (
                            state.count.twist_source if state.count.exercise == "Russian Twist" else ""),
                        "twist_form_hand_source": (
                            state.last.evidence.get("twist_hand_source", "")
                            if state.count.event and state.last else ""),
                        "twist_rotation_source": (
                            state.last.evidence.get("twist_rotation_source", "")
                            if state.count.event and state.last else ""),
                    })
                if on_frame is not None:
                    on_frame(state)
                if headless:
                    continue
                dashboard = render(frame.bgr, pose, state, session.visibility,
                                   "Webcam" if isinstance(source, int) else "Video", help_open, bar_y=bar_y)
                cv2.imshow(title, dashboard)
                delay_ms = 1
                if not isinstance(source, int):
                    if playback_start is None:
                        playback_start = monotonic()
                    # Respect media time on faster machines. Poll promptly across timestamp gaps.
                    delay_ms = max(1, min(200, round(1000 * (playback_start + state.elapsed - monotonic()))))
                key = cv2.waitKey(delay_ms) & 0xff
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key in (ord("a"), ord("A")):
                    session.controls.select(None)
                elif ord("1") <= key <= ord("5"):
                    session.controls.select(session.exercises[key-ord("1")])
                elif key in (ord("h"), ord("H")):
                    help_open = not help_open
    except (KeyboardInterrupt, OSError, ValueError, RuntimeError, cv2.error) as error:
        if session.frames:
            try:
                path = session.finish(output, partial=True)
            except (OSError, ValueError) as export_error:
                raise RuntimeError(f"Session interrupted: {error}. Partial report failed: {export_error}") from error
            print(f"Interrupted session summary: {path}", file=sys.stderr)
        raise
    return session, session.finish(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--webcam", type=int, default=0, metavar="INDEX")
    inputs.add_argument("--video", type=Path)
    parser.add_argument("--manual", choices=config("baseline")["exercises"])
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--form-profile", choices=("demo", "strict"), default="demo",
                        help="Demo = webcam-friendly form thresholds (default); strict = original protocol")
    parser.add_argument("--left-only", action="store_true",
                        help="Disable RIGHT fallback for baseline A/B testing")
    parser.add_argument("--trace-csv", type=Path,
                        help="Export per-frame raw RF, geometry, stable class and count state")
    parser.add_argument("--legacy-auto", action="store_true",
                        help="Use former AUTO recognition/counting without geometry filtering or temporal hold")
    parser.add_argument("--output", type=Path, default=Path("sessions"))
    parser.add_argument("--model", type=Path, default=Path("models/pose_landmarker_lite.task"))
    parser.add_argument("--bundle", type=Path, default=Path("artifacts/kaggle-frame-v1"))
    parser.add_argument("--bar-y", type=float, help="Bar height divided by original image height, from the top")
    parser.add_argument("--face-model", type=Path, default=DEFAULT_FACE, help="Local optional face_landmarker.task")
    args = parser.parse_args()
    try:
        session, path = run(args.video if args.video is not None else args.webcam, args.model,
                            args.bundle, args.output, args.manual, args.headless, bar_y=args.bar_y,
                            face_model=args.face_model, allow_fallback=not args.left_only,
                            trace_csv=args.trace_csv, auto_v2=not args.legacy_auto,
                            form_profile=args.form_profile)
    except KeyboardInterrupt:
        parser.exit(130, "Session interrupted\n")
    except (OSError, ValueError, KeyError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Exercise analysis: {error}\n")
    print(f"{session.frames} frames | {sum(session.counter.totals.values())} cycles | Summary: {path}")


if __name__ == "__main__":
    main()
