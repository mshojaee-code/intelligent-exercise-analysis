# Runtime and training architecture

The pose verification loop runs with `python -m exercise_analysis.ui.pose_demo`. Capture yields numbered BGR frames with elapsed seconds. The MediaPipe adapter emits a PoseFrame keyed by anatomical landmark name. Feature extraction returns a timestamped AngleFrame with named tuple fields in schema order and None for invalid angles. AngleEMA produces a separate frame with the same layout. Create a new tracker and smoother for each source. The application entry point `run.py` opens one source, estimator and local classifier. A fresh `Session` owns temporal state and consumes pose timestamps. Process one participant and one ordered frame stream per session.

| Component | Input → output and ownership |
| --- | --- |
| capture | Webcam index or file path → BGR frame with sequence number and elapsed seconds. Use monotonic capture time for live input and media time for files. Close the source on EOF, quit or error. |
| pose | Frame → timestamped named MediaPipe landmarks with coordinates, coordinate convention and visibility, or missing pose. Convert color once inside the adapter. |
| features | Pose + verified schema → ordered named angles with units and per-feature validity. Mask absent or occluded joints and degenerate vectors. The schema specifies landmark triples, side, coordinate system and any aspect-ratio correction. |
| preprocessing | Angle frame → filtered frame with the same order and validity mask. Apply EMA to valid angles, initialize from the first valid sample and reset stale history after a configured gap. Keep raw and filtered semantics explicit in model metadata. |
| classification | Ordered window of timestamped feature frames + model bundle → optional class prediction and comparable confidence score. Classical adapters consume the newest eligible frame. A future TCN can consume the window. Verify schema ID, order and preprocessing at load time. |
| confidence | Recent predictions + validity + operator mode → active exercise or Unknown, mode and reason. Admit sufficiently confident votes, require a minimum number and winning share, and abstain on ties. Bound the window and expire stale votes. Manual mode supplies the label while counting still requires valid observations. |
| counting | Active exercise + filtered angles and any required landmark geometry → phase, normalized progress and a one-shot completed-rep event. One FSM per exercise owns cycle state. |
| form | Exercise, phase, pose, valid angles → prioritized text cues. Each rule declares required landmarks, phase, compatible view and configured limits. |
| ui | Frame, pose and session snapshot → rendered HUD and operator commands (auto, manual, quit). Keep scoring and count updates in the session loop. |
| reporting | Session timestamps, active labels and completed-rep events → per-exercise totals. Write one CSV row per exercise with the session ID, active seconds, completed cycles and three quality counts. Exclude Unknown intervals from exercise duration. |

## State boundaries

On exercise or source change, clear partial cycles. Reset prediction history on source or mode switches. Hold progress during short visibility gaps and invalidate an unfinished cycle after a configured timeout. Ignore missing angles for transitions. Returning after prolonged loss requires observing the start posture again. Keep cumulative session totals separate from transient state.

Squats, push-ups and pull-ups each require a start posture, excursion past the exercise-specific flexion threshold and a return across a distinct threshold. A jack requires closed, open and closed arm/leg geometry. For the demo, define one twist repetition as center → one side → opposite side → center, accepting either starting side. Preview these conventions with the demonstrator during calibration.

## Training boundary and reproducibility

The offline training path reads a local dataset through its verified schema and shares feature ordering and preprocessing contracts with inference. Apply EMA to training sequences only when valid chronological grouping exists. If rows lack temporal context, evaluate recognition on matching raw features and reserve EMA for counting and form. Keep transformations and confidence calibration inside the training split. Compare all three models using identical partitions. If subject or session identifiers are absent, document potential leakage and limit the evaluation claim.

Ship model metadata with feature schema version, preprocessing mode, label order, score interpretation, library versions and hashes. Keep algorithm settings in versioned config files, including EMA, visibility, voting, phase thresholds and form tolerances. Introduce values with their implementation and calibration evidence. Keep training tools outside the offline runtime path.

## Recognition controls

At startup the recognition demo loads the tracked bundle once, checks its SHA-256 against metadata, validates class mapping and schema, and constructs a fresh voter per source. The classifier accepts only RawAngleFrame. Its label-only predict method remains available. The predict_scored method returns a Prediction with canonical per-class scores from predict_proba, the highest-scoring exercise, its score, and its lead over the runner-up. Missing features yield an empty score map and missing input status. These scores are uncalibrated. A future sequence model can emit the same Prediction for the current timestamp.

Recognition.update consumes the timestamp, raw prediction and an optional upright-torso observation. Auto immediately returns Unknown for missing classifier input. The score (0.60), margin (0.25), three-vote minimum and 60% unique-majority gates control acquisition. Eligible frames cast one vote, retained for up to 1.2 seconds or 90 votes. During a weak or split observation a confirmed label can persist for up to 0.65 seconds after the last confident frame that agreed with its majority. Holds do not refresh that clock. An upright pose may retain a confirmed Squat while the current 1.2-second window still contains at least three confident Squat votes and the required majority. A competing label needs its own quorum and current matching evidence to replace a recent Squat. Sustained new votes can elect another exercise. A reliably vertical projected torso excludes Push-up votes using the counter's existing plank prerequisite. Manual selection bypasses voting and retains all joint and form checks. These durations are engineering choices evaluated on single-exercise regression clips. Transition performance on independent multi-exercise sequences remains unmeasured.

Recognition.select sets the operator's choice and clears history on changes. Each Decision exposes the active label, mode, reason and current feature validity independently. Future counting and form components must check the landmarks required by their own rules even when the operator supplies a label.

### Evidence for the initial score gates

Using only the 4,655 saved validation indices and the committed forest, the ungated maximum-score label was correct on 4,430 frames. With minimum score 0.60 and minimum margin 0.25, 4,405 frames passed (94.6% coverage), including 4,286 correct (97.3% of accepted frames). Raising the score threshold to 0.70 retained 4,227 frames, including 4,157 correct. The 0.60 setting preserves more coverage for the demo. These are selective frame-level results on known classes. The table lacks temporal grouping and examples labeled Unknown, so it cannot establish transition latency, out-of-distribution detection or calibrated probabilities.

## Repetition counting

One SessionCounter owns five independent movement state machines and a separate
map of completed totals. For each synchronized timestamp it takes the recognition
Decision, full PoseFrame, EMA AngleFrame and frame aspect ratio. The classifier
continues to consume raw angles. All counters begin in Find start.

The five Kaggle angles retain their image-normalized geometry and dedicated
display EMA. A separate `motion_angles` frame contains the aspect-corrected
left knee and elbow for a second EMA used by counting. Form assessment reads
those endpoint angles and computes its other measurements from the corrected
landmarks. No training or model metadata changes are necessary. The excursion
gates, minimum duration and prescribed camera views are defined in the
[fixed exercise protocols](fixed_exercise_protocols.md).

**Continuity.** A brief Unknown label, missing measurement or pending exercise
change freezes the phase and emits a warning. More than 0.65 s since the last
reliable observation invalidates the partial cycle, including across skipped
frames. During an in-progress automatic Squat, measurable squat geometry on
ambiguous frames can keep the frozen phase for at most 1.2 s from the last
accepted observation. A paused frame cannot complete a cycle or pass a form rule. An automatic change while tracking requires a continuous new label for
0.20 s. A mode change or manual exercise change immediately requires a fresh
start. Duplicate or out-of-order timestamps are rejected. The counter accepts a
manual label even when unrelated classifier features are missing, provided that
the joints needed by that exercise pass their own checks.

**Completion event.** CountState.event is populated once on the return to the
start posture after the required excursion. CompletedCycle carries exercise,
per-exercise ordinal, last observed start-posture time and completion time (both
in stream seconds). The assessor associates quality evidence from this interval with the
event and maintains separate totals. Synthetic sequences cover all five FSMs.
[Video results and validation limits](form_assessment.md#real-squat-clip)

## Phase-aware form assessment

FormAssessor consumes the counter's CountState, pose, EMA angles and frame
aspect ratio. It tracks bounded per-rule summaries for the current exercise and
cycle start. PoseFrame also carries visibility-filtered world landmarks and an
optional associated face-mesh chin height. Only form assessment consumes these
signals. Bar calibration belongs to one fixed source. Neutral twist heading,
seated ankle references and the rotation EMA belong to the current cycle.
CountState exposes the counter's existing start timestamp.
CompletedCycle triggers exactly one structured Assessment with independent
quality accounting. The closing posture can also seed the next cycle. The UI
renders feedback and serializes completed assessments. [Rule definitions,
coverage and validation](form_assessment.md)

## Offline application session

`run.py` owns capture, the CPU pose estimator and the optional OpenCV window.
For each frame, `Session.step(pose, aspect)` sends raw schema angles to the
classifier, sends the scored prediction to recognition, and supplies corrected EMA motion angles
and the active decision to the existing counter and assessor. The controller
pairs each completion event with its assessment and returns a snapshot. The HUD
renders this snapshot and the skeleton. Keyboard selection changes recognition
for the next frame. Session-wide totals survive exercise and mode changes.

`exercise_analysis/config/display.json` holds two durations in stream seconds.
Ordinary form cues stay on screen for at least 0.4 s within a continuous active
exercise. Warnings can interrupt immediately. After a completion, the last
assessment and score panel are highlighted for 2 s. The last exercise, status
and cue remain available while a new warning is shown. Both times affect
presentation only. The 1120 × 630 canvas uses a letterboxed camera view.

Headless runs use the same controller and CSV writer. The export checks the
counter and assessor totals independently for each exercise. A recoverable
interruption after processed frames attempts a partial summary. Capture and
estimator contexts close before the final export. [Timing and CSV contract](session_reporting.md)
