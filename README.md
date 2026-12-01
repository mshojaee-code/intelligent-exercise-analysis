# intelligent-exercise-analysis
Real-time AI exercise recognition, repetition counting and form assessment using computer vision

For the university presentation, use the [Ubuntu/PyCharm demo guide and five local clips](docs/university_demo.md). [Measured before/after results and remaining limits](docs/final_evaluation.md)

## Run the offline application

Provision once on an Ubuntu CPU laptop with Python 3.12 and a desktop session.
From the repository root, install the pinned MediaPipe Tasks, OpenCV and NumPy
wheels, the classifier dependencies, and the versioned Google Pose Landmarker Lite asset.
The trained Random Forest ships in the repository.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-pose.txt -r requirements-ml.txt
mkdir -p models
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task -o models/pose_landmarker_lite.task
echo '59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a  models/pose_landmarker_lite.task' | sha256sum -c -
```

After setup, launch the full dashboard from the repository root. The default input is webcam 0.

```bash
python run.py
python run.py --video /path/to/exercise.mp4
python run.py --webcam 1
python run.py --video /path/to/squat.mp4 --manual Squat --headless --output sessions
```

Focus the window and press **H** for controls. **1–5** select Squat, Push-up,
Pull-up, Jumping Jack or Russian Twist. **A** restores automatic recognition.
**Q**, **Esc**, closing the window, or the end of a video finishes the session.
Keep the whole body in view. Use a side view for squats, push-ups and pull-ups,
and a front view for jacks and seated twists. When a required joint is
not reliably visible, the classifier may use a RIGHT-side backup if the
framing checks pass; otherwise it pauses and displays the problematic joints. Fix the framing and resume; prolonged tracking
gaps reset an incomplete repetition. This is a visibility and approximate
viewpoint check, not a guarantee that projected 2D angles are anatomically exact.

The large green number counts GOOD repetitions across the session. Total cycles
also includes BAD and UNASSESSABLE results. The form cues use provisional
demonstration thresholds. The timer and active durations follow the input
timestamps. Each run writes a five-row CSV in `sessions/` by default and prints
its path. Use `--output DIR` to change the directory, or `--headless` to process
without a window. The app reads the pose asset and classifier from disk and
requires no network at runtime. [CSV fields and example](docs/session_reporting.md)

### Automatic recognition: left angles, right-side occlusion backup and counting

The existing random forest was trained on five **LEFT** raw 2D angles
(shoulder, elbow, hip, knee and ankle). By default the extractor tries LEFT
first. When a left angle is unavailable, the program checks for reliable
**head-to-feet framing evidence**, verifies that no reported left joint has
left the frame, and calculates the **corresponding complete RIGHT-side angle**
from right-side joints. Only the unavailable LEFT features are substituted.
The forest is never called if any of the five feature slots remain missing.

**Framing is only a conservative proxy for possible occlusion**, not proof
that a hidden LEFT limb is actually present or that a RIGHT-side angle equals
its LEFT counterpart. Model quality can fall on asymmetric movement, especially
Russian Twists. We do not change the existing trained model or claim validated
accuracy from synthetic unit tests.

For Squat, Push-up and Pull-up, the counter can also use its own RIGHT-side
knee/elbow angle and right-side body geometry, with a separate EMA. When the
counting side changes mid-repetition, the unfinished cycle resets rather than
risking a false repetition. Jumping Jack and Russian Twist still **require both
sides simultaneously** to measure foot span or hand travel. Backing up RF
features alone cannot restore those missing bilateral counting measurements.
Completed cycle totals are preserved.

The dashboard reports the exact angles substituted from the RIGHT, the
exercise decision, counting warnings, and the total completed cycles.
For Squat, Push-up and Pull-up, form evaluation now also uses the chosen
reliable anatomical side: real RIGHT landmarks can replace obscured LEFT ones.
This enables genuine GOOD/BAD results on right-counted cycles, using the same
lightweight demo rules and independent coverage checks. If either side is not
measurable enough, the result stays UNASSESSABLE; no joints are fabricated.
Jumping Jack and Russian Twist still require their genuinely bilateral
measurements for both counting and form.

**Compare the same recorded clip using both modes**, with automatic
recognition (do not pass `--manual`):

```bash
python run.py --video /path/to/squat.mp4 --headless --output sessions/with_backup
python run.py --video /path/to/squat.mp4 --left-only --headless --output sessions/left_only
python run.py --video /path/to/squat.mp4
```

The `--left-only` switch disables all right-side substitutions and provides
an unchanged left-only comparison. Use the two session CSVs and console
messages to compare counted cycles and how often the RF feature vector was
blocked. For a live preview, omit `--headless`. A full local-video evaluation
with known exercise labels and counted repetitions remains necessary before
calling the fallback an accuracy improvement.

### Russian Twist: three-quarter webcam recognition, count and demo quality

A real 11.36-second, 3840×2160, 25 FPS exercise clip showed a seated athlete
rotating a medicine ball with feet raised. The prior application reported
`Squat` for all 11.24 tracked seconds and zero repetitions, even while the
raw RF classified several frames as Russian Twist. This was a **pipeline
problem**: the squat pose remained eligible, while an oblique twist with
closely projected hips and hands spread around a ball failed the old narrow
front-view/hand-spacing prerequisites.

The new Russian Twist pipeline:

- The geometry-conditioned AUTO classifier now looks for a *real measured*
  bent knee, knee near hip height and a foot extending in front of the hip
  (in either leg). When verified, a seated V-sit is not a valid ordinary
  Squat. Russian Twist can receive geometry-conditioned votes with lower
  **positive** RF probability than other classes. The original Random
  Forest, probabilities and its weights are not changed. Without reliable
  seated geometry or real wrist/hip/shoulder points, no twist is fabricated.
- A three-quarter view requires both real hips and shoulders and at least
  one genuinely visible wrist. Counting prefers the measured two-wrist
  midpoint. When a medicine ball hides one wrist, it may follow a measured
  SINGLE wrist relative to the body **only after calibrating that wrist
  against valid two-wrist frames**, with a robust recent correction. No
  hidden wrist coordinate is manufactured. Without initial/recent calibration
  or a visible wrist, counting PAUSES. This prevents the previous 113
  right-wrist warnings (out of 284 frames) from automatically destroying
  an entire 2-second cycle in the same-camera demo.
  A torso-based scale (0.57 vs 0.72) corrects the compressed 3/4-view
  motion. The side threshold (0.32) is distinct from center (0.27).
  One count still needs a genuine sequential
  **center → first side → opposite side → center**; a one-sided twitch
  cannot count. If both wrists are visible but too far apart, counting pauses.
- The demo quality scorer uses that *same* geometry and permits a controlled
  feet-raised V-sit (provided knees are bent and feet remain reasonably
  stable). It still evaluates actual bilateral torso rotation, hand reach
  to both sides, an observable start/return center and adequate frame
  coverage. Arm-only movement can still earn BAD.
- When 3D world rotation is unobservable, the demo scorer may use **measured
  2D lateral shoulder displacement** as an explicitly flagged, limited
  proxy. That is NOT actual spinal rotation. Strict form scoring retains
  the earlier world-landmark requirements and seated-leg protocol.
- `--trace-csv` now records `seated_twist_geometry`,
  actual **counting** `twist_hand_offset`, `twist_count_source`
  (`both`, `single_left`, `single_right`, `uncalibrated`),
  `twist_measurement_warning`, `twist_rotation_source` and
  `twist_form_hand_source`, alongside existing count/form results.
  For GOOD/BAD, the default demo profile accepts calibrated single-wrist
  reach when the other hand is hidden, but separately marks the lower
  evidence standard in the assessment limitations. The strict form profile
  still cannot certify a missing wrist.

Run the same video in AUTO and MANUAL to separate recognition failures
from count/form failures:

```bash
git pull origin main
python run.py --video recordings/demo/russian_twist.mp4
python run.py --video recordings/demo/russian_twist.mp4 --headless --trace-csv sessions/twist_auto_after.csv
python run.py --video recordings/demo/russian_twist.mp4 --manual "Russian Twist" --headless --trace-csv sessions/twist_manual_after.csv
```

As with the other movements, CI checks synthetic geometry and state
transitions, **not real MediaPipe accuracy on this uploaded clip**.
Counts and GOOD/BAD results must be compared to the person actually moving
in the recording and then, separately, on the professor's live webcam.
Avoid tuning the rules to force a preselected count or make every repetition
GOOD.

### Pull-up frontal/side recovery: counting and demo form scoring

The classroom clip `pull_up.mp4` contains front-view and side-view segments,
cross-fades, and cuts. Before this change AUTO recognized Pull-up intermittently
but counted only three Pull-ups as UNASSESSABLE and one false Squat. The following
changes address **distinct** failure causes, without retraining the Random
Forest or modifying any of the other four exercise counters.

- **Recognition:** an upright participant with overhead wrists and nearly
  straight legs is no longer treated as a normal squat in AUTO. The existing
  pull-up geometry vote no longer conflicts with the counter's grip rule.
- **Counting:** a wrist very slightly below the detected shoulder is permitted
  on Pull-up only (0.12 torso), and a *real, measured* opposite wrist may
  corroborate grip. The chosen elbow still needs a complete shoulder/elbow/wrist
  measurement. While pulling, the counting side stays fixed through brief
  occlusions, without splicing opposite limbs together. After a counted
  descent/peak and return, three consecutive verified opposite-elbow extension
  frames may confirm finishing at the hang, exactly as with the Push-up fix.
  An alternate arm cannot start or produce an otherwise missing peak.
- **Form:** the default `demo` profile accepts both frontal and side-on
  views for Pull-ups. Without a calibrated bar or FaceLandmarker, it may
  optionally grade using **actual POSE nose vs. grip wrist heights**. That is
  an approximate *face-above-hands* classroom proxy, **not an anatomical
  measurement of chin-over-bar**. It needs a visible nose, wrist(s), genuine
  upper frames and two observable hanging endpoints. If these cannot be
  established, the result must remain UNASSESSABLE. When using the proxy, the
  limitation/feedback and assessment evidence explicitly identify it.
- **Strict:** the original `--form-profile strict` still demands a
  calibrated bar (`--bar-y`) plus the associated face landmark chin,
  and keeps its original stricter view requirements.
- **Diagnostics:** `--trace-csv` now records the *specific completed exercise*,
  final GOOD/BAD/UNASSESSABLE status, failed/unavailable form criteria and
  whether height was based on calibrated chin or the face/grip proxy.

From the project directory (use the actual path where you saved the clip):

```bash
git pull origin main
python run.py --video recordings/demo/pull_up.mp4 --headless --trace-csv sessions/pullup_after.csv
python run.py --video recordings/demo/pull_up.mp4 --manual Pull-up --headless --trace-csv sessions/pullup_manual_after.csv
python run.py --video recordings/demo/pull_up.mp4 --form-profile strict
```

**Important:** this is a synthetic-test-verified change, not a claim that the
edited 27-second CrossFit clip now yields any particular count or quality
ratio. Cross-fades, camera cuts and temporary MediaPipe tracking failures
remain genuine limitations. Compare the trace events with actual completed
hang→upper→hang cycles in the recording. It is not appropriate to tune a
classifier simply to make this one clip all-GOOD.

### Push-up rep timing: corroborated opposite-elbow extension

A side-view push-up can have one elbow obscured by the other arm. The right
elbow may appear stuck at ~140 degrees even when the real arm returns to a
fully extended position, delaying the counter's original 155-degree finish
threshold. **Only for Push-up**, the counter now permits the measured other
elbow to confirm the *end* of an already-started repetition after three
consecutive frames spanning at least 0.03 seconds at >=155 degrees.
It still requires the originally selected side to establish an extended start,
descend through the configured thresholds, enter the return phase and show
some recovery. The opposite elbow must itself be visible and satisfy the
original side-view measurement checks; no angle is invented.

The counting side remains unchanged to avoid resetting the partially
completed movement. The result records which elbow confirmed the endpoint,
and the form-assessment extension metric uses the verified endpoint instead
of the obscured arm. Squat, Pull-up, Jumping Jack, Russian Twist and all
existing score thresholds are unchanged.

Run the known push-up clip and save a detailed trace:

```bash
python run.py --video "recordings/demo/شناـسوعدی.mp4" --headless --trace-csv sessions/pushup_after.csv
```

The trace includes original RF angle columns for backward compatibility
and new `motion_elbow_left`, `motion_elbow_right`,
`motion_elbow_selected`, `completion_side`, `completion_angle` columns
from the actual smoothed counting measurements. Validate the event times
against the video before assuming the inferred count is correct.

### V3 demo-quality grading with RIGHT-side landmarks

A counted repetition is not automatically a GOOD repetition. The form
assessor now evaluates Squat, Push-up and Pull-up with actual RIGHT-side
landmarks whenever the selected counting side is RIGHT or when the LEFT-side
form landmarks are incomplete and a complete RIGHT-side alternative exists.
The LEFT-trained forest is unchanged; form metrics use actual projected
joint geometry and a side-matched knee/elbow input. The system reports
GOOD, BAD or UNASSESSABLE based on the same form rules and minimum
observations, irrespective of the selected side. The optional right-side
substitution is recorded in the per-cycle assessment evidence.

This is a pragmatic **university demo** heuristic, not a medical or
biomechanical-quality score. For frontal movements requiring simultaneous
left/right widths or hand motion, one limb cannot replace two separate limbs.

Run the same video in Auto mode and check GOOD/BAD/UNASSESSABLE totals:

```bash
python run.py --video recordings/demo/squat.mp4
```

### V2 automatic recognition: geometry and repetition continuity

V2 keeps the original LEFT/RIGHT feature fallback and the shipped random
forest. The model still outputs a **raw probability for each frame**. In
automatic mode only, an additional geometry check rejects candidate labels
that conflict with the camera view and the exercise's required joints:
horizontal torso for push-ups; side-view knee movement for squats; overhead
grip for pull-ups; frontal bilateral measurements for jumping jacks and twists.
The remaining class scores are normalized **only for temporal voting**;
these are not new calibrated RF probabilities. A compatible class also needs
at least 0.12 of the forest's *original* probability before becoming a vote.
If no class is supported, it abstains rather than inventing a prediction.

A confirmed exercise is held through brief uncertain RF frames (up to
1.15 seconds while its counting geometry is still measurable), and a
different exercise must maintain support for 0.8 seconds before a switch
during a resting phase. In-progress cycles resist brief class flicker,
but they are never allowed to advance with missing joints, and real changes
of camera view or sustained loss of recognition can still release the class.
All counting thresholds and manual-mode behavior remain unchanged.

**Quick demo and optional diagnostic export:**

```bash
python run.py --video recordings/demo/6525519-hd_1080_1920_30fps.mp4
python run.py --video recordings/demo/6525519-hd_1080_1920_30fps.mp4 --legacy-auto --headless --trace-csv sessions/squat_legacy.csv
python run.py --video recordings/demo/6525519-hd_1080_1920_30fps.mp4 --headless --trace-csv sessions/squat_auto_trace.csv
```

The `--legacy-auto` option disables the V2 geometry-conditioned votes and
cycle-aware hold **without disabling RIGHT-side angle backup**, providing a
proper comparison to PR #19. The older `--left-only` switch independently
disables angle backup while retaining V2 recognition unless used together
with `--legacy-auto`.

The `--trace-csv` file records each timestamp, original Random Forest label
and confidence, view-compatible exercises, class used for voting, stabilized
active exercise, count phase, measurement side, total cycles and fallback
angles. A test failure on a real clip can now be localized to classification,
geometry, continuity or counting. **Synthetic regression tests do not establish
real-video accuracy**: use the same video in Auto and `--manual Squat` modes
and compare both against the annotated two full squats.

### Validate local recordings on Ubuntu

After setup, check the laptop and run a two-mode headless evaluation from a
local CSV manifest.

```bash
python preflight.py --webcam 0 --video /path/to/squat.mp4
python validate_videos.py /path/to/manifest.csv --output sessions/validation
```

Each run writes CSV and JSON results with links to the application session
summaries. Human counts and form annotations are optional.
[Sample manifest](examples/validation_manifest.csv) · [Collection, Ubuntu checks and metric definitions](docs/real_video_validation.md)

### Webcam demo vs strict quality assessment (all five exercises)

The regular `python run.py` / `python run.py --webcam 0` now uses **demo**
form scoring by default. This is a conservative *engineering calibration for
a classroom webcam demo*, **not a validated biomechanical standard**. The
original strict scoring file is preserved unchanged; compare the exact same
recording (counting and exercise identification do not change):

```bash
python run.py --video /path/to/exercise.mp4 --form-profile demo
python run.py --video /path/to/exercise.mp4 --form-profile strict
python run.py --webcam 0 --form-profile demo
```

| Form check | Strict | Demo | Note |
| --- | ---: | ---: | --- |
| Squat: thigh angle from horizontal (maximum) | 10° | 20° | Still needs observed depth and upright endpoints |
| Squat: standing knee (minimum) | 160° | 155° | Heel-drift optional limit 0.15→0.23 torso |
| Push-up: bottom elbow (maximum) | 100° | 130° | Deep enough still requires a genuine counted flexion cycle |
| Push-up: body line (minimum) | 165° | 158° | Knee extension 150°→145°, endpoint elbow 155°→150° |
| Pull-up: arm extension (minimum) | 150° | 145° | Visible bar, calibrated chin and return hang remain necessary |
| Pull-up: swing (maximum) | 0.50 | 0.65 | In units of torso length |
| Jumping Jack: fully open feet (minimum) | 2.0 | 1.8 | Hip widths; overhead requirement also slightly relaxed |
| Jumping Jack: arm/leg mismatch (maximum) | 35% | 50% | Still requires overhead reach and closed return |
| Russian Twist: verified yaw to each side (minimum) | 15° | 10° | Still needs both sides and measurable world landmarks |
| Russian Twist: return-to-center yaw (maximum) | 10° | 15° | Seated-leg and hand-reach thresholds modestly relaxed |

For robustness, demo mode allows slightly less pose coverage (65% vs 75%),
while still requiring at least five valid cycle frames. For Push-up only,
a **missing** toe/wrist knee-clearance proxy can be tolerated if both the
independently observed straight-knee and body-line measurements pass.
A **measured failure** of knee clearance still gives BAD. The unavailable
proxy remains recorded, never fabricated. Unclear required joints,
unverified pull-up bar/chin or other missing essential evidence may still
produce UNASSESSABLE. These are quality-scoring changes **only**: the
Random Forest, recognition confidence, repetitions and their timestamps,
view-geometry gates and movement-count thresholds are unchanged.

Form configuration files:
`exercise_analysis/config/form_demo.json` (new demo defaults) and
`exercise_analysis/config/form.json` (original strict). The standalone
`python -m exercise_analysis.ui.pose_demo --form` also defaults to the demo
profile; pass `--form-config exercise_analysis/config/form.json` there
for strict scoring.

### What GOOD means

The app judges the parallel bodyweight squat, standard full push-up, strict
pull-up, classic jumping jack and seated Russian twist. A complete shallow
squat or push-up can count once and receive BAD. Strict pull-ups use facial chin clearance over a calibrated bar.
Seated twists require bilateral shoulder rotation relative to the pelvis and
a stable seated base. Insufficient evidence yields UNASSESSABLE. The five HUD
angle readouts use the classifier schema. [ACE and NASM references and rule mapping](docs/exercise_form_references.md)

### Pull-up bar calibration

For strict pull-up quality, provision the optional MediaPipe Face Landmarker
once. The installed MediaPipe package runs it locally on CPU.

```bash
mkdir -p models
curl -fL https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task -o models/face_landmarker.task
echo '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  models/face_landmarker.task' | sha256sum -c -
```

On an original, uncropped frame, divide the top-edge bar y-coordinate by the
image height (top = 0). For example, a level bar at row 180 of a 720-pixel
frame gives 0.25. Use your measured value and keep the camera fixed.

```bash
python run.py --video /path/to/pull-up.mp4 --manual Pull-up --bar-y 0.25
```

The same option works for webcam and automatic recognition. Check the amber
line against the bar in the preview. Recalibrate after a camera or crop change.
Face inference runs only when a bar height is supplied. If the asset is missing,
movement counting continues and strict pull-up quality is UNASSESSABLE. Twists
use the existing Pose model. [Camera setup and thresholds](docs/fixed_exercise_protocols.md)

## Developer pose verification demo

Use a video file or webcam index to inspect pose features alone. Press Q or
Esc to quit. The panel shows raw and EMA angles in degrees and flags unreliable
inputs. The console reports processed frames, detected poses and complete vectors.

```bash
python -m exercise_analysis.ui.pose_demo --video /path/to/exercise.mp4
python -m exercise_analysis.ui.pose_demo --webcam 0
python -m exercise_analysis.ui.pose_demo --video /path/to/exercise.mp4 --headless
```

Use `--model PATH` for an alternate local asset and `--config PATH` for a copy
of `exercise_analysis/config/pose.json`. To include the real inference test, set
`POSE_TEST_VIDEO` to a local single-person exercise video and optionally
`POSE_TEST_MODEL` to the asset path before running the suite. Ordinary tests
use synthetic fixtures. See [project status](PROJECT_STATUS.md).

## Offline exercise recognition

After pose setup, install the ML requirements in the same environment. A clone
includes the trained Random Forest in `artifacts/kaggle-frame-v1/`. Run from
the repository root with the local pose asset provisioned above.

```bash
python -m pip install -r requirements-ml.txt
python -m exercise_analysis.ui.pose_demo --recognize --video /path/to/exercise.mp4
python -m exercise_analysis.ui.pose_demo --recognize --webcam 0
python -m exercise_analysis.ui.pose_demo --recognize --video /path/to/exercise.mp4 --headless
```

The demo starts in automatic mode. The panel shows the active exercise, raw
frame label, uncalibrated forest score and decision reason beside the skeleton
and angle readings. Use the focused OpenCV window for keyboard input.

| Key | Action |
| --- | --- |
| A | Return to automatic recognition |
| 1 / 2 / 3 | Select Squat / Push-up / Pull-up |
| 4 / 5 | Select Jumping Jack / Russian Twist |
| q / Esc | Quit |

Mode changes clear vote history. Manual selection retains the landmark
validity warning. Headless mode runs automatic recognition to EOF and reports
frame distributions, active label changes (including Unknown) and processing FPS.
Use `--recognition-config PATH` to try alternate settings. The default policy
and its validation evidence are in the [architecture](docs/architecture.md).

## Count completed movement cycles

Use the same offline setup as recognition. The counting panel shows the
exercise being counted, its phase, movement progress, completed cycles and any
tracking or view warning. Each completed cycle also prints its time interval.

```bash
python -m exercise_analysis.ui.pose_demo --count --video /path/to/exercise.mp4
python -m exercise_analysis.ui.pose_demo --count --webcam 0
python -m exercise_analysis.ui.pose_demo --count --manual Squat --headless --video /path/to/squat.mp4
```

Keys **1–5** select the exercises in the order shown above. **A** resumes
automatic recognition. Start in the documented ready posture and keep the required
joints in frame. Use a level side view for squats, push-ups and pull-ups. Use a
front view for jacks and seated twists, keeping the hands together for twists.
A short recognition gap pauses the counter. A prolonged gap requires returning
to the start posture. Completed totals persist throughout the session.

Use `--counting-config PATH` with a copy of `exercise_analysis/config/counting.json`
to change the provisional settings. See the [counting conventions and view
limits](docs/architecture.md#repetition-counting).

## Assess form during each cycle

After the same offline setup, run from the repository root:

```bash
python -m exercise_analysis.ui.pose_demo --form --video /path/to/exercise.mp4
python -m exercise_analysis.ui.pose_demo --form --webcam 0
python -m exercise_analysis.ui.pose_demo --form --manual Squat --headless --video /path/to/squat.mp4
```

Form mode enables counting and recognition. Keys 1–5 select a manual exercise,
A restores automatic mode, and q or Esc quits. The panel shows the selected
exercise's completed and quality totals, current cue, and last assessed cycle.
Headless output includes the phase-specific evidence for each result. Use
`--form-config PATH` to override the provisional targets.
[Rules, camera views and interpretation](docs/form_assessment.md)

## Dataset audit

Run `python3 scripts/audit_dataset.py /path/to/exercise_angles.csv` for a
JSON report. Download instructions and the verified hash are in the
[dataset audit](docs/dataset_audit.md). The audit and its synthetic-fixture
tests use only the Python standard library.

## Train or load the classical classifier

Activate the virtual environment and install `python -m pip install -r requirements-ml.txt`.
With both dependency sets installed, run the full suite with
`python -m unittest discover -s tests -v`.
Follow the [dataset audit](docs/dataset_audit.md) to provision the verified CSV.
From the repository root, use a new output directory for each training run.

```bash
python -m scripts.train_baselines data/exercise_angles.csv artifacts/kaggle-frame-v1-rebuild
python -m scripts.evaluate_classifier artifacts/kaggle-frame-v1 72.77 164.86 148.86 148.23 170.01
```

The directory contains `model.joblib`, `metadata.json` and `split.json`. The
second command loads a trusted local bundle and predicts one frame offline.
For application use, load the classifier once and pass raw extractor results.

```python
from pathlib import Path
from exercise_analysis.classification.bundle import Classifier
from exercise_analysis.features.joint_angles import extract

classifier = Classifier.load(Path("artifacts/kaggle-frame-v1"))
# In the frame loop, pose is the PoseFrame from the MediaPipe adapter.
label = classifier.predict(extract(pose, min_visibility=0.5))
```

Missing angles yield `None`. The adapter rejects EMA frames and incompatible
bundle schemas. See the [model results](docs/model_results.md) for the selected
artifact checksum, validation comparison and limitations.
