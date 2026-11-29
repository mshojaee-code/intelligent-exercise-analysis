# Project status

| State | Work | Evidence or dependency |
| --- | --- | --- |
| Completed | Foundation specification, architecture, sequential acceptance criteria and development rules | See docs/ and AGENTS.md. |
| Completed | Package structure, baseline exercise list, offline CLI and smoke tests | On Python 3.12.14, the CLI printed all five planned exercises and both tests passed with `python3 -m unittest discover -s tests -v`. |
| Completed | Kaggle v1 dataset audit and feature definitions | READY_FOR_TRAINING for the five raw left-side angles. All 31,033 rows audited, author notebook identified, CSV hash matched. See docs/dataset_audit.md and docs/feature_schema.md. |
| Implemented | File/webcam capture, CPU pose adapter, five raw angles, separate EMA and verification overlay | A 1280×720 squat video yielded 110 complete vectors in 110 frames. Maximum absolute difference from the notebook reference across the clip was 5.69e-14 degrees (upper bound). Physical webcam and target laptop checks are pending. |
| Completed | Train and compare three classical baselines | Selected Random Forest on validation macro-F1. Held-out frame accuracy 95.02%, macro-F1 94.54%. [Results and bundle](docs/model_results.md). |
| Implemented | Offline recognition, score gates, temporal voting and manual selection | On the saved squat clip, all 110 frames had complete features. Raw predictions were 83 Squat, 26 Jumping Jack and 1 Russian Twist. Active decisions were 66 Squat, 1 Jumping Jack and 43 Unknown (39.1%), with 13 label changes including Unknown. Headless throughput was 45.56 frames/s on a Xeon Platinum 8573C, including decoding, CPU inference, voting and rendering, excluding startup. Independent five-exercise and transition footage is pending. |
| Implemented | Five repetition counters and optional counting demo | 41 tests passed including synthetic cycle tests and the real pose test. On the 110-frame squat clip, automatic and manual modes each counted the one visually observed complete cycle. The provisional squat threshold uses this clip. Real validation of the other four counters is pending. |
| Implemented | Phase-aware form assessment for five exercises | Synthetic tests cover GOOD, BAD and insufficient evidence. The saved squat clip produced one BAD assessment in automatic and manual modes. A human quality reference and independent recordings remain pending. [Rule evidence](docs/form_assessment.md) |
| Implemented | Final offline HUD, reusable session controller and five-row CSV | 57 tests passed including the real pose test. The full app reached EOF on the 110-frame squat clip, counted one BAD cycle, and exported matching totals. Four headless HUD frames were visually inspected. [Report and timing](docs/session_reporting.md) |
| Implemented | Fixed exercise protocols and separate attempt/quality geometry | 70 tests passed including real pose inference. Both full-app replays of the known 110-frame clip counted one BAD squat at +25.17° thigh incline. Automatic recognition returned Unknown on 43 frames. Both modes rendered the HUD and wrote consistent CSVs. At Milestone 8, strict pull-up and twist quality was unassessable. [Protocols](docs/fixed_exercise_protocols.md) · [Evidence](docs/form_assessment.md) |
| Implemented | Milestone 9A local validation runner, manifest and Ubuntu preflight | 78 tests passed including real pose inference. On the development squat clip, both modes counted one cycle with zero count error, agreeing with their session CSVs. Auto selected Unknown on 43/110 frames and Jumping Jack on one. Human quality labels were absent. The file pipeline passed preflight in the cloud workspace. Camera 0 and a display were unavailable. [Field procedure](docs/real_video_validation.md) |
| Implemented | Milestone 10 source-based form assessment | 86 tests passed, including real pose inference. Synthetic cycles cover chin clearance, swing and bilateral shoulder–pelvis turns. The optional CPU face model returned an associated chin point on a real portrait. The known squat clip retained one BAD in each mode. Independent pull-up and twist form labels remain pending. [Source mapping](docs/exercise_form_references.md) |
| Completed | Milestone 11A independent video replays | 18 new clips, 36 successful manual/automatic replays, 104/53 cycles. Independent per-rep count and form accuracy remain unestablished. [Measured results and sources](docs/real_video_test_results.md) |
| Completed | Milestones 11B and 12, final engineering and prerecorded university demo | 93 local tests passed. All 36 real-video runs reached EOF. Manual cycles stayed at 104 and automatic cycles increased from 53 to 77. [Evaluation](docs/final_evaluation.md) · [Ubuntu and PyCharm guide](docs/university_demo.md) |
| Completed | University paper research materials | Reconciled the frozen forest, split and 18-video paired results. Eight figures, eleven tables and 23 references support the Persian manuscript. [Results and reproduction](docs/paper/results_summary.md) |
| Pending | Target laptop and independent human references | Verify the physical webcam, display and throughput on the presentation laptop. Independent count and form accuracy require timestamped, protocol-compatible annotations. |

### Squat continuity regression against main 8ca0649

Real CPU replays used the checksum-matched subject 002 side-view demo files.
A label change counts adjacent frames with different active decisions, including
transitions through Unknown. G/B/U are software verdicts on completed cycles.

| Clip and mode | Cycles before → after | G/B/U before → after | Unknown frames | Label changes |
|---|---:|---|---:|---:|
| Squat, manual (467 frames) | 7 → 12 | 3/1/3 → 1/7/4 | 0 → 0 | 0 → 0 |
| Squat, automatic | 5 → 12 | 2/0/3 → 1/6/5 | 76 → 67 | 31 → 29 |
| Push-up, manual (468 frames) | 12 → 12 | 12/0/0 → 12/0/0 | 0 → 0 | 0 → 0 |
| Push-up, automatic | 12 → 12 | 12/0/0 → 12/0/0 | 2 → 2 | 1 → 1 |

The old manual counter kept one attempt open from 15.8 to 27.07 s. Intermediate
EMA knee maxima of 147.6°, 158.9°, 150.2° and 157.9° missed the 160° return.
Both modes now register separate returns at 18.07, 20.13, 22.33 and 24.67 s.
Automatic counting also used to abandon the in-progress attempt during the
26.00–26.73 s recognition gap. The revised trace preserves it until reacquisition.
Each endpoint receives the existing independent form check. A count at partial
extension can therefore be BAD, and missing evidence can leave it UNASSESSABLE.

On the other athlete's subject 001 Good squat clip, the final run still gave
six UNASSESSABLE manual cycles and zero automatic cycles, the same counts as
the archived main results. Automatic mode had 398 Unknown and 36 wrong-active
frames out of 479. The footage includes background people and has no
protocol-matched per-cycle reference. The targeted results describe regression
behavior on these clips. The full suite passed 101 tests with real pose inference
enabled on the separate development clip.
