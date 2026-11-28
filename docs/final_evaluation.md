# Final engineering evaluation

We replayed the 18 Milestone 11A recordings from the merged PR #13 baseline (`02826e9`). Each input matched its archived SHA-256. Both modes used the same local CPU models, source frames, bar calibration and fixed exercise protocols. These clips served as regression and debugging data. Independent counting and form accuracy remain unestablished. [Original experiment, sources and licenses](real_video_test_results.md)

## Recognition and counting

On the 467-frame Mendeley subject 002 Good squat, the original active decision changed 122 times, including transitions through Unknown. It rejected 227 frames for low score and lacked classifier input on only two. The median top score and margin were 0.60 and 0.34. On the 576-frame jack clip, there were 137 changes, 305 low-score rejections, a median score of 0.585 and median margin of 0.32. On each rejection the counter paused, and sufficiently long gaps or confirmed exercise switches discarded unfinished cycles.

The Random Forest, raw five-angle schema, minimum score of 0.60 and margin of 0.25 are unchanged. We expanded temporal voting from 0.4 s / seven votes to 1.2 s / at most 90 votes to cover more of a movement at different frame rates. A confirmed majority can survive weak evidence for 0.65 s after its last agreeing confident observation, matching the counter's gap horizon. Missing classifier input immediately yields Unknown. Changing modes clears the history. Tests cover expiry and switches. Transition latency on continuous multi-exercise footage is unmeasured.

Persistence alone recovered four automatic squats and three jacks on those two clips, but increased wrong Push-up selections on the jack from 73 to 140 frames. The jack counter and RF used different evidence. The RF's static angles can resemble a push-up even when the torso is upright. Applying the push-up counter's existing projected horizontal-torso prerequisite to voting removed that incompatible selection. Final targeted results were five squats and nine jacks with zero wrong active frames on those two clips. The number of active-label changes fell from 122 to 31 on the squat and from 137 to 15 on the jack. Both still had Unknown frames. The selector never receives the manifest exercise in automatic mode.

## Paired results

Each result is **cycles (GOOD/BAD/UNASSESSABLE)**. All 36 final runs reached EOF. The raw RF label histogram matched baseline in every replay, and all counted cycles belonged to the manifest exercise. Rates use pooled frame counts.

| Exercise | Manual before | Manual after | Auto before | Auto after | Auto Unknown, before → after | Auto wrong, before → after |
|---|---:|---:|---:|---:|---:|---:|
| Squat | 31 (3/6/22) | 31 (3/6/22) | 1 (0/0/1) | 9 (2/1/6) | 75.2% → 55.1% | 6.2% → 3.5% |
| Push-up | 52 (23/25/4) | 52 (23/25/4) | 52 (23/25/4) | 52 (23/25/4) | 15.2% → 14.9% | 0.0% → 0.0% |
| Pull-up | 9 (0/0/9) | 9 (0/0/9) | 0 (0/0/0) | 5 (0/0/5) | 39.0% → 22.5% | 5.0% → 1.4% |
| Jumping Jack | 10 (0/0/10) | 10 (5/0/5) | 0 (0/0/0) | 9 (5/0/4) | 62.5% → 9.2% | 12.7% → 0.0% |
| Russian Twist | 2 (0/0/2) | 2 (0/0/2) | 0 (0/0/0) | 2 (0/0/2) | 63.1% → 46.8% | 2.1% → 3.6% |

Automatic counting rose from **53 to 77**, with at least one completed cycle in all five classes. Manual counts stayed at **104**. Automatic Russian Twist produced both cycles on one Navy clip. Its wrong-active rate rose from 2.1% to 3.6% despite less time in Unknown. Two of the four Mendeley squat clips still produced no automatic cycles. Manual selection remains the recommended presentation mode.

| Exercise | Before FPS, manual / auto | After FPS, manual / auto |
|---|---:|---:|
| Squat | 36.8 / 46.4 | 45.6 / 46.3 |
| Push-up | 43.2 / 42.8 | 45.4 / 47.2 |
| Pull-up | 50.1 / 45.8 | 30.6 / 31.2 |
| Jumping Jack | 40.0 / 41.8 | 45.5 / 29.1 |
| Russian Twist | 65.7 / 63.6 | 52.6 / 53.2 |

FPS is total frames divided by total measured session time, including model initialization, CPU inference, decoding, observation and CSV export, with the HUD off. Individual final replays ranged from 25.7 to 60.2 FPS on a shared Debian 13 Xeon Platinum 8573C worker with a two-CPU quota (Python 3.12.14). Pull-up runs now spend more time tracking faces. These timings do not measure a physical Ubuntu laptop.

## Form and pose findings

- **Squat.** The side-view subject 002 Good clip now yields five automatic cycles and seven manual cycles. The same RF input is still missing on 233 of the 479 frames of subject 001 Good, where automatic selection yields zero. Frontal stock footage and intermittent tracking in the gym limit side-view thigh depth and upright endpoint evidence. A complete counter cycle can lack a reliable bottom or endpoint.
- **Push-up.** The four side-view clips retain identical cycle and verdict totals across modes. Subject 001 Good has six BAD calls for elbow flexion and subject 002 Bad has nine GOOD calls out of 13. The source labels describe an entire clip and cannot settle either per-repetition disagreement. An independent dot-product calculation on subject 001 Good agreed with all 119 elbow-flexion, 354 trunk-alignment and 354 plank-knee angle samples to within 3.7 × 10⁻¹² degrees. This checks the calculation on the same landmarks. The oblique outdoor clip still lacks a complete five-angle vector on every frame.
- **Pull-up.** In the baseline probe the full-frame Face Landmarker produced zero meshes on 618 oblique, 1,096 low-front and 602 rear frames with a pose. Association had no candidate to reject. Median horizontal eye separation was about 8.5, 17.9 and 11.8 native pixels respectively. A crop centered on the reliable pose nose, with radius 2.5 times the largest visible nose-to-ear distance, gives the face detector more input resolution around that person. Detection falls back to the full image if the crop cannot be constructed. Association runs in crop coordinates, then maps landmark 152 back to the original image height for the calibrated bar. On the oblique clip, 551 frames associated, six detected a mesh but failed association, and 61 had no detection. On the low-front clip 642 associated, 128 failed association, 326 had no detection and two lacked pose. Even the rear control produced five associations, so association cannot certify a true visible chin. All nine manual cycles remained UNASSESSABLE under the existing side-view, hang, peak, swing and coverage requirements. These observations justify the crop and distinguish detection from association. They cannot isolate face size from perspective and occlusion.
- **Jumping Jack.** All ten baseline manual cycles lacked an available overhead verdict, even though eight had two consecutive valid above-head observations. The code applied a minimum fraction of observed frames to the question “did the target occur at least once?” A confirmed consecutive pair now establishes peak attainment. A missed possible peak cannot establish failure. Endpoint, continuous coordination and whole-cycle coverage checks still apply. Five of ten manual cycles met the full rule set. Five remained UNASSESSABLE. The eye/wrist geometry and overhead margin are unchanged.
- **Russian Twist.** Pexels 6892537 stayed in Find start in manual mode despite shoulder and hip world landmarks throughout. Its 284 frames included 114 front-view warnings, 57 hands-apart warnings and 111 unreliable-joint warnings. The large ball and oblique view do not reliably demonstrate the required center/together posture. Clip 6455345 reached one side and acquired right-turn samples without a complete bilateral cycle. In the frontal DVIDS clip the manual assessor received real samples from both turns, but seated support was unavailable on 47 of 85 sample calls. The athlete's elevated feet also differ from the feet-planted protocol. We retained the center/left/right/center cycle, bilateral torso evidence and supported-seat rules.

## Scope and reproduction

The 18 source clips, including setup and rest frames, total 10,233 frames per mode. Unknown and wrong rates compare the temporally active label to the clip exercise across all processed frames. Manual selection fixes the exercise label. Every completed cycle receives exactly one verdict. The software counts, clip-level Good/Bad labels and a 60-second timer provide no independently annotated count or qualified per-repetition reference. The model's held-out static-frame metrics cannot be carried over to exercise transitions, counting or form accuracy.

After installing the dependencies and model assets, run the full regression from the repository root with all 18 original files in a local directory. The demo provisioning command supplies the five presentation files. The other evaluation filenames and sources are listed in the baseline inventory.

```bash
source .venv/bin/activate
python -m scripts.final_regression /path/to/all-18-clips
```

The command verifies each input's SHA-256, runs the suite with the real pose check enabled, starts fresh manual and automatic sessions, and checks decoded frame counts and exported verdict totals. Each run writes a paired comparison, per-frame aggregate observations and local session CSVs under `sessions/final-regression/`. [Per-clip before/after CSV](experiments/final-demo/comparison.csv) · [Rule and pose observations](experiments/final-demo/observations.json) · [Ubuntu demonstration](university_demo.md)


## Verification and demo readiness

The final local suite passed all **93 tests** in 6.801 seconds, including real MediaPipe inference on the separately provisioned development clip. The Ubuntu GitHub Actions run passed 92 tests and skipped the opt-in real-video test because CI does not provision footage. All 36 regression session exports reconciled with their frame and verdict totals. [Hosted test run](https://github.com/mshojaee-code/intelligent-exercise-analysis/actions/runs/46124514919)

The OpenCV dashboard ran against a real push-up clip on a virtual X display. Keyboard selection exercised all five manual labels and Auto. Quitting saved a five-row CSV after 74 frames, with one GOOD push-up. All five presentation clips and both local assets passed checksum verification. The prerecorded demo is ready. Physical webcam access, display setup and throughput on the presentation laptop still require the on-device preflight.
