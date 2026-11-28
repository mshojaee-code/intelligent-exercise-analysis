# Table 11. Published BlazePose GHUM benchmarks

Google evaluated one person at 2–4 m on Yoga, Dance and HIIT, using the 17 COCO keypoints to compare estimators. All entries are percentages, in the order **mAP / PCK@0.2**. These are the publisher’s legacy results. [Official benchmark, pinned documentation](https://github.com/google-ai-edge/mediapipe/blob/v0.10.9/docs/solutions/pose.md#pose-estimation-quality)

| Model | Yoga | Dance | HIIT |
|---|---:|---:|---:|
| GHUM Heavy | 68.1 / 96.4 | 73.0 / 97.2 | 74.0 / 97.5 |
| GHUM Full | 62.6 / 95.5 | 67.4 / 96.3 | 68.0 / 95.7 |
| GHUM Lite | 45.0 / 90.2 | 53.6 / 92.5 | 53.8 / 93.5 |

**mAP** averages precision over COCO object keypoint similarity thresholds from 0.50 to 0.95 in steps of 0.05. OKS incorporates localization distance, subject scale, and a keypoint-specific tolerance. **PCK@0.2** is the percentage of evaluated keypoints localized within a threshold of 0.2 times the reference body scale (torso diameter in the definition linked from the benchmark). [COCO keypoint evaluation](https://cocodataset.org/#keypoints-eval) · [PCK definition linked by Google](https://github.com/cbsudux/Human-Pose-Estimation-101)

Google also reported Lite latency of 20 ms on a Pixel 3 using TFLite GPU and 25 ms on a 15-inch 2017 MacBook Pro. Our application uses the Tasks Lite float16 v1 bundle under MediaPipe 0.10.32, processes additional recognition and form stages on CPU, and logs end-to-end throughput. The legacy page supplies no identity match to our asset hash. This project has no independently labelled keypoint benchmark on its exercise videos. [Official model guide](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
