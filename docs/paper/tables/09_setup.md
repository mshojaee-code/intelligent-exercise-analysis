# Table 9. Training and evaluation conditions

| Item | Recorded value or procedure |
|---|---|
| Dataset | Kaggle Exercise Detection Dataset v1, 31,033 frame rows, five exercise labels |
| Data identity | CSV SHA-256 `33d1e8873c0b27b853e15ab97092d2841b3975e6f3e32184b7b14385f3555ed3` |
| Predictors | Five raw degrees in schema `kaggle-v1-left-joint5` |
| Partition | Seed 42, stratified 70/30 followed by stratified 50/50 on the holdout. Train 21,723, validation 4,655, test 4,655 |
| Random Forest | 100 trees, bootstrap, Gini, sqrt features per split, seed 42, one worker |
| SVM | RBF kernel, C = 1, gamma = scale, train-fitted StandardScaler |
| KNN | k = 5, Euclidean distance, uniform vote, train-fitted StandardScaler |
| Selection | Highest validation macro-F1. Within 0.001 absolute F1 use latency tie-break. Test evaluated only for selected forest |
| Prediction timing | Same 16 warm-up and 256 single-vector timed validation predictions per estimator. Median and p95 on Intel Xeon Platinum 8573C. Native thread pools limited to one |
| Size | joblib compression level 3. Selected model SHA-256 `e2f71f317c5988ff8f0a2e306abf649817cc69b79c8e51ae16d4d523aaa173b6` |
| ML environment | Python 3.12.14, scikit-learn 1.6.1, NumPy 1.26.4, SciPy 1.15.3, joblib 1.4.2 |
| Video evaluation | 18 local files, two separate sessions per clip per pipeline version, manual and automatic. Shared Debian 13 CPU worker, 2-CPU quota, headless. Manual exercise supplied from manifest |

[Training record](../../experiments/kaggle-frame-v1/metadata.json) · [Final regression conditions](../../final_evaluation.md)
