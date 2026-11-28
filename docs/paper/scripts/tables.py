"""Run from repository root: python -m docs.paper.scripts.tables"""
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import re

import numpy as np

from exercise_analysis.classification.bundle import Classifier

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[1]
BUNDLE = ROOT / "artifacts/kaggle-frame-v1"
EXPERIMENT = ROOT / "docs/experiments"


def save(name, fields, rows):
    with (PAPER / "tables" / (name + ".csv")).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def classification():
    meta = json.loads((BUNDLE / "metadata.json").read_text())
    model = Classifier.load(BUNDLE).model
    labels = meta["matrix_label_order"]
    assert list(model.classes_) == labels
    features = meta["input"]["features"]
    assert isclose(sum(model.feature_importances_), 1)
    save("05_importance", ["feature", "normalized_mean_decrease_in_impurity"],
         zip(features, model.feature_importances_, strict=True))
    test = meta["test"]
    splits = (BUNDLE / "split.json").read_bytes()
    assert sha256(splits).hexdigest() == meta["split_sha256"]
    split = json.loads(splits)
    counts = meta["split_counts"]
    assert all(len(split[k]) == n for k, n in counts.items())
    assert sorted(i for k in counts for i in split[k]) == list(range(sum(counts.values())))
    audit = (ROOT / "docs/dataset_audit.md").read_text()
    totals = dict(re.findall(r"^\| [^|]+ \| ([^|]+?) \| (\d+) \|$", audit, re.M))
    distribution = []
    for label in labels:
        n = int(totals[label])
        v = int(meta["validation"]["random_forest"]["per_class"][label]["support"])
        t = int(test["per_class"][label]["support"])
        distribution.append([label, n, 100*n/sum(counts.values()), n-v-t, v, t])
    assert [sum(row[i] for row in distribution) for i in (3,4,5)] == [counts[k] for k in ("train","validation","test")]
    save("01_dataset", ["exercise","total_frames","percent","train","validation","test"], distribution)
    for metrics in [test, *meta["validation"].values()]:
        cm = np.array(metrics["confusion_matrix"])
        diagonal = np.diag(cm)
        precision, recall = diagonal/cm.sum(axis=0), diagonal/cm.sum(axis=1)
        f1 = 2*precision*recall/(precision+recall)
        np.testing.assert_allclose([diagonal.sum()/cm.sum(), f1.mean()], [metrics["accuracy"], metrics["macro_f1"]])
        for i,label in enumerate(labels):
            m = metrics["per_class"][label]
            np.testing.assert_allclose([precision[i],recall[i],f1[i],cm[i].sum()],
                                       [m["precision"],m["recall"],m["f1-score"],m["support"]])
    save("02_validation", ["classifier","accuracy","macro_F1","median_ms","p95_ms","serialized_bytes"],
         ([k,v["accuracy"],v["macro_f1"],v["latency"]["median_ms"],v["latency"]["p95_ms"],v["serialized_bytes"]]
          for k,v in meta["validation"].items()))
    save("03_rf_test", ["exercise","precision","recall","F1","test_support"],
         ([k,v["precision"],v["recall"],v["f1-score"],int(v["support"])] for k,v in test["per_class"].items()))
    save("04_confusion", ["actual / predicted",*labels], ([k,*r] for k,r in zip(labels,test["confusion_matrix"],strict=True)))


def videos():
    before = json.loads((EXPERIMENT / "real-video-11a/results.json").read_text())
    after = json.loads((EXPERIMENT / "final-demo/observations.json").read_text())
    with (EXPERIMENT / "final-demo/comparison.csv").open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    history = {(r["video_path"],r["mode"]): r for r in before}
    final = {(r["file"],r["mode"]): r for r in after}
    assert len(before) == len(after) == len(history) == len(final) == len(pairs) == 36
    assert {(r["filename"],r["mode"]) for r in pairs} == set(history) == set(final)
    clips = {name for name, _ in history}
    assert len(clips) == 18
    assert set(history) == {(name, mode) for name in clips for mode in ("manual", "automatic")}
    for pair in pairs:
        key = (pair["filename"], pair["mode"])
        original = history[key]
        assert original["status"] == "ok" and not original["error"]
        assert original["exercise"] == pair["exercise"] == final[key]["exercise"]
        assert int(pair["frames"]) == original["source_frames"] == original["processed_frames"]
        assert original["observations"]["raw"] == final[key]["raw"]
        assert all(original[key] is None for key in ("human_count", "human_good", "human_bad"))
        for field in ("total_cycles", "good", "bad", "unassessable"):
            assert int(pair["before_" + field]) == original[field]
        for stage in ("before", "after"):
            count = int(pair[stage + "_total_cycles"])
            assert count == int(pair[stage + "_exercise_cycles"])
            assert count == sum(int(pair[stage + "_" + field]) for field in ("good", "bad", "unassessable"))
    result = []
    for exercise in ("Squat","Push-up","Pull-up","Jumping Jack","Russian Twist"):
        for mode in ("manual","automatic"):
            group = [r for r in pairs if r["exercise"] == exercise and r["mode"] == mode]
            frames = sum(int(r["frames"]) for r in group)
            for stage in ("before","after"):
                unknown = wrong = 0
                seconds = 0.
                for r in group:
                    key = (r["filename"],mode)
                    active = history[key]["observations"]["active"] if stage == "before" else final[key]["active"]
                    n = int(r["frames"])
                    assert n == sum(active.values())
                    u = active.get("Unknown",0)
                    w = n-u-active.get(exercise,0)
                    assert isclose(100*u/n,float(r[stage+"_unknown_pct"]))
                    assert isclose(100*w/n,float(r[stage+"_wrong_active_pct"]))
                    unknown += u
                    wrong += w
                    seconds += n/float(r[stage+"_processing_fps"])
                cycles, good, bad, unavailable = [sum(int(r[stage+"_"+k]) for r in group)
                                                   for k in ("total_cycles","good","bad","unassessable")]
                assert cycles == good+bad+unavailable
                result.append([exercise,mode,stage,len(group),frames,cycles,good,bad,unavailable,
                               frames-unknown-wrong,unknown,wrong,100*unknown/frames,100*wrong/frames,frames/seconds])
    save("06_video_results",["exercise","mode","stage","clips","frames","cycles","good","bad","unassessable",
                             "matching_active_frames","unknown_frames","wrong_frames","unknown_pct","wrong_pct","fps"],result)
    totals = []
    for mode in ("manual","automatic"):
        for stage in ("before","after"):
            rows = [r for r in result if r[1:3]==[mode,stage]]
            sums = [sum(r[i] for r in rows) for i in range(3,12)]
            _,n,*_ = sums
            totals.append([mode,stage,*sums,100*sums[-2]/n,100*sums[-1]/n,n/sum(r[4]/r[-1] for r in rows)])
    save("07_pipeline",["mode","stage","clips","frames","cycles","good","bad","unassessable","matching_active_frames",
                        "unknown_frames","wrong_frames","unknown_pct","wrong_pct","fps"],totals)


if __name__ == "__main__":
    classification()
    videos()
