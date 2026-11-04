"""Reproducible CNN/LSTM training with record/patient-separated evaluation."""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from ecg import ROOT, PACED, SYMBOLS, annotations, records, signal, preprocess, WINDOW
from inference import export_model


def build_dataset(limit, seed):
    rng = np.random.default_rng(seed)
    xs, ys, groups, record_ids = [], [], [], []
    for rec in records():
        if rec in PACED:
            continue
        raw = signal(rec)
        beats = [(pos, sym) for pos, sym in annotations(rec)
                 if pos >= WINDOW // 2 and pos + WINDOW // 2 <= len(raw)]
        if len(beats) > limit:
            beats = [beats[i] for i in sorted(rng.choice(len(beats), limit, replace=False))]
        for pos, sym in beats:
            try:
                xs.append(preprocess(raw[pos-WINDOW//2:pos+WINDOW//2]))
            except ValueError:
                continue
            ys.append(SYMBOLS[sym])
            groups.append("201-202" if rec in {"201", "202"} else rec)
            record_ids.append(rec)
        print(f"Loaded record {rec}: {len(beats)} windows", flush=True)
    return np.asarray(xs), np.asarray(ys), np.asarray(groups), np.asarray(record_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-per-record", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.max_per_record < 10:
        parser.error("epochs must be positive and max-per-record must be at least 10")
    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    x, y, groups, record_ids = build_dataset(args.max_per_record, args.seed)
    if len(np.unique(groups)) < 6:
        raise ValueError("At least six non-paced records are required")
    trainval, test = next(GroupShuffleSplit(n_splits=1, test_size=.2,
        random_state=args.seed).split(x, y, groups))
    train_local, val_local = next(GroupShuffleSplit(n_splits=1, test_size=.2,
        random_state=args.seed + 1).split(x[trainval], y[trainval], groups[trainval]))
    train, val = trainval[train_local], trainval[val_local]
    for name, idx in [("train", train), ("validation", val), ("test", test)]:
        if len(np.unique(y[idx])) != 2:
            raise ValueError(f"{name} partition lacks a class; use a different seed")
    model = tf.keras.Sequential([
        tf.keras.layers.Input((x.shape[1], 1)),
        tf.keras.layers.Conv1D(16, 5, activation="relu"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Conv1D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.LSTM(24),
        tf.keras.layers.Dropout(.3),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y[train])
    history = model.fit(x[train, :, None], y[train],
        validation_data=(x[val, :, None], y[val]), epochs=args.epochs, batch_size=128,
        class_weight=dict(enumerate(weights)), verbose=2,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                   restore_best_weights=True)])
    probs = model.predict(x[test, :, None], verbose=0).ravel()
    predictions = (probs >= .5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y[test], predictions),
        "balanced_accuracy": balanced_accuracy_score(y[test], predictions),
        "precision": precision_score(y[test], predictions, zero_division=0),
        "recall": recall_score(y[test], predictions, zero_division=0),
        "f1": f1_score(y[test], predictions, zero_division=0),
        "roc_auc": roc_auc_score(y[test], probs),
        "confusion_matrix": confusion_matrix(y[test], predictions, labels=[0, 1]).tolist(),
    }
    report = {"architecture": "CNN + LSTM", "trained_at": datetime.now(timezone.utc).isoformat(),
        "epochs": len(history.history["loss"]), "seed": args.seed,
        "max_per_record": args.max_per_record, "sample_rate": 360,
        "window_samples": WINDOW, "threshold": .5,
        "labels": {"normal": ["N"], "abnormal": ["A", "V", "L", "R"]},
        "excluded_paced_records": sorted(PACED), "metrics": metrics,
        "history": history.history, "partitions": {
            name: {"records": sorted(set(record_ids[idx].tolist())),
                   "windows": len(idx), "normal": int((y[idx] == 0).sum()),
                   "abnormal": int((y[idx] == 1).sum())}
            for name, idx in [("train", train), ("validation", val), ("test", test)]},
        "limitations": "Research demonstration. Selected beat symbols only; not clinically validated. ECG cannot measure SpO2."}
    output = ROOT / "artifacts"
    output.mkdir(exist_ok=True)
    pending_model = output / "ecg_model.pending.keras"
    pending_report = output / "metrics.pending.json"
    model.save(pending_model)
    pending_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pending_model.replace(output / "ecg_model.keras")
    pending_report.replace(output / "metrics.json")
    deployment = ROOT / "model"
    deployment.mkdir(exist_ok=True)
    export_model(model, deployment / "ecg_weights.npz")
    (deployment / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved model and evaluation to {output}")


if __name__ == "__main__":
    main()
