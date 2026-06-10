from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from cesr.activations import load_activations
from cesr.io import ensure_parent


TARGETS = [
    "target_x",
    "target_y",
    "target_i",
    "target_branch_taken",
    "target_final_output",
    "target_correct_letter",
]


def _valid_target(series: pd.Series) -> pd.Series:
    return series.notna() & (series.astype(str) != "None")


def _fit_eval(X_train, y_train, X_test, y_test, seed: int) -> dict[str, float]:
    if len(set(y_train)) < 2 or len(set(y_test)) < 2:
        return {
            "accuracy": float("nan"),
            "majority_accuracy": float("nan"),
            "shuffled_accuracy": float("nan"),
            "random_activation_accuracy": float("nan"),
        }
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs"),
    )
    clf.fit(X_train, y_train)
    acc = float(clf.score(X_test, y_test))

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    majority = float(dummy.score(X_test, y_test))

    rng = np.random.default_rng(seed)
    y_shuf = np.array(y_train, copy=True)
    rng.shuffle(y_shuf)
    shuffled = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs"),
    )
    shuffled.fit(X_train, y_shuf)
    shuffled_acc = float(shuffled.score(X_test, y_test))

    random_train = rng.normal(size=X_train.shape)
    random_test = rng.normal(size=X_test.shape)
    rand_clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs"),
    )
    rand_clf.fit(random_train, y_train)
    rand_acc = float(rand_clf.score(random_test, y_test))
    return {
        "accuracy": acc,
        "majority_accuracy": majority,
        "shuffled_accuracy": shuffled_acc,
        "random_activation_accuracy": rand_acc,
    }


def train_probes(config: dict[str, Any]) -> pd.DataFrame:
    X, meta = load_activations(config)
    seed = int(config.get("seed", 0))
    train_split = config["experiment"]["train_split"]
    eval_splits = config["experiment"]["eval_splits"]
    rows: list[dict[str, Any]] = []
    groups = meta.groupby(["task_family", "position", "layer"])
    for (family, position, layer), group in tqdm(groups, desc="probes"):
        group_idx = group.index.to_numpy()
        for target in TARGETS:
            valid = _valid_target(group[target])
            if valid.sum() < 8:
                continue
            valid_group = group[valid]
            for eval_split in eval_splits:
                train_mask = valid_group["split"] == train_split
                test_mask = valid_group["split"] == eval_split
                if train_mask.sum() < 8 or test_mask.sum() < 4:
                    continue
                train_indices = valid_group[train_mask].index.to_numpy()
                test_indices = valid_group[test_mask].index.to_numpy()
                y_train = valid_group.loc[train_indices, target].astype(str).to_numpy()
                y_test = valid_group.loc[test_indices, target].astype(str).to_numpy()
                metrics = _fit_eval(X[train_indices].astype(np.float32), y_train, X[test_indices].astype(np.float32), y_test, seed)
                rows.append(
                    {
                        "task_family": family,
                        "position": position,
                        "layer": layer,
                        "target": target,
                        "train_split": train_split,
                        "eval_split": eval_split,
                        "n_train": int(train_mask.sum()),
                        "n_test": int(test_mask.sum()),
                        **metrics,
                    }
                )
    df = pd.DataFrame(rows)
    out_path = config["outputs"]["probes_csv"]
    ensure_parent(out_path)
    df.to_csv(out_path, index=False)
    return df

