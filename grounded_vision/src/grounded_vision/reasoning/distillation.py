from __future__ import annotations
from typing import List
import numpy as np
from sklearn.ensemble import RandomForestClassifier

def attribute_columns(feature_names: List[str]) -> np.ndarray:
    return np.array([j for j, name in enumerate(feature_names) if not name.startswith("has_part(")])

def augment(X, attr_cols, n_aug, max_flips, rng):
    X_aug = np.repeat(X, n_aug, axis=0)
    for i in range(len(X_aug)):
        observed = attr_cols[X_aug[i,attr_cols] != 0]
        if len(observed) == 0:
            continue
        k = rng.randint(1, min(max_flips,len(observed)) + 1)
        cols = rng.choice(observed, k, replace = False)
        X_aug[i,cols] = - X_aug[i,cols]
    return X_aug

def distillation_dataset(X, y, feature_names, dcfg, min_samples_leaf, seed):
    teacher = RandomForestClassifier(
        n_estimators = dcfg.get("teacher_n_estimators", 100),
        max_depth = dcfg.get("teacher_max_depth", 12),
        min_samples_leaf = min_samples_leaf,
        n_jobs=-1, random_state = seed,
    ).fit(X,y)
    rng = np.random.RandomState(seed)
    X_aug = augment(X, attribute_columns(feature_names),dcfg.get("n_augment",10),dcfg.get("max_flips",3), rng)
    y_aug = teacher.predict(X_aug)
    return np.vstack([X, X_aug]), np.concatenate([y, y_aug]), teacher
