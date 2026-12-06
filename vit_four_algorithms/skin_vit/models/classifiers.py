"""Ghép StandardScaler và bộ phân loại thành pipeline."""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import ann, decision_tree, knn, svm


BUILDERS = {
    "DT": decision_tree.configuration,
    "kNN": knn.configuration,
    "SVM": svm.configuration,
    "ANN": ann.configuration,
}


# Lan luot tra ve tung cau hinh thu va pipeline gom StandardScaler cung bo phan loai.
def candidates(algorithm: str, seed=42, smoke=False):
    if algorithm not in BUILDERS:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    configs, factory = BUILDERS[algorithm](seed, smoke)
    for config in configs[:1] if smoke else configs:
        yield config, Pipeline([
            ("scale", StandardScaler()),
            ("classifier", factory(**config)),
        ])
