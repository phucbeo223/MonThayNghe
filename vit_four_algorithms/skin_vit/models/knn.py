"""Cấu hình và siêu tham số của kNN."""

from functools import partial
from sklearn.neighbors import KNeighborsClassifier


# Tao cac cau hinh kNN voi 3, 7 hoac 15 lang gieng, bo phieu theo khoang cach.
def configuration(seed=42, smoke=False):
    configs = [{"n_neighbors": k, "weights": "distance"} for k in (3, 7, 15)]
    factory = partial(KNeighborsClassifier, n_jobs=1)
    return configs, factory
