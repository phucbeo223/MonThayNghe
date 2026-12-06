"""Cấu hình và siêu tham số của SVM."""

from functools import partial
from sklearn.svm import SVC


# Tao cac cau hinh SVM dung kernel RBF va thu ba gia tri C.
def configuration(seed=42, smoke=False):
    configs = [{"C": c, "gamma": "scale"} for c in (0.1, 1.0, 10.0)]
    factory = partial(SVC, kernel="rbf", probability=False, cache_size=512)
    return configs, factory
