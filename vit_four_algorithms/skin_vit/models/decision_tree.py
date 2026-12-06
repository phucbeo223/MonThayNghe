"""Cấu hình và siêu tham số của DT."""

from functools import partial
from sklearn.tree import DecisionTreeClassifier


# Khai bao cac cau hinh thu do sau cua cay va so mau toi thieu o moi la.
def configuration(seed=42, smoke=False):
    configs = [
        {"max_depth": 8, "min_samples_leaf": 3},
        {"max_depth": 16, "min_samples_leaf": 3},
        {"max_depth": None, "min_samples_leaf": 5},
    ]
    factory = partial(DecisionTreeClassifier, random_state=seed)
    return configs, factory
