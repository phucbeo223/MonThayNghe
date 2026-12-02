"""Cấu hình và siêu tham số của DT."""

from functools import partial
from sklearn.tree import DecisionTreeClassifier


def configuration(seed=42, smoke=False):
    configs = [
        {"max_depth": 8, "min_samples_leaf": 3},
        {"max_depth": 16, "min_samples_leaf": 3},
        {"max_depth": None, "min_samples_leaf": 5},
    ]
    factory = partial(DecisionTreeClassifier, random_state=seed)
    return configs, factory
