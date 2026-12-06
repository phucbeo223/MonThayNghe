"""Cấu hình và siêu tham số của ANN."""

from functools import partial
from sklearn.neural_network import MLPClassifier


# Tao cac cau hinh MLP de thu so tang an, so neuron va muc phat trong so alpha.
def configuration(seed=42, smoke=False):
    configs = [
        {"hidden_layer_sizes": (128,), "alpha": 0.0001},
        {"hidden_layer_sizes": (128,), "alpha": 0.01},
        {"hidden_layer_sizes": (128, 64), "alpha": 0.001},
    ]
    factory = partial(MLPClassifier,
        random_state=seed, max_iter=5 if smoke else 200,
        early_stopping=False, n_iter_no_change=15, batch_size="auto",
        learning_rate_init=0.001,
    )
    return configs, factory
