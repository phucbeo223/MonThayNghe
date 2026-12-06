"""Biểu đồ Macro-F1 so sánh bốn thuật toán."""

import numpy as np


# Ve va luu bieu do so sanh Macro-F1 validation va test cua bon thuat toan.
def comparison_plot(frame, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    positions = np.arange(len(frame))
    figure, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    axis.bar(positions - 0.18, frame.validation_macro_f1 * 100, width=0.36, label="Validation", color="#0284c7")
    axis.bar(positions + 0.18, frame.test_macro_f1 * 100, width=0.36, label="Test", color="#0d9488")
    axis.set(xticks=positions, xticklabels=frame.algorithm, ylabel="Macro-F1 (%)", ylim=(0, 100), title="DT / kNN / SVM / ANN — shared frozen ViT features")
    axis.legend()
    axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(destination, dpi=160)
    plt.close(figure)
