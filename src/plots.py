"""Render plots from persisted detector scores and frozen decision rules."""

from pathlib import Path

from src.error_analysis import read_scored_output


def plot_scored_output(source: Path, output: Path) -> Path:
    """Plot score distributions and, where labels are available, the confusion matrix."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from src.evaluate import apply_threshold, evaluate_scores

    scores, rule, records = read_scored_output(source)
    predictions = apply_threshold(scores, rule)
    figure = Figure(figsize=(10 if records else 6, 4), layout="constrained")
    FigureCanvasAgg(figure)
    distribution = figure.add_subplot(1, 2 if records else 1, 1)
    labels = ("Human", "Machine")
    for prediction, label in enumerate(labels):
        values = [row.score for row in scores if predictions[row.id] == prediction]
        if values:
            distribution.hist(values, bins=20, range=(0, 1), alpha=0.65, label=f"Predicted {label}")
    if rule.mode == "threshold":
        distribution.axvline(rule.value, color="#262626", linestyle="--", label="Frozen cutoff")
    title = "Score distribution" if rule.mode == "threshold" else "Score distribution (reject all)"
    distribution.set(title=title, xlabel="Machine score", ylabel="Records", xlim=(0, 1))
    if scores:
        distribution.legend()

    if records is not None:
        matrix = evaluate_scores(scores, records, rule).metrics["confusion_matrix"]
        confusion = figure.add_subplot(1, 2, 2)
        confusion.imshow(matrix, cmap="Blues")
        for actual, row in enumerate(matrix):
            for prediction, count in enumerate(row):
                confusion.text(prediction, actual, str(count), ha="center", va="center", color="#111")
        confusion.set(
            title="Confusion matrix", xlabel="Predicted", ylabel="Actual",
            xticks=(0, 1), xticklabels=labels, yticks=(0, 1), yticklabels=labels,
        )
    figure.savefig(output, dpi=150)
    return output
