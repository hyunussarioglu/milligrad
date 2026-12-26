"""Standalone SVG learning curves for supervised training runs."""

from stdgrad._state import finite_number, nonnegative
from stdgrad.training import History

_METRICS = {
    "loss": "Loss", "accuracy": "Accuracy", "precision": "Precision",
    "recall": "Recall", "f1_score": "F1 score", "lr": "Learning rate",
}


def plot_history(history: History, *, metric: str = "loss") -> str:
    """Return an SVG of a fit history, including any restored epochs.

    Choose loss, accuracy, precision, recall, f1_score or lr. Classification
    scores use percentages. The learning rate is the one at the start of
    each epoch. Other metrics include validation when available.
    Save the returned text to a UTF-8 .svg file to view it in a browser.
    """
    if not isinstance(history, History):
        raise TypeError("history must be a History returned by fit()")
    if not isinstance(metric, str) or metric not in _METRICS:
        raise ValueError(f"Choose a metric from {', '.join(_METRICS)}")
    if not history.epochs:
        raise ValueError("Cannot plot an empty history. Run fit() for at least one epoch.")

    epochs: list[int] = []
    for row in history.epochs:
        epoch = row.get("epoch") if isinstance(row, dict) else None
        if type(epoch) is not int or epoch <= (epochs[-1] if epochs else 0):
            raise ValueError("History must have strictly increasing positive integer epochs")
        epochs.append(epoch)

    score = metric not in ("loss", "lr")
    validate = nonnegative if metric == "lr" else finite_number
    series = {"Training": "lr" if metric == "lr" else f"train_{metric}"}
    if metric != "lr" and any(f"val_{metric}" in row for row in history.epochs):
        series["Validation"] = f"val_{metric}"
    curves: dict[str, list[float]] = {}
    for name, key in series.items():
        values = []
        for epoch, row in zip(epochs, history.epochs):
            if key not in row:
                raise ValueError(f"Missing {key} at epoch {epoch}. Choose a recorded metric.")
            value = validate(row[key], f"{key} at epoch {epoch}")
            if score and not 0 <= value <= 1:
                raise ValueError(f"{key} at epoch {epoch} must be between 0 and 1")
            values.append(value)
        curves[name] = values
    return _chart(_METRICS[metric], epochs, curves, score)


def _chart(title: str, epochs: list[int], curves: dict[str, list[float]], score: bool) -> str:
    # Keep zero on the axis. Scale before subtracting so even opposite
    # finite extremes cannot overflow the range used for coordinates.
    low = min(min(values) for values in curves.values())
    high = max(max(values) for values in curves.values())
    scale = 1.0 if score else max(abs(low), abs(high)) or 1.0
    bottom = -1 if low < 0 else 0
    top = 0 if high <= 0 and low < 0 else 1
    first, last = epochs[0], epochs[-1]

    def x(epoch: int) -> float:
        return 88 + 576 * ((epoch - first) / (last - first) if last != first else 0.5)

    def y(value: float) -> float:
        return 286 - 200 * ((value / scale - bottom) / (top - bottom))

    def label(value: float) -> str:
        return f"{value:.1%}" if score else f"{value:.4g}"

    description = " ".join(
        f"{name} started at {label(values[0])} and ended at {label(values[-1])}."
        for name, values in curves.items()
    )
    period = f"Epoch {first}" if first == last else f"Epochs {first}–{last}"
    svg = [
        ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 704 352" role="img" '
         'font-family="system-ui, sans-serif" font-size="13" fill="#475569">'),
        f'<title>{title} by epoch</title><desc>{period}. {description}</desc>',
        '<rect width="704" height="352" fill="white"/>',
        f'<text x="24" y="32" font-size="22" font-weight="600" fill="#0f172a">{title}</text>',
        f'<text x="24" y="54">{period}</text>',
    ]
    for i in range(5):
        tick = scale * (bottom + (top - bottom) * i / 4)
        tick_label = f"{tick:.0%}" if score else f"{tick:.3g}"
        level = 286 - 50 * i
        svg.append(f'<path d="M88 {level}H664" stroke="#dce3eb"/>')
        svg.append(f'<text x="76" y="{level + 4}" text-anchor="end">{tick_label}</text>')

    intervals = min(6, last - first)
    for i in range(intervals + 1):
        tick_epoch = first + round(i * (last - first) / intervals) if intervals else first
        svg.append(f'<text x="{x(tick_epoch):.2f}" y="311" text-anchor="middle">{tick_epoch}</text>')
    svg.append('<text x="376" y="337" text-anchor="middle">Epoch</text>')

    for index, (name, values) in enumerate(curves.items()):
        validation = name == "Validation"
        color = "#b74710" if validation else "#08776d"
        dash = ' stroke-dasharray="7 5"' if validation else ""
        left = 676 - 154 * (len(curves) - index)
        svg.append(f'<path d="M{left} 27h26" stroke="{color}" stroke-width="3"{dash}/>')
        svg.append(f'<text x="{left + 34}" y="32">Final {name.lower()}</text>')
        svg.append(f'<text x="{left + 34}" y="55" font-size="18" font-weight="600" '
                   f'fill="{color}">{label(values[-1])}</text>')
        points = " ".join(f"{x(e):.2f},{y(v):.2f}" for e, v in zip(epochs, values))
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                   f'stroke-width="2.5" stroke-linejoin="round"{dash}/>')
        # Avoid obscuring long curves with overlapping markers.
        for i in (range(len(epochs)) if len(epochs) <= 30 else (0, -1)):
            svg.append(f'<circle cx="{x(epochs[i]):.2f}" cy="{y(values[i]):.2f}" '
                       f'r="{3 if validation else 5}" fill="{color}" stroke="white">'
                       f'<title>{name}, epoch {epochs[i]}: {label(values[i])}</title></circle>')
    svg.append("</svg>")
    return "\n".join(svg)
