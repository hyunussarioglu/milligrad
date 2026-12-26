"""Export the recorded computation graph as Graphviz DOT text."""

import json
from collections import deque
from collections.abc import Mapping

from stdgrad.diagnostics import tensor_stats
from stdgrad.engine import Tensor


def _values(t: Tensor) -> str:
    """Format a small tensor in logical order, including strided views."""
    if t.ndim == 0:
        return f"{t.item():.5g}"
    return "[" + ", ".join(f"{v:.5g}" for v in t._values()) + "]"


def _summaries(node: Tensor) -> tuple[list[str], bool]:
    """Return concise labels and a warning flag for nonfinite elements."""
    stats = tensor_stats(node)
    lines = []
    if stats.count > stats.nonfinite:
        lines.append(f"min={stats.min:.5g} max={stats.max:.5g} mean={stats.mean:.5g}")
    if stats.nonfinite:
        lines.append(f"nonfinite={stats.nonfinite}")
    warning = bool(stats.nonfinite)
    if node.grad is not None:
        grad = tensor_stats(node.grad)
        lines.append(f"grad_norm={grad.norm:.5g}")
        if grad.nonfinite:
            lines.append(f"grad_nonfinite={grad.nonfinite}")
            warning = True
    return lines, warning


def to_dot(output: Tensor, *, names: Mapping[Tensor, str] | None = None,
           show_stats: bool = False, max_nodes: int | None = None) -> str:
    """Return DOT with one node per tensor and one edge per input.

    Optionally map tensors to display names. Values and available gradients
    are shown for up to four elements. Call after backward() to see gradients.
    show_stats scans each displayed tensor for finite min, max and mean,
    adds available gradient L2 norms and highlights NaNs and infinities in red.
    max_nodes limits the graph to the tensors closest to the output, breaking
    ties by input order. Boundary labels count the omitted input slots.
    Graphviz is only needed to render the returned string.
    """
    if not isinstance(output, Tensor):
        raise TypeError("output must be a Tensor")
    if not isinstance(show_stats, bool):
        raise TypeError("show_stats must be a boolean")
    if max_nodes is not None and (type(max_nodes) is not int or max_nodes < 1):
        raise ValueError("max_nodes must be a positive integer or None")
    names = names or {}
    lines = [
        "digraph stdgrad {",
        "  rankdir=LR;",
        ('  node [shape=box, style="rounded,filled", fontname="Helvetica", '
         'fontsize=11, color="#94a3b8", fontcolor="#0f172a"];'),
        ('  edge [fontname="Helvetica", fontsize=10, arrowsize=0.7, '
         'color="#64748b", fontcolor="#475569"];'),
    ]

    # Assign stable IDs on discovery. A shared input is drawn once, even if
    # several operations use it or it occupies both positions in x * x.
    ids = {output: 0}
    pending = deque([output])
    while pending:
        # Keep the original traversal for unrestricted graphs. For a bounded
        # graph, discover each level before spending slots on deeper inputs.
        node = pending.pop() if max_nodes is None else pending.popleft()
        edges = []
        omitted = 0
        for position, parent in enumerate(node._prev, 1):
            if parent not in ids:
                if max_nodes is not None and len(ids) >= max_nodes:
                    omitted += 1
                    continue
                ids[parent] = len(ids)
                pending.append(parent)
            slot = f' [label="{position}"]' if len(node._prev) > 1 else ""
            edges.append(f"  n{ids[parent]} -> n{ids[node]}{slot};")

        if node._op:
            role, color = node._op, "#dbeafe"
        elif node.requires_grad:
            role, color = "Leaf", "#ccfbf1"
        else:
            role, color = "Constant", "#f1f5f9"

        title = f"{names[node]} · {role}" if node in names else role
        label = [title, f"shape={node.shape}"]
        if node.size <= 4:
            label.append(f"value={_values(node)}")
            if node.grad is not None:
                label.append(f"grad={_values(node.grad)}")
        border = ', color="#0f766e", penwidth=2' if node is output else ""
        if show_stats:
            stats, warning = _summaries(node)
            label.extend(stats)
            if warning:
                color = "#fee2e2"
                border = ', color="#b91c1c", penwidth=2'
        if omitted:
            label.append(f"inputs omitted={omitted}")
        # Quote the complete label so names cannot introduce DOT syntax.
        text = json.dumps("\n".join(label), ensure_ascii=False)
        lines.append(f'  n{ids[node]} [label={text}, fillcolor="{color}"{border}];')
        lines.extend(edges)

    lines.append("}")
    return "\n".join(lines)
