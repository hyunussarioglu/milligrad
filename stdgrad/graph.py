"""Export the recorded computation graph as Graphviz DOT text."""

import json
from itertools import product
from typing import Mapping

from stdgrad.engine import Tensor


def _values(t: Tensor) -> str:
    """Format a small tensor in logical order, including strided views."""
    if t.ndim == 0:
        return f"{t.item():.5g}"
    if t.size == 0:
        return "[]"
    indices = product(*(range(d) for d in t.shape))
    values = (t.storage[t._get_physical_index(i)] for i in indices)
    return "[" + ", ".join(f"{v:.5g}" for v in values) + "]"


def to_dot(output: Tensor, *, names: Mapping[Tensor, str] | None = None) -> str:
    """Return DOT with one node per tensor and one edge per input.

    Optionally map tensors to display names. Values and available gradients
    are shown for up to four elements. Call after backward() to see gradients.
    Graphviz is only needed to render the returned string.
    """
    if not isinstance(output, Tensor):
        raise TypeError("output must be a Tensor")
    names = names or {}
    lines = [
        "digraph stdgrad {",
        "  rankdir=LR;",
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", '
        'fontsize=11, color="#94a3b8", fontcolor="#0f172a"];',
        '  edge [fontname="Helvetica", fontsize=10, arrowsize=0.7, '
        'color="#64748b", fontcolor="#475569"];',
    ]

    # Assign stable IDs on discovery. A shared input is drawn once, even if
    # several operations use it or it occupies both positions in x * x.
    ids = {output: 0}
    stack = [output]
    while stack:
        node = stack.pop()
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
        # Quote the complete label so names cannot introduce DOT syntax.
        text = json.dumps("\n".join(label), ensure_ascii=False)
        border = ', color="#0f766e", penwidth=2' if node is output else ""
        lines.append(f'  n{ids[node]} [label={text}, fillcolor="{color}"{border}];')

        for position, parent in enumerate(node._prev, 1):
            if parent not in ids:
                ids[parent] = len(ids)
                stack.append(parent)
            slot = f' [label="{position}"]' if len(node._prev) > 1 else ""
            lines.append(f"  n{ids[parent]} -> n{ids[node]}{slot};")

    lines.append("}")
    return "\n".join(lines)
