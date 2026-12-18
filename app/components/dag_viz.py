"""Interactive Plotly Causal DAG Renderers (zero Graphviz system binary required).

Renders:
  1. `build_domain_dag_figure`: Live domain causal DAG synced to active varying confounders.
  2. `build_discovered_dag_figure`: Exploratory DirectLiNGAM draft DAG (human review required).
"""

from __future__ import annotations

import math
from typing import Dict, List

import plotly.graph_objects as go

ROLE_COLORS: Dict[str, str] = {
    "External Confounder": "#1a73e8",
    "Internal Confounder": "#00897b",
    "Confounder": "#1a73e8",
    "Treatment": "#f9ab00",
    "Outcome": "#d93025",
    "Mediator": "#9aa0a6",
    "Collider": "#9334e6",
    "Discovered Variable": "#5f6368",
}

ROLE_SYMBOLS: Dict[str, str] = {
    "External Confounder": "circle",
    "Internal Confounder": "circle",
    "Confounder": "circle",
    "Treatment": "diamond",
    "Outcome": "square",
    "Mediator": "hexagon",
    "Collider": "x",
    "Discovered Variable": "circle",
}

ROLE_SIZES: Dict[str, int] = {
    "External Confounder": 28,
    "Internal Confounder": 28,
    "Confounder": 28,
    "Treatment": 42,
    "Outcome": 42,
    "Mediator": 28,
    "Collider": 26,
    "Discovered Variable": 30,
}


def _shorten_segment(x0: float, y0: float, x1: float, y1: float, pad_start: float = 0.045, pad_end: float = 0.055):
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-6 or dist <= (pad_start + pad_end):
        return x0, y0, x1, y1
    ux, uy = dx / dist, dy / dist
    return x0 + ux * pad_start, y0 + uy * pad_start, x1 - ux * pad_end, y1 - uy * pad_end


def build_domain_dag_figure(dag_dict: dict) -> go.Figure:
    """Render the active domain causal DAG as an interactive Plotly figure with arrows & hover text."""
    nodes: List[dict] = list(dag_dict.get("nodes", []))
    edges = list(dag_dict.get("edges", []))
    fig = go.Figure()
    if not nodes:
        fig.update_layout(title="No DAG nodes available — re-run pipeline.", height=300)
        return fig

    pos = {str(n["id"]): (float(n.get("x", 0.5)), float(n.get("y", 0.5))) for n in nodes}

    # Draw dashed background lines for excluded mediator/collider links and soft arrows for all edges
    annotations = []
    for edge in edges:
        if isinstance(edge, dict):
            src, tgt, kind = str(edge.get("source", "")), str(edge.get("target", "")), str(edge.get("kind", "confounder"))
        elif isinstance(edge, (list, tuple)) and len(edge) >= 2:
            src, tgt, kind = str(edge[0]), str(edge[1]), "confounder"
        else:
            continue
        if src not in pos or tgt not in pos:
            continue
        x0, y0 = pos[src]
        x1, y1 = pos[tgt]
        sx, sy, tx, ty = _shorten_segment(
            x0,
            y0,
            x1,
            y1,
            pad_start=0.05 if kind != "causal" else 0.065,
            pad_end=0.065 if kind != "causal" else 0.075,
        )

        if kind == "causal":
            color, width, arrow_size, opacity = "#d93025", 3.2, 1.4, 0.95
            fig.add_annotation(
                x=(sx + tx) / 2,
                y=(sy + ty) / 2 + 0.075,
                text="<b>Causal Effect Tested</b>",
                showarrow=False,
                font=dict(size=11, color="#b31412"),
                bgcolor="rgba(255,255,255,0.85)",
            )
        elif kind == "excluded":
            color, width, arrow_size, opacity = "#9aa0a6", 1.5, 1.0, 0.8
            fig.add_scatter(
                x=[sx, tx],
                y=[sy, ty],
                mode="lines",
                line=dict(color="#9aa0a6", width=1.4, dash="dot"),
                hoverinfo="skip",
                showlegend=False,
            )
        else:
            color, width, arrow_size, opacity = "#70757a", 1.2, 0.9, 0.55

        annotations.append(
            dict(
                x=tx,
                y=ty,
                ax=sx,
                ay=sy,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=arrow_size,
                arrowwidth=width if kind != "excluded" else 0.8,
                arrowcolor=color,
                opacity=opacity,
            )
        )

    # Group nodes by role for a crisp clickable legend
    by_role: Dict[str, List[dict]] = {}
    for n in nodes:
        role = str(n.get("role", "Confounder"))
        by_role.setdefault(role, []).append(n)

    for role, r_nodes in by_role.items():
        color = ROLE_COLORS.get(role, "#5f6368")
        symbol = ROLE_SYMBOLS.get(role, "circle")
        size = ROLE_SIZES.get(role, 30)
        xs = [float(n["x"]) for n in r_nodes]
        ys = [float(n["y"]) for n in r_nodes]
        labels = [str(n["label"]).replace("\n", "<br>") for n in r_nodes]
        hovers = [
            f"<b>{str(n['label']).replace(chr(10), ' ')}</b><br>"
            f"<i>Role:</i> {role}<br>"
            f"<i>Column:</i> {n['id']}<br>"
            f"{n.get('description', '')}"
            for n in r_nodes
        ]
        if role in ("External Confounder", "Internal Confounder", "Confounder"):
            text_pos = "top center"
        elif role in ("Mediator", "Collider"):
            text_pos = "bottom center"
        else:
            text_pos = "bottom center"

        fig.add_scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            name=role,
            text=labels,
            textposition=text_pos,
            textfont=dict(size=10.5, color="#202124"),
            hovertext=hovers,
            hoverinfo="text",
            marker=dict(
                size=size,
                color=color,
                symbol=symbol,
                line=dict(color="#ffffff", width=2),
                opacity=0.82 if role in ("Mediator", "Collider") else 0.96,
            ),
        )

    n_active = len(dag_dict.get("active_confounders", []))
    fig.update_layout(
        title=f"Live Domain Causal Map ({n_active} Active Confounders Controlled · Hover any node)",
        annotations=annotations + list(fig.layout.annotations),
        xaxis=dict(visible=False, range=[-0.08, 1.08]),
        yaxis=dict(visible=False, range=[-0.48, 1.30]),
        height=490,
        margin=dict(l=20, r=20, t=55, b=20),
        plot_bgcolor="#fafbfc",
        paper_bgcolor="#ffffff",
        legend=dict(orientation="h", yanchor="bottom", y=-0.06, xanchor="center", x=0.5, font=dict(size=11)),
        hovermode="closest",
    )
    return fig


def build_discovered_dag_figure(disc_dict: dict) -> go.Figure:
    """Render the exploratory DirectLiNGAM auto-discovered draft DAG in a clean left-to-right/circular layout."""
    nodes: List[dict] = list(disc_dict.get("nodes", []))
    edges: List[dict] = list(disc_dict.get("edges", []))
    fig = go.Figure()
    if not nodes or disc_dict.get("status") != "ok":
        reason = disc_dict.get("reason", "No discovered graph available.")
        fig.update_layout(title=f"Exploratory Draft DAG unavailable: {reason}", height=280)
        return fig

    # Arrange nodes along a gentle ellipse using the discovered causal order when available
    order = [str(c) for c in disc_dict.get("causal_order", []) if any(n["id"] == c for n in nodes)]
    remaining = [str(n["id"]) for n in nodes if str(n["id"]) not in order]
    seq = order + remaining
    n_cnt = len(seq)
    pos: Dict[str, tuple[float, float]] = {}
    for idx, nid in enumerate(seq):
        if n_cnt == 1:
            pos[nid] = (0.5, 0.5)
        else:
            x = 0.08 + 0.84 * (idx / (n_cnt - 1))
            y = 0.72 if idx % 2 == 0 else 0.28
            pos[nid] = (x, y)

    annotations = []
    for e in edges:
        src, tgt = str(e.get("source", "")), str(e.get("target", ""))
        w = float(e.get("weight", 0.0))
        if src not in pos or tgt not in pos:
            continue
        x0, y0 = pos[src]
        x1, y1 = pos[tgt]
        sx, sy, tx, ty = _shorten_segment(x0, y0, x1, y1, pad_start=0.055, pad_end=0.065)
        color = "#137333" if w > 0 else "#c5221f"
        width = min(1.2 + abs(w) * 4.5, 4.5)
        annotations.append(
            dict(
                x=tx,
                y=ty,
                ax=sx,
                ay=sy,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.15,
                arrowwidth=width,
                arrowcolor=color,
                opacity=0.82,
            )
        )
        # Compact weight pill at 55% along the arrow
        mx = sx + 0.55 * (tx - sx)
        my = sy + 0.55 * (ty - sy)
        annotations.append(
            dict(
                x=mx,
                y=my,
                text=f"{w:+.2f}",
                showarrow=False,
                font=dict(size=9.5, color=color),
                bgcolor="rgba(255,255,255,0.85)",
            )
        )

    xs = [pos[str(n["id"])][0] for n in nodes]
    ys = [pos[str(n["id"])][1] for n in nodes]
    colors = [ROLE_COLORS.get(str(n.get("role", "")), "#5f6368") for n in nodes]
    labels = [str(n["label"]) for n in nodes]
    hovers = [
        f"<b>{n['label']}</b><br><i>Column:</i> {n['id']}<br>{n.get('description', '')}"
        for n in nodes
    ]
    fig.add_scatter(
        x=xs,
        y=ys,
        mode="markers+text",
        text=labels,
        textposition=["top center" if pos[str(n["id"])][1] >= 0.5 else "bottom center" for n in nodes],
        textfont=dict(size=10.5, color="#202124"),
        hovertext=hovers,
        hoverinfo="text",
        marker=dict(size=32, color=colors, line=dict(color="#ffffff", width=2)),
        showlegend=False,
    )

    n_rows = disc_dict.get("n_rows_sampled", 0)
    min_w = disc_dict.get("min_abs_weight", 0.08)
    fig.update_layout(
        title=(
            f"Exploratory Draft DAG — DirectLiNGAM (n={n_rows:,}, |weight| ≥ {min_w}) · "
            "Green = positive, Red = negative · Human review required"
        ),
        annotations=annotations,
        xaxis=dict(visible=False, range=[-0.06, 1.06]),
        yaxis=dict(visible=False, range=[0.02, 0.98]),
        height=390,
        margin=dict(l=20, r=20, t=55, b=15),
        plot_bgcolor="#fffdf7",
        paper_bgcolor="#ffffff",
        hovermode="closest",
    )
    return fig
