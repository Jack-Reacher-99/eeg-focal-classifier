"""
charts.py  -  the interactive charts of the EEG Insight dashboard (made with Plotly).

Plotly charts can be zoomed, panned and hovered in the browser, which makes them
friendlier than still images. app.py imports these functions:
    from dashboard.charts import signal_chart, pushes_chart, ...

Colours (checked for colour-blind safety):
    warm red  #e0533d = "towards focal"
    blue      #2f6fd6 = "towards non-focal"
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

FOCAL = "#e0533d"
NONFOCAL = "#2f6fd6"
INK = "#0f172a"
MUTED = "#64748b"
GRID = "#eef0f4"
BRAND = "#4f46e5"
FONT = dict(family="Inter, system-ui, sans-serif", size=13, color=INK)


def _style(fig, height):
    """Shared clean look: white background, light grid, no clutter."""
    fig.update_layout(
        height=height, font=FONT, paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=10, r=10, t=30, b=10), showlegend=False,
        hoverlabel=dict(bgcolor="white", font_size=13, font_family="Inter"),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#cbd5e1")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#cbd5e1")
    return fig


def signal_chart(x, y, fs):
    """Both EEG channels, one above the other, sharing the time axis.
    A small overview slider under the chart lets you pick any part of the 20 seconds."""
    t = np.arange(len(x)) / fs
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Channel X", "Channel Y"))
    for row, values in ((1, x), (2, y)):
        fig.add_trace(go.Scatter(
            x=t, y=values, mode="lines", line=dict(width=1.1, color="#334155"),
            hovertemplate="%{x:.2f} s<br>%{y:.1f} µV<extra></extra>"), row=row, col=1)
        fig.update_yaxes(title_text="µV", row=row, col=1)
    fig.update_xaxes(title_text="Time (seconds)", row=2, col=1,
                     rangeslider=dict(visible=True, thickness=0.08, bgcolor="#f1f3f9",
                                                 bordercolor="#e2e8f0", borderwidth=1))
    fig.update_xaxes(range=[0, min(5, t[-1])])           # start zoomed in on the first 5 s
    _style(fig, 470)
    fig.update_annotations(font=dict(size=13, color=MUTED), x=0, xanchor="left")
    return fig


def pushes_chart(shap_row, labels, n=10):
    """The n strongest pushes. Bars to the right push towards focal, to the left towards non-focal."""
    order = np.argsort(-np.abs(shap_row))[:n][::-1]       # biggest at the top
    values = shap_row[order]
    names = [labels[i] for i in order]
    colours = [FOCAL if v > 0 else NONFOCAL for v in values]
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h", marker=dict(color=colours, cornerradius=4),
        text=[f"{v:+.2f}" for v in values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>push %{x:+.2f}<extra></extra>"))
    lim = float(np.abs(values).max()) * 1.35 + 0.05
    fig.update_xaxes(range=[-lim, lim], title_text="◀ towards non-focal      push      towards focal ▶",
                     title_font=dict(size=12, color=MUTED))
    fig.add_vline(x=0, line_color="#94a3b8", line_width=1)
    return _style(fig, 60 + 34 * n)


def group_chart(groups):
    """Share of the model's reliance per feature group (horizontal bars, one colour)."""
    g = groups.sort_values("share_percent")
    fig = go.Figure(go.Bar(
        x=g["share_percent"], y=g["group"], orientation="h",
        marker=dict(color=BRAND, cornerradius=4),
        text=[f"{v:.0f}%" for v in g["share_percent"]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.update_xaxes(range=[0, g["share_percent"].max() * 1.2], title_text="share of importance (%)",
                     title_font=dict(size=12, color=MUTED))
    return _style(fig, 290)


def model_comparison_chart(results, best_name):
    """Macro F1 of every model on the test set; the chosen model is highlighted."""
    r = results.sort_values("f1_macro")
    colours = [BRAND if m == best_name else "#c7cbe0" for m in r["model"]]
    fig = go.Figure(go.Bar(
        x=r["f1_macro"], y=r["model"], orientation="h", marker=dict(color=colours, cornerradius=4),
        text=[f"{v:.3f}" for v in r["f1_macro"]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>macro F1 %{x:.3f}<extra></extra>"))
    fig.update_xaxes(range=[0, 1.08], title_text="macro F1 on the test set (higher is better)",
                     title_font=dict(size=12, color=MUTED))
    return _style(fig, 300)


def confusion_chart(tn, fp, fn, tp):
    """2x2 confusion matrix with plain words in each cell."""
    z = [[tn, fp], [fn, tp]]
    words = [[f"<b>{tn}</b><br>correct non-focal", f"<b>{fp}</b><br>false alarm"],
             [f"<b>{fn}</b><br>missed focal", f"<b>{tp}</b><br>correct focal"]]
    fig = go.Figure(go.Heatmap(
        z=z, x=["model: non-focal", "model: focal"], y=["truly non-focal", "truly focal"],
        colorscale=[[0, "#eef0fb"], [1, "#4f46e5"]], showscale=False,
        hovertemplate="%{y}, %{x}: %{z}<extra></extra>", xgap=4, ygap=4))
    fig.update_yaxes(autorange="reversed")
    # Write the words in each cell: white on the dark (big) cells, dark on the light ones
    big = max(tn, fp, fn, tp) / 2
    for row in range(2):
        for col in range(2):
            fig.add_annotation(x=col, y=row, text=words[row][col], showarrow=False,
                               font=dict(size=14, color="white" if z[row][col] > big else INK))
    return _style(fig, 300)
