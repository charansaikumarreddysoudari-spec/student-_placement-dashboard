"""
viz.py
------
Plotly figure builders for the dashboard. Kept separate from app.py so
app.py stays focused on layout/state and this stays focused on charts.
"""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px


def confusion_matrix_figure(cm, labels=("Not Placed", "Placed")):
    z = cm
    z_text = [[str(v) for v in row] for row in z]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=[f"Predicted: {l}" for l in labels],
            y=[f"Actual: {l}" for l in labels],
            colorscale="Blues",
            showscale=True,
            text=z_text,
            texttemplate="%{text}",
            textfont={"size": 20},
        )
    )
    fig.update_layout(
        title="Confusion Matrix (Test Set)",
        yaxis_autorange="reversed",
        margin=dict(l=10, r=10, t=50, b=10),
        height=380,
    )
    return fig


def feature_importance_figure(importances):
    imp_sorted = importances.sort_values(ascending=True)
    fig = px.bar(
        x=imp_sorted.values,
        y=imp_sorted.index,
        orientation="h",
        labels={"x": "Importance", "y": "Feature"},
        color=imp_sorted.values,
        color_continuous_scale="Viridis",
    )
    fig.update_layout(
        title="Feature Importance (Random Forest)",
        coloraxis_showscale=False,
        margin=dict(l=10, r=10, t=50, b=10),
        height=420,
    )
    return fig


def probability_gauge(probability: float):
    color = "#2ecc71" if probability >= 0.5 else "#e74c3c"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%"},
            title={"text": "Placement Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 40], "color": "#fdecea"},
                    {"range": [40, 70], "color": "#fff8e1"},
                    {"range": [70, 100], "color": "#e8f8f0"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 3},
                    "thickness": 0.8,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(margin=dict(l=20, r=20, t=60, b=10), height=300)
    return fig


def dataset_distribution_figure(df):
    fig = px.pie(
        df,
        names=df["Placed"].map({1: "Placed", 0: "Not Placed"}),
        title="Placement Distribution in Training Data",
        color_discrete_sequence=["#2ecc71", "#e74c3c"],
        hole=0.45,
    )
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=350)
    return fig


def cgpa_vs_placement_figure(df):
    fig = px.box(
        df,
        x=df["Placed"].map({1: "Placed", 0: "Not Placed"}),
        y="CGPA",
        color=df["Placed"].map({1: "Placed", 0: "Not Placed"}),
        color_discrete_sequence=["#e74c3c", "#2ecc71"],
        labels={"x": "Outcome"},
        title="CGPA Spread by Placement Outcome",
    )
    fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=50, b=10), height=350)
    return fig
