"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import rbf_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=70), legend=dict(orientation="h", y=-0.3), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _maneuver_rect(fig, settings):
    if settings.dv > 0:
        fig.add_vrect(x0=C.MANEUVER_START, x1=C.MANEUVER_START + C.MANEUVER_STEPS, fillcolor="rgba(120,120,120,0.15)", line_width=0,
                      annotation_text="Manöver", annotation_position="top left")


def build_error_chart(a):
    """Positionsfehler der vier Filter über die Zeit (Betrag nicht, mit Vorzeichen)."""
    t = a.track.t
    fig = go.Figure()
    for k in C.KINDS:
        fig.add_trace(go.Scatter(x=t, y=a.err[k], mode="lines", line=dict(color=C.COLORS[k], width=3 if k in ("huber", "gate_reset") else 2,
                                                                           dash="dot" if k == "kf" else "solid"), name=C.KIND_LABELS[k],
                                 hovertemplate="t = %{x:.0f} s: %{y:.1f} m<extra>" + C.KIND_LABELS[k] + "</extra>"))
    _maneuver_rect(fig, a.settings)
    fig.update_xaxes(title_text="Zeit (s)")
    fig.update_yaxes(title_text="Positionsfehler (m)")
    return _base(fig)


def build_measurement_chart(a):
    """GPS-Fehler jeder Messung (z - wahre Position): echte Ausreißer rot, vom Tor abgelehnte mit Kreuz."""
    t = a.track.t
    e = a.track.z - a.track.s
    out = a.track.outlier
    rej = a.runs["gate_reset"].rejected
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t[~out], y=e[~out], mode="markers", marker=dict(color=C.COLOR_RAW, size=6), name="echte Messung"))
    fig.add_trace(go.Scatter(x=t[out], y=e[out], mode="markers", marker=dict(color=C.COLOR_OUTLIER, size=9, symbol="diamond"), name="Ausreißer"))
    fig.add_trace(go.Scatter(x=t[rej], y=e[rej], mode="markers", marker=dict(color="rgba(0,0,0,0)", size=15, line=dict(color="#333", width=2), symbol="x"),
                             name="vom Tor abgelehnt"))
    _maneuver_rect(fig, a.settings)
    fig.update_xaxes(title_text="Zeit (s)")
    fig.update_yaxes(title_text="GPS-Fehler der Messung (m)")
    return _base(fig, 320)


def _kind_traces(fig, xs, rows, key_fn, field):
    for k in C.KINDS:
        fig.add_trace(go.Scatter(x=xs, y=[key_fn(r)[k][field] for r in rows], mode="lines+markers",
                                 line=dict(color=C.COLORS[k], width=3 if k in ("huber", "gate_reset") else 2, dash="dot" if k == "kf" else "solid"),
                                 name=C.KIND_LABELS[k]))


def build_outlier_sweep(rows):
    fig = go.Figure()
    _kind_traces(fig, [100 * r["out"] for r in rows], rows, lambda r: r, "rmse")
    fig.update_xaxes(title_text="Ausreißeranteil (%)")
    fig.update_yaxes(title_text="Positionsfehler, RMSE (m)")
    return _base(fig)


def build_maneuver_sweep(rows, dirty):
    fig = go.Figure()
    key = "dirty" if dirty else "clean"
    _kind_traces(fig, [r["dv"] for r in rows], rows, lambda r: r[key], "rmse")
    fig.update_xaxes(title_text="Geschwindigkeitsabnahme beim Manöver (m/s)")
    fig.update_yaxes(title_text="Positionsfehler, RMSE (m, logarithmisch)", type="log")
    return _base(fig)


def build_gate_sweep(rows):
    xs = [f"{100 * r['g']:g} %".replace(".", ",") for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=[r["hard"]["rmse"] for r in rows], mode="lines+markers", line=dict(color=C.COLORS["gate"], width=2),
                             name=C.KIND_LABELS["gate"]))
    fig.add_trace(go.Scatter(x=xs, y=[r["reset"]["rmse"] for r in rows], mode="lines+markers", line=dict(color=C.COLORS["gate_reset"], width=3),
                             name=C.KIND_LABELS["gate_reset"]))
    fig.update_xaxes(title_text="Anteil echter Messungen, den das Tor durchlässt", type="category")
    fig.update_yaxes(title_text="Positionsfehler, RMSE (m, logarithmisch)", type="log")
    return _base(fig)
