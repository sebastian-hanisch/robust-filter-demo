"""Kalman-Filter und robuste Varianten (Tor, Tor mit Rückfall, Huber), numpy-only. Jede Funktion ist eine Einheit.

Modell: Zustand x = (Position s, Geschwindigkeit v), konstante Geschwindigkeit mit zufälliger Beschleunigung (q in m/s^2); GPS misst s.
"""

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

H_GPS = np.array([1.0, 0.0])
KINDS = ("kf", "gate", "gate_reset", "huber")


def cv_model(dt, q):
    """Übergangsmatrix F und Prozessrauschen Q des Modells mit konstanter Geschwindigkeit und weißem Beschleunigungsrauschen q."""
    F = np.array([[1.0, dt], [0.0, 1.0]])
    Q = q ** 2 * np.array([[dt ** 3 / 3.0, dt ** 2 / 2.0], [dt ** 2 / 2.0, dt]])
    return F, Q


def predict(x, P, F, Q):
    return F @ x, F @ P @ F.T + Q


def innovation(x, P, z, r):
    """Innovation nu = z - h x, ihre Varianz S und das normierte Quadrat NIS = nu^2 / S (bei ehrlichem Filter Chi-Quadrat mit 1 Freiheitsgrad)."""
    S = float(H_GPS @ P @ H_GPS + r)
    nu = float(z - H_GPS @ x)
    return nu, S, nu * nu / S


def update_scalar(x, P, z, r):
    """Korrektur mit der GPS-Messung (Varianz r), Joseph-Form. Gibt (x, P) zurück."""
    S = float(H_GPS @ P @ H_GPS + r)
    K = (P @ H_GPS) / S
    nu = float(z - H_GPS @ x)
    I_KH = np.eye(len(x)) - np.outer(K, H_GPS)
    return x + K * nu, I_KH @ P @ I_KH.T + np.outer(K, K) * r


def gate_threshold(prob):
    """Schwelle für NIS: Quantil `prob` der Chi-Quadrat-Verteilung mit 1 Freiheitsgrad = (Normalquantil zu (1+prob)/2)^2."""
    return NormalDist().inv_cdf((1.0 + prob) / 2.0) ** 2


def huber_scale(nis, c):
    """Faktor, mit dem die Messvarianz vergrößert wird: 1 bis zur Schwelle c (in Standardabweichungen), danach |u|/c (linear wachsend)."""
    return max(1.0, float(np.sqrt(nis)) / c)


@dataclass(frozen=True)
class RobustRun:
    x: np.ndarray          # (T, 2)
    P: np.ndarray          # (T, 2, 2)
    rejected: np.ndarray   # (T,) bool: Messung nicht eingearbeitet
    reset: np.ndarray      # (T,) bool: Filter neu aufgesetzt
    scale: np.ndarray      # (T,) angewendeter Varianzfaktor (nur Huber; sonst 1)


def run_filter(z, dt, q, sigma_z, kind, v_prior_mean, v_prior_std, gate_prob=0.99, huber_c=1.96, reset_after=5):
    """Filter über eine ganze Spur. kind: 'kf' (ohne Schutz), 'gate' (hartes Tor), 'gate_reset' (Tor mit Rückfall), 'huber' (Gewichtung).

    Der erste Messwert wird immer eingearbeitet (der Filter muss irgendwo starten).
    """
    if kind not in KINDS:
        raise ValueError(kind)
    T = len(z)
    F, Q = cv_model(dt, q)
    r = sigma_z ** 2
    thr = gate_threshold(gate_prob)
    x = np.array([z[0], v_prior_mean], float)
    P = np.diag([r, v_prior_std ** 2])
    xs, Ps = np.zeros((T, 2)), np.zeros((T, 2, 2))
    rej, rst, sc = np.zeros(T, bool), np.zeros(T, bool), np.ones(T)
    streak = 0
    for t in range(T):
        if t > 0:
            x, P = predict(x, P, F, Q)
            _, _, nis = innovation(x, P, z[t], r)
            if kind == "kf":
                x, P = update_scalar(x, P, z[t], r)
            elif kind in ("gate", "gate_reset"):
                if nis <= thr:
                    x, P = update_scalar(x, P, z[t], r)
                    streak = 0
                else:
                    rej[t] = True
                    streak += 1
                    if kind == "gate_reset" and streak >= reset_after:
                        x = np.array([z[t], x[1]], float)
                        P = np.diag([r, v_prior_std ** 2])
                        rst[t], streak = True, 0
            else:
                w = huber_scale(nis, huber_c)
                sc[t] = w
                x, P = update_scalar(x, P, z[t], r * w)
        xs[t], Ps[t] = x, P
    return RobustRun(xs, Ps, rej, rst, sc)
