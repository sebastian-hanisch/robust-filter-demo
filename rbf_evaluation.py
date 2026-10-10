"""Kennzahlen, Verdikte und Sweeps über die festen Instanzen (SWEEP_SEEDS)."""

from dataclasses import dataclass, replace

import numpy as np

import rbf_algorithm as A
import rbf_constants as C
import rbf_scenario as S


@dataclass(frozen=True)
class Settings:
    sigma_z: float = C.DEFAULT_SIGMA_Z      # GPS-Rauschen (auch die Annahme des Filters) in m
    out_share: float = C.DEFAULT_OUT        # Anteil der Ausreißer
    dv: float = C.DEFAULT_DV                # Geschwindigkeitsabnahme beim Manöver in m/s
    q: float = C.DEFAULT_Q                  # Beschleunigungsrauschen (Wahrheit UND Annahme des Filters)
    gate: float = C.DEFAULT_GATE            # Tor: Anteil echter Messungen, den das Tor durchlassen soll
    seed: int = C.DEFAULT_SEED


@dataclass(frozen=True)
class Analysis:
    settings: Settings
    track: S.Track
    runs: dict                 # kind -> RobustRun
    err: dict                  # kind -> (T,) Positionsfehler
    rmse: dict                 # kind -> RMSE ab N_BURN über alle Schritte
    lost: dict                 # kind -> bool: Endfehler über FAIL_ERR
    n_rejected: dict           # kind -> Anzahl nicht eingearbeiteter Messungen
    n_true_out: int            # Anzahl echter Ausreißer
    caught: dict               # kind -> Anzahl abgelehnter echter Ausreißer
    false_rej: dict            # kind -> Anzahl abgelehnter echter Messungen


def run_all(settings, kinds=C.KINDS):
    tr = S.simulate(settings.seed, settings.sigma_z, settings.q, settings.out_share, settings.dv)
    runs = {k: A.run_filter(tr.z, C.DT, settings.q, settings.sigma_z, k, C.V_START_MEAN, C.V_PRIOR_STD, settings.gate, C.HUBER_C, C.RESET_AFTER)
            for k in kinds}
    return tr, runs


def analyse(settings):
    tr, runs = run_all(settings)
    sl = slice(C.N_BURN, None)
    err = {k: run.x[:, 0] - tr.s for k, run in runs.items()}
    rmse = {k: float(np.sqrt(np.mean(e[sl] ** 2))) for k, e in err.items()}
    lost = {k: bool(abs(e[-1]) > C.FAIL_ERR) for k, e in err.items()}
    nrej = {k: int(run.rejected.sum()) for k, run in runs.items()}
    caught = {k: int((run.rejected & tr.outlier).sum()) for k, run in runs.items()}
    false_rej = {k: int((run.rejected & ~tr.outlier).sum()) for k, run in runs.items()}
    return Analysis(settings, tr, runs, err, rmse, lost, nrej, int(tr.outlier.sum()), caught, false_rej)


# --- Sweeps ---------------------------------------------------------------------------------------------------------------------------------

def _over_seeds(settings):
    return [analyse(replace(settings, seed=s)) for s in C.SWEEP_SEEDS]


def _summary(results):
    """Median-RMSE und Anteil verlorener Fahrten je Filterart."""
    return {k: {"rmse": float(np.median([a.rmse[k] for a in results])), "lost": float(np.mean([a.lost[k] for a in results]))} for k in C.KINDS}


def sweep_outliers(settings):
    """Ausreißeranteil variieren (Manöver aus der Seitenleiste)."""
    return [{"out": p, **_summary(_over_seeds(replace(settings, out_share=p)))} for p in C.OUT_SWEEP]


def sweep_maneuver(settings):
    """Manöverstärke variieren: ohne Ausreißer und mit dem Ausreißeranteil der Seitenleiste."""
    rows = []
    for dv in C.DV_SWEEP:
        rows.append({"dv": dv, "clean": _summary(_over_seeds(replace(settings, dv=dv, out_share=0.0))),
                     "dirty": _summary(_over_seeds(replace(settings, dv=dv)))})
    return rows


def sweep_gate(settings):
    """Torbreite variieren bei Ausreißern UND Manöver: das Dilemma von zu engem und zu weitem Tor (feste Anordnung: 5 % Ausreißer, 6 m/s Manöver)."""
    base = replace(settings, out_share=0.05, dv=6.0)
    rows = []
    for g in C.GATE_CHOICES:
        res = [analyse(replace(base, gate=g, seed=s)) for s in C.SWEEP_SEEDS]
        rows.append({
            "g": g,
            "hard": {"rmse": float(np.median([a.rmse["gate"] for a in res])), "lost": float(np.mean([a.lost["gate"] for a in res]))},
            "reset": {"rmse": float(np.median([a.rmse["gate_reset"] for a in res])), "lost": float(np.mean([a.lost["gate_reset"] for a in res]))},
            "false_rej": float(np.mean([a.false_rej["gate_reset"] for a in res])),
            "caught": float(np.mean([a.caught["gate_reset"] / a.n_true_out if a.n_true_out else 1.0 for a in res])),
        })
    return rows
