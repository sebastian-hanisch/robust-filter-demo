"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

# Zeitachse: ein Schritt = eine Sekunde, 120 Schritte
DT = 1.0
T_STEPS = 120
N_BURN = 10                       # Einschwingzeit: Kennzahlen zählen erst ab diesem Schritt

# feste Annahmen
V_START_MEAN = 10.0               # mittlere Startgeschwindigkeit in m/s
V_START_STD = 1.0
V_PRIOR_STD = 5.0                 # Vorwissen des Filters über die Startgeschwindigkeit (weit gefasst)
OUTLIER_STD = 80.0                # Streuung eines Ausreißers in m
MANEUVER_START = 60               # Beginn des Manövers (Schritt)
MANEUVER_STEPS = 5                # Dauer des Manövers in Schritten
RESET_AFTER = 5                   # „Tor mit Rückfall“: nach so vielen Ablehnungen in Folge neu aufsetzen
HUBER_C = 1.96                    # Huber-Schwelle in Standardabweichungen der Innovation
FAIL_ERR = 50.0                   # Fahrt gilt als „verloren“, wenn der Endfehler über dieser Grenze liegt (m)

# Reglergrenzen
SIGMA_Z_MIN, SIGMA_Z_MAX, DEFAULT_SIGMA_Z = 3.0, 30.0, 10.0
OUT_MIN, OUT_MAX, DEFAULT_OUT = 0.0, 0.3, 0.05                    # Ausreißeranteil
DV_MIN, DV_MAX, DEFAULT_DV = 0.0, 10.0, 0.0                       # Geschwindigkeitsabnahme beim Manöver in m/s
Q_MIN, Q_MAX, DEFAULT_Q = 0.05, 0.8, 0.3
GATE_CHOICES = (0.9, 0.95, 0.99, 0.999, 0.9999)
DEFAULT_GATE = 0.99
SEED_MAX, DEFAULT_SEED = 999999, 35

# feste Instanzen für alle Sweeps: nie ein einzelner Seed als Befund
SWEEP_SEEDS = tuple(range(100000, 100040))
OUT_SWEEP = (0.0, 0.02, 0.05, 0.1, 0.2)
DV_SWEEP = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)

KINDS = ("kf", "gate", "gate_reset", "huber")
KIND_LABELS = {"kf": "Kalman-Filter (ohne Schutz)", "gate": "Hartes Tor", "gate_reset": "Tor mit Rückfall", "huber": "Huber-Gewichtung"}

COLOR_TRUTH = "#2F6B65"
COLOR_RAW = "rgba(150,150,150,0.8)"
COLORS = {"kf": "#7a7a7a", "gate": "#b04a4a", "gate_reset": "#c97b2a", "huber": "#4c78a8"}
COLOR_OUTLIER = "#b04a4a"

PRESETS = {
    "Standard (Voreinstellung)": {"sz": DEFAULT_SIGMA_Z, "out": DEFAULT_OUT, "dv": DEFAULT_DV, "q": DEFAULT_Q, "gate": DEFAULT_GATE, "seed": DEFAULT_SEED},
    "Viele Ausreißer": {"sz": DEFAULT_SIGMA_Z, "out": 0.2, "dv": DEFAULT_DV, "q": DEFAULT_Q, "gate": DEFAULT_GATE, "seed": DEFAULT_SEED},
    "Bremsmanöver, keine Ausreißer": {"sz": DEFAULT_SIGMA_Z, "out": 0.0, "dv": 8.0, "q": DEFAULT_Q, "gate": DEFAULT_GATE, "seed": DEFAULT_SEED},
    "Bremsmanöver und Ausreißer": {"sz": DEFAULT_SIGMA_Z, "out": 0.05, "dv": 8.0, "q": DEFAULT_Q, "gate": DEFAULT_GATE, "seed": DEFAULT_SEED},
}
PRESET_HELP = {
    "Standard (Voreinstellung)": "5 % der GPS-Messungen sind Ausreißer mit 80 m Streuung, gleichmäßige Fahrt.",
    "Viele Ausreißer": "Jede fünfte GPS-Messung ist ein Ausreißer.",
    "Bremsmanöver, keine Ausreißer": "Das Fahrzeug bremst bei Sekunde 60 binnen 5 s um 8 m/s ab: für das Modell mit konstanter Geschwindigkeit ein Ausreißer-Verdacht, in Wahrheit echt. Auf dieser Fahrt behält auch das harte Tor die Spur; über 40 feste Fahrten verliert es sie in 60 % (Experiment 2).",
    "Bremsmanöver und Ausreißer": "Beides zugleich: echte Abweichung und falsche Messungen müssen auseinandergehalten werden. Auf dieser Fahrt behält auch das harte Tor die Spur; über 40 feste Fahrten verliert es sie in 65 % (Experiment 2).",
}
