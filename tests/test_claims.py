"""Jede Zahl aus dem README, nachgerechnet über dieselben Auswertungsfunktionen wie die App (Median bzw. Anteil über SWEEP_SEEDS).

Plattformrobust: Bänder statt exakter Werte (CI installiert neueste numpy/scipy)."""

from dataclasses import replace

import pytest

import rbf_constants as C
import rbf_evaluation as ev
import rbf_scenario as S


@pytest.fixture(scope="module")
def outlier_rows():
    return {round(r["out"], 2): r for r in ev.sweep_outliers(ev.Settings())}


@pytest.fixture(scope="module")
def maneuver_rows():
    return {r["dv"]: r for r in ev.sweep_maneuver(ev.Settings())}


@pytest.fixture(scope="module")
def gate_rows():
    return {r["g"]: r for r in ev.sweep_gate(ev.Settings())}


def test_standard_track_numbers():
    a = ev.analyse(ev.Settings())
    assert a.rmse["kf"] == pytest.approx(6.8, abs=0.8) and a.rmse["huber"] == pytest.approx(5.3, abs=0.8)
    assert (a.n_true_out, a.caught["gate_reset"], a.false_rej["gate_reset"]) == (6, 5, 3)
    assert not any(a.lost.values())


def test_protection_pays_off_with_outliers_and_costs_a_little_without(outlier_rows):
    r0, r5, r20 = outlier_rows[0.0], outlier_rows[0.05], outlier_rows[0.2]
    assert r0["kf"]["rmse"] == pytest.approx(4.5, abs=0.5)
    assert r0["gate"]["rmse"] > r0["kf"]["rmse"] and r0["gate"]["rmse"] == pytest.approx(4.8, abs=0.5)
    assert r5["kf"]["rmse"] == pytest.approx(9.0, abs=1.0) and r5["gate"]["rmse"] == pytest.approx(4.8, abs=0.5)
    assert r20["kf"]["rmse"] == pytest.approx(15.2, abs=1.5) and r20["gate"]["rmse"] == pytest.approx(5.8, abs=0.6)
    assert r20["huber"]["rmse"] == pytest.approx(7.0, abs=0.8)
    assert r20["gate"]["rmse"] < r20["huber"]["rmse"] < r20["kf"]["rmse"]


def test_hard_gate_loses_the_track_in_a_real_maneuver(maneuver_rows):
    r8, r10 = maneuver_rows[8.0]["clean"], maneuver_rows[10.0]["clean"]
    assert r8["gate"]["rmse"] > 50.0 and r8["gate"]["lost"] == pytest.approx(0.6, abs=0.15)
    assert r10["gate"]["lost"] > 0.8
    for k in ("kf", "gate_reset", "huber"):
        assert r8[k]["lost"] == 0.0 and r10[k]["lost"] == 0.0


def test_reset_and_huber_survive_the_maneuver_at_a_price(maneuver_rows):
    r8 = maneuver_rows[8.0]["clean"]
    assert r8["kf"]["rmse"] == pytest.approx(7.4, abs=0.8)
    assert r8["gate_reset"]["rmse"] == pytest.approx(10.0, abs=1.2)
    assert r8["huber"]["rmse"] == pytest.approx(8.0, abs=0.8)
    assert r8["kf"]["rmse"] < r8["huber"]["rmse"] < r8["gate_reset"]["rmse"]


def test_with_outliers_and_maneuver_huber_is_best(maneuver_rows):
    d8 = maneuver_rows[8.0]["dirty"]
    assert d8["huber"]["rmse"] == pytest.approx(8.5, abs=0.9)
    assert d8["huber"]["rmse"] < d8["gate_reset"]["rmse"] and d8["huber"]["rmse"] < d8["kf"]["rmse"]
    assert d8["gate"]["lost"] > 0.4


def test_narrow_gate_loses_the_track_wide_gate_misses_outliers(gate_rows):
    tight, mid, wide = gate_rows[0.9], gate_rows[0.99], gate_rows[0.9999]
    assert tight["hard"]["lost"] == pytest.approx(0.78, abs=0.15) and tight["hard"]["rmse"] > 50.0
    assert tight["false_rej"] == pytest.approx(19.0, abs=4.0)
    assert tight["reset"]["rmse"] == pytest.approx(9.5, abs=1.2) and tight["reset"]["lost"] == 0.0
    assert mid["hard"]["lost"] == pytest.approx(0.2, abs=0.15)
    assert wide["hard"]["lost"] == 0.0 and wide["reset"]["rmse"] == pytest.approx(6.5, abs=0.7)
    assert wide["caught"] == pytest.approx(0.60, abs=0.1) and tight["caught"] == pytest.approx(0.77, abs=0.1)
    assert wide["caught"] < tight["caught"]


def test_hard_gate_numbers_at_the_narrowest_and_widest_gate():
    """README, Torbreite: die 56 Ablehnungen und 82 % / 60 % gefangene Ausreißer gelten für das harte Tor."""
    base = ev.Settings(out_share=0.05, dv=6.0)
    for gate, false_rej, caught in ((0.9, 56.2, 0.82), (0.9999, 0.15, 0.60)):
        res = [ev.analyse(replace(base, gate=gate, seed=s)) for s in C.SWEEP_SEEDS]
        assert sum(a.false_rej["gate"] for a in res) / len(res) == pytest.approx(false_rej, abs=4.0 if gate == 0.9 else 0.1)
        assert sum(a.caught["gate"] / a.n_true_out for a in res) / len(res) == pytest.approx(caught, abs=0.05)


def test_braking_deviation_grows_over_the_first_seconds():
    """README, Dilemma: Rückstand gegenüber gleicher Geschwindigkeit nach 1, 5 und 10 s beim Bremsen um 8 m/s."""
    with_braking = S.simulate(C.DEFAULT_SEED, 10.0, 0.3, 0.0, 8.0)
    without = S.simulate(C.DEFAULT_SEED, 10.0, 0.3, 0.0, 0.0)
    behind = [without.s[C.MANEUVER_START + k] - with_braking.s[C.MANEUVER_START + k] for k in (1, 5, 10)]
    assert behind == pytest.approx([0.8, 20.0, 60.0], abs=1e-6)


@pytest.mark.parametrize("name", ["Bremsmanöver, keine Ausreißer", "Bremsmanöver und Ausreißer"])
def test_brake_presets_keep_the_track_as_their_help_says(name):
    p = C.PRESETS[name]
    a = ev.analyse(ev.Settings(p["sz"], p["out"], p["dv"], p["q"], p["gate"], p["seed"]))
    assert not a.lost["gate"]
    assert "behält auch das harte Tor die Spur" in C.PRESET_HELP[name]


def test_sweeps_use_the_fixed_instances():
    assert len(C.SWEEP_SEEDS) == 40 and C.SWEEP_SEEDS[0] == 100000
