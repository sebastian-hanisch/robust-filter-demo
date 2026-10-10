"""Einheiten des Robustheits-Kerns gegen Handrechnung auf der Mini-Instanz (conftest.mini_state) und Randfälle."""

import numpy as np
import pytest

import rbf_algorithm as A
import rbf_constants as C
import rbf_scenario as S


def test_innovation_hand_example(mini_state):
    x, P, r = mini_state
    nu, Sv, nis = A.innovation(x, P, 3.0, r)
    assert (nu, Sv) == (3.0, 5.0) and nis == pytest.approx(1.8)


def test_update_hand_example(mini_state):
    x, P, r = mini_state
    x1, P1 = A.update_scalar(x, P, 3.0, r)
    assert x1 == pytest.approx([2.4, 10.0])
    assert P1 == pytest.approx(np.diag([0.8, 1.0]))


def test_gate_threshold_values():
    assert A.gate_threshold(0.95) == pytest.approx(3.8415, abs=1e-3)
    assert A.gate_threshold(0.99) == pytest.approx(6.6349, abs=1e-3)
    assert A.gate_threshold(0.999) == pytest.approx(10.828, abs=1e-2)


def test_huber_scale_hand_values():
    c = 1.96
    assert A.huber_scale(0.0, c) == 1.0
    assert A.huber_scale(c ** 2, c) == pytest.approx(1.0)       # genau an der Schwelle
    assert A.huber_scale((2 * c) ** 2, c) == pytest.approx(2.0)  # doppelte Schwelle: doppelte Varianz
    assert A.huber_scale(0.5, c) == 1.0                          # darunter nie kleiner als 1


def _flat_track(n, level=0.0, jump_at=None, jump=0.0):
    z = np.full(n, level)
    if jump_at is not None:
        z[jump_at:] += jump
    return z


def test_single_outlier_is_rejected_by_the_gate_and_not_by_the_plain_filter():
    z = _flat_track(20)
    z[10] = 500.0
    gate = A.run_filter(z, 1.0, 0.3, 5.0, "gate", 0.0, 5.0)
    kf = A.run_filter(z, 1.0, 0.3, 5.0, "kf", 0.0, 5.0)
    assert gate.rejected[10] and gate.rejected.sum() == 1
    assert not kf.rejected.any()
    assert abs(gate.x[10, 0]) < 5.0 < abs(kf.x[10, 0])


def test_hard_gate_locks_out_after_a_persistent_jump_but_reset_recovers():
    z = _flat_track(60, jump_at=30, jump=400.0)     # echter, dauerhafter Sprung
    gate = A.run_filter(z, 1.0, 0.3, 5.0, "gate", 0.0, 5.0)
    reset = A.run_filter(z, 1.0, 0.3, 5.0, "gate_reset", 0.0, 5.0, reset_after=5)
    assert abs(gate.x[-1, 0] - 400.0) > 100.0      # das harte Tor bleibt bei der alten Position hängen
    assert reset.reset.any() and abs(reset.x[-1, 0] - 400.0) < 20.0


def test_reset_happens_exactly_after_the_configured_number_of_rejections():
    z = _flat_track(40, jump_at=20, jump=400.0)
    for n in (3, 5, 8):
        run = A.run_filter(z, 1.0, 0.3, 5.0, "gate_reset", 0.0, 5.0, reset_after=n)
        first = int(np.where(run.reset)[0][0])
        assert run.rejected[20:first + 1].sum() == n


def test_huber_never_rejects_but_downweights():
    z = _flat_track(20)
    z[10] = 500.0
    run = A.run_filter(z, 1.0, 0.3, 5.0, "huber", 0.0, 5.0)
    assert not run.rejected.any() and run.scale[10] > 10.0 and run.scale[9] == 1.0


def test_first_measurement_is_always_used():
    for kind in A.KINDS:
        run = A.run_filter(np.array([123.0, 123.0, 123.0]), 1.0, 0.3, 5.0, kind, 0.0, 5.0)
        assert run.x[0, 0] == 123.0 and not run.rejected[0]


def test_unknown_kind_is_an_error():
    with pytest.raises(ValueError):
        A.run_filter(np.zeros(3), 1.0, 0.3, 5.0, "magie", 0.0, 5.0)


def test_simulation_is_reproducible_and_outlier_share_only_marks_more_points():
    a = S.simulate(7, 10.0, 0.3, 0.05, 0.0)
    b = S.simulate(7, 10.0, 0.3, 0.05, 0.0)
    assert np.array_equal(a.s, b.s) and np.array_equal(a.z, b.z) and np.array_equal(a.outlier, b.outlier)
    more = S.simulate(7, 10.0, 0.3, 0.20, 0.0)
    assert np.array_equal(a.s, more.s) and np.all(more.outlier[a.outlier])      # wer bei 5 % Ausreißer ist, bleibt es bei 20 %
    assert not a.outlier[0] and not more.outlier[0]
    assert more.outlier.sum() > a.outlier.sum()


def test_maneuver_lowers_the_speed_by_dv_and_leaves_the_noise_untouched():
    free = S.simulate(3, 10.0, 0.3, 0.0, 0.0)
    brake = S.simulate(3, 10.0, 0.3, 0.0, 8.0)
    end = C.MANEUVER_START + C.MANEUVER_STEPS
    assert brake.v[end] - free.v[end] == pytest.approx(-8.0, abs=1e-9)
    assert np.array_equal(brake.s[:C.MANEUVER_START + 1], free.s[:C.MANEUVER_START + 1])


def test_constants_are_consistent():
    assert C.MANEUVER_START + C.MANEUVER_STEPS < C.T_STEPS and C.N_BURN < C.MANEUVER_START
    assert C.DEFAULT_GATE in C.GATE_CHOICES and C.GATE_CHOICES == tuple(sorted(C.GATE_CHOICES))
    assert set(C.KINDS) == set(A.KINDS) == set(C.KIND_LABELS) == set(C.COLORS)
