"""Orakel-Test robust-filter-demo: die Schutzmaßnahmen gegen ANDERE Rechenwege.

1. Tor-Schwelle gegen scipy.stats.chi2.ppf,
2. Überschreitungsrate der NIS auf sauberen Daten gleich 1 - Quantil (statistisch, viele Fahrten) und die davon abweichende Rate des laufenden Tors,
3. Grenzfälle: unendlich weites Tor und unendlich große Huber-Schwelle sind der ungeschützte Filter,
4. eine einzelne Korrektur gegen den exakten Posterior bei Ausreißer-Mischung (numerische Integration),
5. die angezeigten Kennzahlen gegen unabhängige Neuberechnung.
"""

import numpy as np
import pytest

import rbf_algorithm as A
import rbf_constants as C
import rbf_evaluation as ev
import rbf_scenario as S


def test_gate_threshold_matches_scipy_chi_square_quantile():
    stats = pytest.importorskip("scipy.stats")
    for p in (0.5, 0.9, 0.95, 0.99, 0.999, 0.9999, 0.999999):
        assert A.gate_threshold(p) == pytest.approx(stats.chi2.ppf(p, 1), rel=1e-6)


def _plain_filter_nis(tr, q=0.3, sigma_z=10.0):
    """NIS-Folge des UNgeschützten Filters, mit eigener Schleife (unabhängig von run_filter)."""
    F, Q = A.cv_model(C.DT, q)
    x = np.array([tr.z[0], C.V_START_MEAN])
    P = np.diag([sigma_z ** 2, C.V_PRIOR_STD ** 2])
    out = []
    for t in range(1, C.T_STEPS):
        x, P = A.predict(x, P, F, Q)
        _, _, nis = A.innovation(x, P, tr.z[t], sigma_z ** 2)
        out.append(nis)
        x, P = A.update_scalar(x, P, tr.z[t], sigma_z ** 2)
    return np.array(out[C.N_BURN - 1:])


def test_nis_of_the_plain_filter_exceeds_the_gate_threshold_at_the_nominal_rate():
    """Auf sauberen Daten ist NIS Chi-Quadrat(1): der Anteil über dem Quantil ist 1 - Quantil. Das ist die Bedeutung der Tor-Schwelle."""
    nis = np.concatenate([_plain_filter_nis(S.simulate(300 + seed, 10.0, 0.3, 0.0, 0.0)) for seed in range(100)])
    for prob, lo, hi in ((0.95, 0.04, 0.06), (0.99, 0.006, 0.016)):
        assert lo < np.mean(nis > A.gate_threshold(prob)) < hi, prob
    assert np.mean(nis) == pytest.approx(1.0, abs=0.06)      # Erwartungswert der Chi-Quadrat-Verteilung mit 1 Freiheitsgrad


def test_the_running_gate_rejects_more_than_the_nominal_rate_because_rejections_feed_back():
    """Nach einer Ablehnung wächst die Unsicherheit nur durch Q und die nächste Messung wird ebenfalls kritischer: die tatsächliche Rate liegt über der nominalen."""
    rates = {}
    for prob in (0.95, 0.99):
        rej = n = 0
        for seed in range(100):
            tr = S.simulate(300 + seed, 10.0, 0.3, 0.0, 0.0)
            run = A.run_filter(tr.z, C.DT, 0.3, 10.0, "gate", C.V_START_MEAN, C.V_PRIOR_STD, prob)
            rej += int(run.rejected[C.N_BURN:].sum())
            n += C.T_STEPS - C.N_BURN
        rates[prob] = rej / n
        assert rates[prob] >= (1 - prob) * 0.9
    assert rates[0.95] > 0.05 and rates[0.95] < 0.09
    assert rates[0.99] < 0.02


def test_unlimited_gate_and_unlimited_huber_threshold_are_the_plain_filter():
    for seed in range(5):
        clean = S.simulate(seed, 10.0, 0.3, 0.0, 6.0)
        kf = A.run_filter(clean.z, C.DT, 0.3, 10.0, "kf", C.V_START_MEAN, C.V_PRIOR_STD)
        wide = A.run_filter(clean.z, C.DT, 0.3, 10.0, "gate", C.V_START_MEAN, C.V_PRIOR_STD, gate_prob=1.0 - 1e-15)
        assert wide.x == pytest.approx(kf.x) and not wide.rejected.any()
        dirty = S.simulate(seed, 10.0, 0.3, 0.1, 6.0)
        kf_d = A.run_filter(dirty.z, C.DT, 0.3, 10.0, "kf", C.V_START_MEAN, C.V_PRIOR_STD)
        hub = A.run_filter(dirty.z, C.DT, 0.3, 10.0, "huber", C.V_START_MEAN, C.V_PRIOR_STD, huber_c=1e9)
        assert hub.x == pytest.approx(kf_d.x) and np.all(hub.scale == 1.0)


def _exact_mixture_posterior_mean(m, P, z, r, p_out, sigma_out, n=200001, span=40.0):
    """Posterior-Mittel der Position bei Gauß-Prior N(m, P) und Messfehler (1-p) N(0, r) + p N(0, sigma_out^2): Integration auf einem feinen Gitter."""
    s = np.sqrt(P)
    g = np.linspace(m - span * s, m + span * s, n)
    prior = np.exp(-0.5 * ((g - m) / s) ** 2)
    lik = (1 - p_out) * np.exp(-0.5 * (z - g) ** 2 / r) / np.sqrt(r) + p_out * np.exp(-0.5 * (z - g) ** 2 / sigma_out ** 2) / sigma_out
    w = prior * lik
    return float((w * g).sum() / w.sum())


def test_single_update_against_the_exact_mixture_posterior():
    x = np.array([0.0, 10.0])
    P = np.diag([4.0, 1.0])
    r, p_out, s_out = 9.0, 0.05, 80.0
    thr = A.gate_threshold(0.99)

    def kf(z):
        return A.update_scalar(x, P, z, r)[0][0]

    def gate(z):
        return kf(z) if A.innovation(x, P, z, r)[2] <= thr else x[0]

    def huber(z):
        w = A.huber_scale(A.innovation(x, P, z, r)[2], 1.96)
        return A.update_scalar(x, P, z, r * w)[0][0]

    # echte Messung: alle drei nahe am exakten Posterior
    z = 3.0
    ex = _exact_mixture_posterior_mean(x[0], P[0, 0], z, r, p_out, s_out)
    for f in (kf, gate, huber):
        assert f(z) == pytest.approx(ex, abs=0.15)
    # Ausreißer: das Tor liegt am nächsten am exakten Ergebnis, dann Huber, der ungeschützte Filter weit daneben
    z = 60.0
    ex = _exact_mixture_posterior_mean(x[0], P[0, 0], z, r, p_out, s_out)
    assert abs(gate(z) - ex) < abs(huber(z) - ex) < abs(kf(z) - ex)
    assert abs(kf(z) - ex) > 10.0 and abs(huber(z) - ex) < 5.0


def test_displayed_numbers_match_independent_recomputation():
    for seed in (3, 11, 40):
        s = ev.Settings(seed=seed, out_share=0.1, dv=6.0)
        a = ev.analyse(s)
        tr = S.simulate(seed, s.sigma_z, s.q, s.out_share, s.dv)
        run = A.run_filter(tr.z, C.DT, s.q, s.sigma_z, "gate_reset", C.V_START_MEAN, C.V_PRIOR_STD, s.gate, C.HUBER_C, C.RESET_AFTER)
        assert a.rmse["gate_reset"] == pytest.approx(np.sqrt(np.mean((run.x[C.N_BURN:, 0] - tr.s[C.N_BURN:]) ** 2)))
        assert a.n_true_out == int(tr.outlier.sum())
        assert a.caught["gate_reset"] == int((run.rejected & tr.outlier).sum())
        assert a.false_rej["gate_reset"] == int((run.rejected & ~tr.outlier).sum())
        assert a.n_rejected["gate_reset"] == a.caught["gate_reset"] + a.false_rej["gate_reset"]
        assert a.lost["gate_reset"] == (abs(run.x[-1, 0] - tr.s[-1]) > C.FAIL_ERR)
