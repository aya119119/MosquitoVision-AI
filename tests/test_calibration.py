import numpy as np
import pytest

from mosquitovision.uncertainty.calibration import (brier_score, expected_calibration_error, fit_temperature,
                                                    risk_coverage, softmax)


def test_perfectly_confident_and_correct_has_zero_ece_and_brier():
    p, y = np.eye(3)[[0, 1, 2, 0]], np.array([0, 1, 2, 0])
    assert expected_calibration_error(p, y) == pytest.approx(0.0)
    assert brier_score(p, y) == pytest.approx(0.0)


def test_temperature_recovers_known_value_and_keeps_argmax():
    rng = np.random.default_rng(0)
    true_logits = rng.normal(0, 2, (4000, 3))
    y = np.array([rng.choice(3, p=p) for p in softmax(true_logits)])
    overconfident = true_logits * 3.0           # model logits are 3x too sharp -> best T is about 3
    T = fit_temperature(overconfident, y)
    assert 2.5 < T < 3.5
    assert (softmax(overconfident, T).argmax(1) == overconfident.argmax(1)).all()


def test_risk_coverage_ends_at_overall_error():
    p, y = softmax(np.array([[3., 0, 0], [0, 2., 0], [1., 0, 0]])), np.array([0, 0, 0])
    cov, risk = risk_coverage(p, y)
    assert cov[-1] == 1.0 and risk[-1] == pytest.approx(1 / 3)
