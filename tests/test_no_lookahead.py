"""The econometric stages must not see the hold-out sample, and forecast()
must use the trained network."""
import numpy as np
import pytest

from hybridecon.data import load_demo_returns
from hybridecon.econometric import GARCH
from hybridecon.hybrids import (DeepQuantileVaR, GARCHLSTM, HARLSTMGARCH,
                                RegimeAwareLSTMGARCH, _estimation_end)
from hybridecon.deep import TrainConfig
from hybridecon.regime import HMMRegime

CFG = TrainConfig(epochs=2, batch_size=32)


def _returns(n=600, seed=0):
    return np.asarray(load_demo_returns(n=n, seed=seed), dtype=float)


def test_garch_last_obs_estimates_on_subsample_and_filters_all():
    r = _returns()
    end = 450
    full = GARCH(vol="GARCH", dist="t").fit(r, last_obs=end)
    sub = GARCH(vol="GARCH", dist="t").fit(r[:end])
    np.testing.assert_allclose(full.params.values, sub.params.values, rtol=1e-6)
    vol = full.conditional_volatility
    assert len(vol) == len(r) and not np.isnan(vol).any()
    # same parameters; only arch's initial variance (backcast) differs, and its
    # effect dies out geometrically
    np.testing.assert_allclose(vol[:end], sub.conditional_volatility, rtol=1e-3)


def test_hmm_filtered_states_are_causal():
    r = _returns()
    feats = np.column_stack([np.abs(r), GARCH().fit(r).conditional_volatility])
    hmm = HMMRegime(n_states=2)
    hmm.fit(feats[:400])
    all_states = hmm.filter_states(feats)
    assert np.array_equal(hmm.filter_states(feats[:500]), all_states[:500])


def test_garch_stage_ignores_test_block():
    r = _returns()
    r2 = r.copy()
    r2[_estimation_end(len(r)):] *= 3.0           # change only the hold-out block
    m1 = GARCHLSTM(lookback=10, hidden=8, train_cfg=CFG).fit(r)
    m2 = GARCHLSTM(lookback=10, hidden=8, train_cfg=CFG).fit(r2)
    np.testing.assert_allclose(m1.garch_.params.values, m2.garch_.params.values, rtol=1e-8)


def test_forecast_uses_the_network():
    r = _returns()
    m = GARCHLSTM(lookback=10, hidden=8, train_cfg=CFG).fit(r)
    fc = m.forecast(horizon=5)
    g = m.garch_.forecast(horizon=5)
    assert fc.shape == (5,)
    np.testing.assert_allclose(fc[1:], g[1:])
    assert fc[0] != pytest.approx(g[0])


@pytest.mark.parametrize("cls", [RegimeAwareLSTMGARCH, DeepQuantileVaR, HARLSTMGARCH])
def test_other_hybrids_forecast_from_last_window(cls):
    r = _returns(n=800)
    m = cls(lookback=10, hidden=8, train_cfg=CFG).fit(r)
    fc = m.forecast(horizon=3)
    assert fc.shape == (3,) and np.isfinite(fc).all()
