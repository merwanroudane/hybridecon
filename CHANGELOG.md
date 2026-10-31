# Changelog

## 0.3.0

### Fixed — look-ahead in the econometric stage
- `GARCHLSTM`, `GARCHGRU`, `GARCHBiLSTM`, `GARCHCNNBiLSTM`,
  `GARCHAttentionLSTM`, `HARLSTMGARCH`, `DeepQuantileVaR` and
  `RegimeAwareLSTMGARCH` estimated GARCH (and HAR) on the whole series,
  test block included. The econometric parameters are now estimated before
  the hold-out block and the whole series is filtered with them.
- `RegimeAwareLSTMGARCH` decoded the HMM regimes with Viterbi on the whole
  series, so the regime of each test day depended on future observations.
  The HMM is now estimated before the test block and the regimes are
  forward-filtered (`HMMRegime.filter_states`): the state at date t uses
  data up to t only.
- Pass `no_lookahead=False` to any of these classes to reproduce 0.2.x.

### Fixed — `forecast()`
- The GARCH-deep family returned the GARCH path and ignored the network.
  The first step is now corrected by the network from the last window.
- `HARLSTMGARCH.forecast` adds the LSTM residual correction to the HAR path.
- `DeepQuantileVaR.forecast` returned the last test-set VaR repeated; it now
  predicts from the last window and scales along the GARCH volatility path.
- `RegimeAwareLSTMGARCH.forecast` returned the last in-sample volatility
  repeated; it now uses the GARCH path corrected by the head of the current
  filtered regime.

### Changed
- `GARCH.fit(returns, last_obs=None)`: estimate on the first `last_obs`
  observations, filter the whole series with the fixed parameters.
- `HMMRegime` honours `covariance_type` again (default `"diag"`) and accepts
  `min_covar` (default `1e-3`).
- `HAR` feature alignment rebuilt; `GAS` uses `math.gamma` (NumPy 2).

### Added
- Tests in `tests/test_no_lookahead.py`.

## 0.2.0
- Initial release.
