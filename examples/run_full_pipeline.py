"""
Full demonstration pipeline for the `hybridecon` library.

Steps
-----
1.  load demo returns,
2.  run the pre-estimation diagnostic battery,
3.  fit every hybrid model,
4.  run forecast comparisons + Model Confidence Set,
5.  produce all plots and tables in OUTDIR.

Run:
    python -m examples.run_full_pipeline
"""
from __future__ import annotations

import numpy as np

import hybridecon as he
from hybridecon.data import load_demo_returns
from hybridecon.diagnostics import pre_estimation_battery
from hybridecon.hybrids import (
    GARCHLSTM, GARCHGRU, GARCHBiLSTM, GARCHCNNBiLSTM, GARCHAttentionLSTM,
    ARIMALSTM, HARLSTMGARCH, KANGARCHMIDAS, GASATTLSTM, DeepQuantileVaR,
    RegimeAwareLSTMGARCH, run_benchmark,
)
from hybridecon import viz


def main():
    he.set_seed(42)
    print(f"Output directory: {he.OUTDIR}")

    # ------------------------------------------------------------------
    # 1.  Data
    # ------------------------------------------------------------------
    r = load_demo_returns("SPX", n=2500)
    print(f"Loaded {len(r)} demo returns. mean={r.mean():.5f}, std={r.std():.5f}")

    # ------------------------------------------------------------------
    # 2.  Pre-estimation battery
    # ------------------------------------------------------------------
    print("\n=== Pre-estimation diagnostics ===")
    pre = pre_estimation_battery(r)
    print(viz.diagnostic_table(pre, caption="Pre-estimation tests on returns",
                               filename="pre_diag"))
    viz.plot_acf_pacf(r, filename="returns_acf_pacf.png")

    # ------------------------------------------------------------------
    # 3.  Hybrid models — univariate volatility track
    # ------------------------------------------------------------------
    print("\n=== Fitting volatility hybrids ===")
    vol_models = [
        GARCHLSTM(),
        GARCHGRU(),
        GARCHBiLSTM(),
        GARCHCNNBiLSTM(),
        GARCHAttentionLSTM(n_heads=4),
        HARLSTMGARCH(),
        GASATTLSTM(),
        RegimeAwareLSTMGARCH(n_states=2),
    ]
    table = run_benchmark(r, models=vol_models, alpha_mcs=0.10)
    print(table.to_string(index=False))

    # ------------------------------------------------------------------
    # 4.  Mean / point forecasting hybrid
    # ------------------------------------------------------------------
    print("\n=== ARIMA-LSTM (mean forecasting) ===")
    al = ARIMALSTM().fit(r)
    al.diagnose().plot()
    print(al.report("md"))

    # ------------------------------------------------------------------
    # 5.  Risk hybrid — quantile / VaR
    # ------------------------------------------------------------------
    print("\n=== Deep Quantile VaR ===")
    qv = DeepQuantileVaR(alpha=0.05).fit(r)
    qv.diagnose().plot()
    print(qv.report("md"))

    # ------------------------------------------------------------------
    # 6.  GARCH-MIDAS with KAN correction (needs a low-freq series)
    # ------------------------------------------------------------------
    print("\n=== KAN-GARCH-MIDAS ===")
    low_freq = np.linspace(-1, 1, 60) + 0.2 * np.random.default_rng(0).standard_normal(60)
    km = KANGARCHMIDAS(K=12).fit(r, low_freq)
    km.diagnose().plot()
    print(km.report("md"))

    print(f"\nDone. All artefacts in {he.OUTDIR}")


if __name__ == "__main__":
    main()
