import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from visualizations.rebalancing_sensitivity import plot


def test_collect_results_reports_max_drawdown_per_threshold_and_path():
    dates = pd.bdate_range("2000-01-03", "2025-12-31")
    steps = np.arange(len(dates))
    prices = pd.DataFrame(
        {"VTSMX": 100 + steps * 0.02 + 20 * np.sin(steps / 200), "VBMFX": 10.0},
        index=dates,
    )
    results = plot._collect_results(
        [0.0, 0.1],
        prices,
        pd.DataFrame(0.0, index=dates, columns=prices.columns),
        plot.load_settings(plot.STRATEGY_SETTINGS_PATH),
        {"benchmark_ticker": "VTSMX"},
    )
    assert len(results) == 4
    assert results["Max Drawdown"].between(-1, 0).all()


def test_drawdown_plot_is_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(plot, "REBALANCING_DIR", tmp_path)
    results = pd.DataFrame(
        {
            "rebalance_threshold": [0.0, 0.0, 0.1, 0.1],
            "path": ["gross", "net", "gross", "net"],
            "Max Drawdown": [-0.3, -0.31, -0.32, -0.33],
        }
    )
    output = plot._save_drawdown_plot(results)
    assert output.parent == tmp_path
    assert output.stat().st_size > 0


def test_irr_boxplot_is_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(plot, "REBALANCING_DIR", tmp_path)
    results = pd.DataFrame(
        {
            "rebalance_threshold": [0.0, 0.0, 0.1, 0.1],
            "path": ["gross", "net", "gross", "net"],
            "Yearly IRRs": [[-0.2, 0.1, 0.15], [-0.21, 0.09, 0.14]] * 2,
        }
    )
    output = plot._save_plot(results)
    assert output.parent == tmp_path
    assert output.stat().st_size > 0
