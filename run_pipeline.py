"""Run the full analysis pipeline in order.

Usage:
    python run_pipeline.py                  # download fresh prices, then run everything
    python run_pipeline.py --skip-download  # reuse data/raw/stock_prices.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from paths import STOCK_PRICES  # noqa: E402
import data_collection  # noqa: E402
import correlation_engine  # noqa: E402
import heatmap_analysis  # noqa: E402
import rolling_correlation  # noqa: E402
import event_analysis  # noqa: E402
import bubble_score  # noqa: E402
import features  # noqa: E402
import drawdown_model  # noqa: E402
import regime_model  # noqa: E402

STEPS = [
    ("Calculate daily returns", correlation_engine.calculate_returns),
    ("Correlation heatmap", heatmap_analysis.generate_correlation_heatmap),
    ("Rolling correlation", rolling_correlation.rolling_correlation),
    ("NVDA shock contagion", event_analysis.detect_contagion_events),
    ("Bubble score", bubble_score.calculate_bubble_score),
    ("ML features", features.save_features),
    ("ML drawdown-risk model (walk-forward)", drawdown_model.train_drawdown_model),
    ("ML market regimes", regime_model.fit_regimes),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="reuse existing raw prices instead of downloading from Yahoo Finance",
    )
    args = parser.parse_args()

    steps = list(STEPS)
    if args.skip_download:
        if not STOCK_PRICES.exists():
            sys.exit(f"--skip-download given but {STOCK_PRICES} does not exist; run without it first.")
    else:
        steps.insert(0, ("Download prices", data_collection.download_stock_data))

    for i, (name, step) in enumerate(steps, 1):
        print(f"\n=== [{i}/{len(steps)}] {name} ===")
        step()

    print("\nPipeline complete. Launch the dashboard with: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
