import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import DAILY_RETURNS, save_figure

INPUT_PATH = DAILY_RETURNS


def rolling_correlation():
    returns = pd.read_csv(INPUT_PATH, index_col="Date", parse_dates=True)

    rolling_corr = (
        returns["NVDA"]
        .rolling(window=30)
        .corr(returns["AMD"])
    )

    fig = plt.figure(figsize=(14, 6))

    plt.plot(
        rolling_corr.index,
        rolling_corr,
        label="NVDA vs AMD Rolling Correlation"
    )

    plt.axhline(
        rolling_corr.mean(),
        linestyle="--",
        label="Average Correlation"
    )

    plt.title("30-Day Rolling Correlation: NVDA vs AMD")
    plt.xlabel("Date")
    plt.ylabel("Correlation")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    save_figure(fig, "rolling_correlation_nvda_amd")

    print("\nAverage Rolling Correlation:")
    print(rolling_corr.mean())


if __name__ == "__main__":
    rolling_correlation()