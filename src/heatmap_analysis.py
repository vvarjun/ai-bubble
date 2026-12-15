import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from paths import DAILY_RETURNS, CORRELATION_MATRIX, save_figure

INPUT_PATH = DAILY_RETURNS
OUTPUT_PATH = CORRELATION_MATRIX


def generate_correlation_heatmap():
    returns = pd.read_csv(INPUT_PATH, index_col="Date", parse_dates=True)

    correlation_matrix = returns.corr()

    correlation_matrix.to_csv(OUTPUT_PATH)

    fig = plt.figure(figsize=(12, 8))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("AI Stock Correlation Heatmap")
    plt.tight_layout()

    save_figure(fig, "correlation_heatmap")

    print("\nCorrelation Matrix:\n")
    print(correlation_matrix)


if __name__ == "__main__":
    generate_correlation_heatmap()