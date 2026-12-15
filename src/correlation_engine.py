import pandas as pd
from paths import STOCK_PRICES, DAILY_RETURNS

INPUT_PATH = STOCK_PRICES
OUTPUT_PATH = DAILY_RETURNS


def calculate_returns():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    prices = pd.read_csv(INPUT_PATH, index_col="Date", parse_dates=True)
    returns = prices.pct_change().dropna()

    returns.to_csv(OUTPUT_PATH)

    print(f"Saved daily returns to {OUTPUT_PATH}")
    print(returns.tail())


if __name__ == "__main__":
    calculate_returns()