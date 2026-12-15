import pandas as pd
from paths import DAILY_RETURNS, BUBBLE_SCORES

INPUT_PATH = DAILY_RETURNS
OUTPUT_PATH = BUBBLE_SCORES

# Observations a component needs before it gets a percentile score.
MIN_HISTORY = 60


def calculate_bubble_score():
    returns = pd.read_csv(INPUT_PATH, index_col="Date", parse_dates=True)

    rolling_corr_nvda_amd = returns["NVDA"].rolling(30).corr(returns["AMD"])
    rolling_corr_smh_soxx = returns["SMH"].rolling(30).corr(returns["SOXX"])

    nvda_momentum = returns["NVDA"].rolling(5).mean()
    ai_etf_momentum = returns[["SMH", "SOXX"]].mean(axis=1).rolling(5).mean()

    # Each component is ranked only against its own history up to that day
    # (expanding percentile), so a day's score never uses future data.
    def point_in_time_pct(series):
        return series.expanding(min_periods=MIN_HISTORY).rank(pct=True)

    score = (
                    point_in_time_pct(rolling_corr_nvda_amd)
                    + point_in_time_pct(rolling_corr_smh_soxx)
                    + point_in_time_pct(nvda_momentum)
                    + point_in_time_pct(ai_etf_momentum)
            ) / 4 * 100

    bubble_df = pd.DataFrame({
        "nvda_amd_rolling_corr": rolling_corr_nvda_amd,
        "smh_soxx_rolling_corr": rolling_corr_smh_soxx,
        "nvda_momentum": nvda_momentum,
        "ai_etf_momentum": ai_etf_momentum,
        "bubble_score": score
    }).dropna()

    bubble_df.to_csv(OUTPUT_PATH)

    print(f"Saved bubble scores to {OUTPUT_PATH}")
    print(bubble_df.tail())


if __name__ == "__main__":
    calculate_bubble_score()