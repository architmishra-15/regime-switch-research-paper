from pathlib import Path
import pandas as pd
import yfinance as yf

# 12 cross-sector constituents verified from the Jan 1, 2014 NIFTY 50 snapshot
SYMBOLS_2014 = [
    "HDFCBANK",
    "ICICIBANK",
    "PNB",
    "TCS",
    "INFY",
    "RELIANCE",
    "ITC",
    "HINDUNILVR",
    "SUNPHARMA",
    "MARUTI",
    "LT",
    "BHEL",
]

START_DATE = "2014-01-01"
END_DATE = "2026-12-01"
DATA_DIR = Path("Data")


def download_and_store_yearwise():
    tickers = [f"{sym}.NS" for sym in SYMBOLS_2014]
    print(f"Downloading daily adjusted OHLCV data ({START_DATE} to {END_DATE}) for {len(tickers)} NSE stocks...")

    raw = yf.download(
        tickers=tickers,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        group_by="ticker",
        progress=False,
    )

    if raw.empty:
        raise RuntimeError("No data returned from Yahoo Finance. Check network connection.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for sym in SYMBOLS_2014:
        ticker = f"{sym}.NS"
        if ticker not in raw.columns.get_level_values(0):
            print(f"[Warning] Missing data for {ticker}")
            continue

        df = raw[ticker].copy().dropna(subset=["Close"])
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        # Keep clean standard OHLCV columns
        keep_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        df = df[keep_cols]
        df["Year"] = df.index.year

        years_saved = 0
        for year, year_df in df.groupby("Year"):
            year_folder = DATA_DIR / str(year)
            year_folder.mkdir(parents=True, exist_ok=True)

            out_df = year_df.drop(columns=["Year"]).copy()
            out_df.index.name = "Date"
            out_df.to_csv(year_folder / f"{sym}.csv", float_format="%.4f")
            years_saved += 1

        summary_rows.append({
            "Symbol": sym,
            "Start": df.index.min().strftime("%Y-%m-%d"),
            "End": df.index.max().strftime("%Y-%m-%d"),
            "Trading_Days": len(df),
            "Years_Saved": years_saved,
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(DATA_DIR / "manifest.csv", index=False)

    print("\nSaved year-wise CSV files under ./Data/<YEAR>/<SYMBOL>.csv")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    download_and_store_yearwise()