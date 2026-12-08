import difflib
import io
import re
from datetime import date
import pandas as pd
import requests

WIKI_URL = "https://en.wikipedia.org/wiki/NIFTY_50"

# Known corporate renames / spelling differences between Wikipedia's two tables
ALIASES = {
    "eternal": "zomato",
    "tata motors passenger vehicles": "tata motors",
    "sun pharma": "sun pharmaceutical industries",
    "hcltech": "hcl technologies",
    "adani ports and sez": "adani ports and special economic zone",
    "nestle": "nestle",
    "mahindra and mahindra": "mahindra and mahindra",
    "larsen and toubro": "larsen and toubro",
    "oil and natural gas": "ongc",
    "bharat petroleum": "bharat petroleum",
    "hindalco": "hindalco",
}


def clean_header(col) -> str:
    if isinstance(col, tuple):
        # Take the deepest non-empty level in a MultiIndex header
        parts = [str(x).strip() for x in col if str(x).strip() and not str(x).startswith("Unnamed")]
        text = parts[-1] if parts else str(col[-1])
    else:
        text = str(col)
    # Remove Wikipedia footnote tags like [a], [15], etc.
    return re.sub(r"\[.*?\]", "", text).strip()


def normalize_name(name: str) -> str:
    s = re.sub(r"\[.*?\]", "", str(name)).strip().lower()
    s = s.replace("&", "and").replace("é", "e")
    s = re.sub(r"\b(limited|ltd|india|company|industries|corporation|corp)\b", "", s)
    s = re.sub(r"[^a-z0-9\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return ALIASES.get(s, s)


def fetch_nifty_tables():
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    }
    resp = requests.get(WIKI_URL, headers=headers, timeout=15)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))

    constituents_df = None
    changes_df = None
    debug_info = []

    for idx, raw_df in enumerate(tables):
        df = raw_df.copy()
        df.columns = [clean_header(c) for c in df.columns]
        cols_lower = [c.lower() for c in df.columns]
        debug_info.append((idx, df.shape, list(df.columns)))

        has_symbol = any("symbol" in c for c in cols_lower)
        has_company = any("company" in c for c in cols_lower)
        has_excluded = any("excluded" in c for c in cols_lower)
        has_included = any("included" in c for c in cols_lower)

        if has_symbol and has_company and 45 <= len(df) <= 55 and constituents_df is None:
            constituents_df = df
        elif has_excluded and has_included and changes_df is None:
            changes_df = df

    if constituents_df is None or changes_df is None:
        summary = "\n".join(f"  Table {i} {shape}: {cols}" for i, shape, cols in debug_info)
        raise RuntimeError(
            f"Could not locate NIFTY 50 tables on Wikipedia.\nDetected tables:\n{summary}"
        )

    # Resolve column names dynamically
    sym_col = next(c for c in constituents_df.columns if "symbol" in c.lower())
    comp_col = next(c for c in constituents_df.columns if "company" in c.lower())

    constituents_df = constituents_df[constituents_df[sym_col].notna()].copy()
    constituents_df["Company_Clean"] = constituents_df[comp_col].apply(
        lambda x: re.sub(r"\[.*?\]", "", str(x)).strip()
    )
    constituents_df["Symbol_Clean"] = constituents_df[sym_col].apply(
        lambda x: re.sub(r"\[.*?\]", "", str(x)).strip()
    )
    # Drop any accidental summary/footer rows
    constituents_df = constituents_df[
        constituents_df["Symbol_Clean"].str.lower() != sym_col.lower()
    ].head(50)
    constituents_df["Norm"] = constituents_df["Company_Clean"].apply(normalize_name)

    exc_col = next(c for c in changes_df.columns if "excluded" in c.lower())
    inc_col = next(c for c in changes_df.columns if "included" in c.lower())
    date_col = next(c for c in changes_df.columns if "date" in c.lower())

    changes_df = changes_df[
        changes_df[exc_col].notna() & changes_df[inc_col].notna()
    ].copy()
    changes_df = changes_df[
        changes_df[exc_col].str.lower() != exc_col.lower()
    ].copy()

    changes_df["Date_Clean"] = (
        changes_df[date_col]
        .ffill()
        .apply(lambda x: re.sub(r"\[.*?\]", "", str(x)).strip())
    )
    changes_df["Date"] = pd.to_datetime(changes_df["Date_Clean"], format="mixed").dt.date
    changes_df["Excluded_Clean"] = changes_df[exc_col].apply(
        lambda x: re.sub(r"\[.*?\]", "", str(x)).strip()
    )
    changes_df["Included_Clean"] = changes_df[inc_col].apply(
        lambda x: re.sub(r"\[.*?\]", "", str(x)).strip()
    )

    return constituents_df, changes_df


def build_yearly_constituents(start_year: int = 2014, end_year: int = 2026):
    curr_df, changes_df = fetch_nifty_tables()

    active_map: dict[str, str] = {}
    for _, row in curr_df.iterrows():
        active_map[row["Norm"]] = f"{row['Symbol_Clean']} ({row['Company_Clean']})"

    changes_sorted = changes_df.sort_values("Date", ascending=False)
    grouped_changes = list(changes_sorted.groupby("Date", sort=False))

    timeline: list[tuple[date, list[str]]] = []

    for rep_date, group in grouped_changes:
        timeline.append((rep_date, sorted(active_map.values())))

        # Remove all stocks added on rep_date first, then restore excluded stocks
        for _, row in group.iterrows():
            inc_norm = normalize_name(row["Included_Clean"])
            if inc_norm in active_map:
                del active_map[inc_norm]
            else:
                matches = difflib.get_close_matches(inc_norm, active_map.keys(), n=1, cutoff=0.72)
                if matches:
                    del active_map[matches[0]]
                else:
                    print(f"[Warning] Unmatched inclusion on {rep_date}: {row['Included_Clean']}")

        for _, row in group.iterrows():
            exc_norm = normalize_name(row["Excluded_Clean"])
            active_map[exc_norm] = row["Excluded_Clean"]

        if len(active_map) != 50:
            print(f"[Warning] Constituent count is {len(active_map)} prior to {rep_date}")

    timeline.append((date(2005, 1, 1), sorted(active_map.values())))
    timeline.reverse()

    yearly_snapshot: dict[int, list[str]] = {}
    for yr in range(start_year, end_year + 1):
        query_date = date(yr, 1, 1)
        active_list = timeline[0][1]
        for eff_date, constituents in timeline:
            if eff_date <= query_date:
                active_list = constituents
            else:
                break
        yearly_snapshot[yr] = active_list

    return yearly_snapshot, changes_sorted


if __name__ == "__main__":
    snapshots, changes = build_yearly_constituents(2014, 2026)

    for yr, stocks in snapshots.items():
        print(f"\n=== NIFTY 50 Constituents on Jan 1, {yr} (Count: {len(stocks)}) ===")
        print(", ".join(stocks))
