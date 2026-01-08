from __future__ import annotations

import os
import random
from collections import Counter
from datetime import datetime
from io import StringIO
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
import requests

CSV_URL = "https://www.texaslottery.com/export/sites/lottery/Games/Powerball/Winning_Numbers/powerball.csv"

# Current Powerball number ranges (5 white balls + 1 Powerball)
MAIN_MIN, MAIN_MAX = 1, 69
PB_MIN, PB_MAX = 1, 26

# First drawing with the current matrix (commonly referenced as Oct 7, 2015)
CURRENT_MATRIX_START = pd.Timestamp("2015-10-07")


# ---------------------------------------------------------
# 1) DOWNLOAD
# ---------------------------------------------------------
def download_powerball_csv_text(url: str = CSV_URL) -> str:
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/csv,text/plain;q=0.9,*/*;q=0.8",
    }
    r = requests.get(url, headers=headers, timeout=30)
    r.raise_for_status()
    return r.text


# ---------------------------------------------------------
# 2) PARSE + CLEAN (Texas Lottery CSV has no header row)
# ---------------------------------------------------------
def parse_texas_powerball_csv(csv_text: str) -> pd.DataFrame:
    raw = pd.read_csv(StringIO(csv_text), header=None)

    # The Texas file sometimes has:
    # - 11 columns: Game, Month, Day, Year, Num1..Num5, Powerball, Power Play
    # - 10 columns: same but without Power Play
    if raw.shape[1] < 10:
        raise ValueError(
            f"Unexpected CSV shape {raw.shape}. First row looked like: {raw.iloc[0].tolist()}"
        )

    if raw.shape[1] >= 11:
        raw = raw.iloc[:, :11]
        raw.columns = ["game", "month", "day", "year", "n1", "n2", "n3", "n4", "n5", "pb", "pp"]
    else:
        raw = raw.iloc[:, :10]
        raw.columns = ["game", "month", "day", "year", "n1", "n2", "n3", "n4", "n5", "pb"]
        raw["pp"] = pd.NA

    # Keep only Powerball rows (defensive)
    raw["game"] = raw["game"].astype(str).str.strip()
    raw = raw[raw["game"].str.contains("powerball", case=False, na=False)].copy()

    # Coerce numeric fields
    for c in ["month", "day", "year", "n1", "n2", "n3", "n4", "n5", "pb"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

    raw = raw.dropna(subset=["month", "day", "year", "n1", "n2", "n3", "n4", "n5", "pb"])

    raw["date"] = pd.to_datetime(
        dict(
            year=raw["year"].astype(int),
            month=raw["month"].astype(int),
            day=raw["day"].astype(int),
        ),
        errors="coerce",
    )
    raw = raw.dropna(subset=["date"]).sort_values("date")

    # Make ints for stability
    for c in ["n1", "n2", "n3", "n4", "n5", "pb"]:
        raw[c] = raw[c].astype(int)

    return raw[["date", "n1", "n2", "n3", "n4", "n5", "pb"]].reset_index(drop=True)


def filter_to_current_matrix(df: pd.DataFrame, start_date: pd.Timestamp = CURRENT_MATRIX_START) -> pd.DataFrame:
    df = df[df["date"] >= start_date].copy()

    # Enforce current ranges and 5 unique main numbers
    in_range = (
        df[["n1", "n2", "n3", "n4", "n5"]].ge(MAIN_MIN).all(axis=1)
        & df[["n1", "n2", "n3", "n4", "n5"]].le(MAIN_MAX).all(axis=1)
        & df["pb"].between(PB_MIN, PB_MAX)
    )
    df = df[in_range].copy()

    # Ensure the five white balls are unique within a draw
    def _unique_main(row) -> bool:
        return len({row["n1"], row["n2"], row["n3"], row["n4"], row["n5"]}) == 5

    df = df[df.apply(_unique_main, axis=1)].copy()
    return df.reset_index(drop=True)


# ---------------------------------------------------------
# 3) STATS
# ---------------------------------------------------------
def calculate_stats(df: pd.DataFrame) -> Tuple[Counter, Counter]:
    main_flat = df[["n1", "n2", "n3", "n4", "n5"]].to_numpy().ravel().tolist()
    pb_list = df["pb"].tolist()
    return Counter(main_flat), Counter(pb_list)


# ---------------------------------------------------------
# 4) WEIGHTED PICKING
# ---------------------------------------------------------
def build_smoothed_weights(counter: Counter, min_n: int, max_n: int) -> Dict[int, int]:
    # Laplace-ish smoothing so every number has at least weight 1
    return {n: int(counter.get(n, 0)) + 1 for n in range(min_n, max_n + 1)}


def weighted_choice(weights: Dict[int, int]) -> int:
    population = list(weights.keys())
    w = list(weights.values())
    return random.choices(population=population, weights=w, k=1)[0]


def weighted_sample_without_replacement(weights: Dict[int, int], k: int) -> List[int]:
    if k > len(weights):
        raise ValueError("k cannot be larger than the population.")
    pool = dict(weights)
    picks: List[int] = []
    for _ in range(k):
        pick = weighted_choice(pool)
        picks.append(pick)
        del pool[pick]
    return picks


def generate_unique_line(
    main_weights: Dict[int, int],
    pb_weights: Dict[int, int],
    existing_lines: set,
    max_attempts: int = 10_000,
) -> Tuple[Tuple[int, ...], int]:
    for _ in range(max_attempts):
        mains = sorted(weighted_sample_without_replacement(main_weights, 5))
        pb = weighted_choice(pb_weights)
        line = (tuple(mains), pb)
        if line not in existing_lines:
            return line
    raise RuntimeError("Could not generate a unique line — try generating fewer lines.")


# ---------------------------------------------------------
# 5) SAVE
# ---------------------------------------------------------
def get_downloads_dir() -> str:
    downloads = os.path.join(os.path.expanduser("~"), "Downloads")
    return downloads if os.path.isdir(downloads) else os.getcwd()


def save_to_downloads(lines: Iterable[Tuple[Tuple[int, ...], int]]) -> str:
    out_dir = get_downloads_dir()
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    filename = f"Powerball_AI_Picks_{timestamp}.txt"
    filepath = os.path.join(out_dir, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("=== AI Weighted Powerball Picks ===\n")
        f.write(f"Generated: {datetime.now()}\n\n")
        for i, (nums, pb) in enumerate(lines, 1):
            f.write(f"Line {i}: {list(nums)}  PB: {pb}\n")

    return filepath


# ---------------------------------------------------------
# 6) MAIN
# ---------------------------------------------------------
def generate_powerball_picks(
    lines: int = 20,
    seed: Optional[int] = None,
    current_matrix_only: bool = True,
) -> List[Tuple[Tuple[int, ...], int]]:
    if seed is not None:
        random.seed(seed)

    csv_text = download_powerball_csv_text()
    df = parse_texas_powerball_csv(csv_text)

    if current_matrix_only:
        df = filter_to_current_matrix(df)

    if df.empty:
        raise RuntimeError("No draw data available after filtering. Try current_matrix_only=False.")

    freq_main, freq_pb = calculate_stats(df)

    main_weights = build_smoothed_weights(freq_main, MAIN_MIN, MAIN_MAX)
    pb_weights = build_smoothed_weights(freq_pb, PB_MIN, PB_MAX)

    print("\n=== AI Weighted Powerball Picks ===")
    print(f"Generated: {datetime.now()}\n")

    existing = set()
    results: List[Tuple[Tuple[int, ...], int]] = []

    for _ in range(lines):
        line = generate_unique_line(main_weights, pb_weights, existing)
        existing.add(line)
        results.append(line)

    for i, (nums, pb) in enumerate(results, 1):
        print(f"Line {i}: {list(nums)}  PB: {pb}")

    path = save_to_downloads(results)
    print(f"\nSaved results to: {path}")
    return results


if __name__ == "__main__":
    generate_powerball_picks(lines=20, seed=None, current_matrix_only=True)
