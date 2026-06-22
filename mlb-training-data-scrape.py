import argparse
import re
import time
from calendar import monthrange
from datetime import date
from pathlib import Path

import pandas as pd
import requests
from pybaseball import statcast

TARGET_COLS = [
    "pitcher",
    "p_throws",
    "release_pos_x",
    "release_pos_z",
    "release_extension",
    "arm_angle",
]

MLB_PEOPLE_URL = "https://statsapi.mlb.com/api/v1/people"
CHECKPOINT_DIR = Path("scrape_checkpoints")


def parse_height_to_inches(height_str: str) -> int | None:
    """Convert MLB Stats API height strings like 6' 6\" to total inches."""
    if not isinstance(height_str, str):
        return None

    match = re.match(r"(\d+)'\s*(\d+)\"?", height_str.strip())
    if not match:
        return None

    feet, inches = int(match.group(1)), int(match.group(2))
    return feet * 12 + inches


def fetch_player_heights(mlbam_ids: list[int], batch_size: int = 100) -> pd.DataFrame:
    """Batch-fetch listed heights from the public MLB Stats API."""
    unique_ids = sorted({int(pid) for pid in mlbam_ids})
    rows: list[dict[str, int]] = []

    for start in range(0, len(unique_ids), batch_size):
        batch = unique_ids[start : start + batch_size]
        response = requests.get(
            MLB_PEOPLE_URL,
            params={"personIds": ",".join(str(pid) for pid in batch)},
            timeout=60,
        )
        response.raise_for_status()

        for person in response.json().get("people", []):
            height_inches = parse_height_to_inches(person.get("height"))
            if height_inches is not None:
                rows.append(
                    {"key_mlbam": int(person["id"]), "height_inches": height_inches}
                )

        time.sleep(0.25)

    return pd.DataFrame(rows)


def month_end(year: int, month: int) -> date:
    return date(year, month, monthrange(year, month)[1])


def fetch_season_pitch_data(year: int) -> pd.DataFrame:
    """Pull regular-season Statcast pitch rows for one season, month by month."""
    season_frames: list[pd.DataFrame] = []

    for month in range(4, 11):
        start_dt = date(year, month, 1).isoformat()
        end_dt = month_end(year, month).isoformat()
        print(f"  Downloading {start_dt} to {end_dt}...")

        try:
            raw_data = statcast(start_dt=start_dt, end_dt=end_dt)
        except Exception as exc:
            print(f"  Warning: failed {year}-{month:02d}: {exc}")
            continue

        if raw_data.empty:
            print(f"  No rows returned for {year}-{month:02d}.")
            continue

        missing_cols = [col for col in TARGET_COLS if col not in raw_data.columns]
        if missing_cols:
            raise ValueError(
                f"Statcast response for {year}-{month:02d} is missing columns: {missing_cols}"
            )

        if "game_type" in raw_data.columns:
            raw_data = raw_data[raw_data["game_type"] == "R"]

        pitch_rows = raw_data[TARGET_COLS].dropna()
        print(f"  Kept {len(pitch_rows):,} pitches with complete arm-angle fields.")
        season_frames.append(pitch_rows)
        time.sleep(2)

    if not season_frames:
        return pd.DataFrame(columns=TARGET_COLS)

    return pd.concat(season_frames, ignore_index=True)


def aggregate_pitcher_seasons(
    pitch_data: pd.DataFrame, min_pitches: int = 50
) -> pd.DataFrame:
    """Collapse pitch-level Statcast rows to one seasonal median per pitcher."""
    grouped = (
        pitch_data.groupby(["pitcher", "p_throws"], as_index=False)
        .agg(
            pitch_count=("arm_angle", "size"),
            release_pos_x=("release_pos_x", "median"),
            release_pos_z=("release_pos_z", "median"),
            release_extension=("release_extension", "median"),
            arm_angle=("arm_angle", "median"),
        )
    )

    return grouped[grouped["pitch_count"] >= min_pitches].reset_index(drop=True)


def season_checkpoint_path(year: int) -> Path:
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    return CHECKPOINT_DIR / f"season_{year}.csv"


def load_season_checkpoint(year: int) -> pd.DataFrame | None:
    path = season_checkpoint_path(year)
    if not path.exists():
        return None
    print(f"  Loading cached checkpoint for {year} from {path}")
    return pd.read_csv(path)


def save_season_checkpoint(aggregated: pd.DataFrame, year: int) -> None:
    path = season_checkpoint_path(year)
    aggregated.to_csv(path, index=False)
    print(f"  Checkpoint saved: {path}")


def scrape_arm_angle_training_data(
    start_year: int = 2022,
    end_year: int = 2026,
    min_pitches: int = 50,
) -> pd.DataFrame | None:
    print("Step 1: Downloading pitch-level Statcast data...")
    seasonal_dfs: list[pd.DataFrame] = []

    for year in range(start_year, end_year + 1):
        print(f"\n--- Fetching pitch data for the {year} season ---")
        cached = load_season_checkpoint(year)
        if cached is not None:
            seasonal_dfs.append(cached)
            continue

        season_pitches = fetch_season_pitch_data(year)

        if season_pitches.empty:
            print(f"No usable pitch data for {year}.")
            continue

        aggregated = aggregate_pitcher_seasons(season_pitches, min_pitches=min_pitches)
        aggregated["season"] = year
        print(
            f"Aggregated {len(aggregated):,} pitcher-season rows "
            f"(min {min_pitches} pitches each)."
        )
        save_season_checkpoint(aggregated, year)
        seasonal_dfs.append(aggregated)

    if not seasonal_dfs:
        print("No data compiled. Pipeline stopped.")
        return None

    full_pitch_summary = pd.concat(seasonal_dfs, ignore_index=True)

    print("\nStep 2: Fetching player heights from the MLB Stats API...")
    player_height_lookup = fetch_player_heights(full_pitch_summary["pitcher"].tolist())
    print(f"Loaded {len(player_height_lookup):,} player height mappings.")

    print("\nStep 3: Merging pitch summaries with player heights...")
    final_dataset = pd.merge(
        full_pitch_summary,
        player_height_lookup,
        left_on="pitcher",
        right_on="key_mlbam",
        how="inner",
    )

    throws_map = {"R": "Right", "L": "Left"}
    final_dataset["PitcherThrows"] = final_dataset["p_throws"].map(throws_map)

    final_dataset = final_dataset.rename(
        columns={
            "pitcher": "mlbam_id",
            "release_pos_x": "RelSide",
            "release_pos_z": "RelHeight",
            "release_extension": "Extension",
            "arm_angle": "savant_arm_angle",
            "height_inches": "HeightInches",
        }
    )

    final_dataset = final_dataset[
        [
            "mlbam_id",
            "season",
            "pitch_count",
            "PitcherThrows",
            "RelSide",
            "RelHeight",
            "Extension",
            "HeightInches",
            "savant_arm_angle",
        ]
    ]

    output_filename = f"mlb_arm_angle_training_{start_year}_{end_year}.csv"
    final_dataset.to_csv(output_filename, index=False)
    print(f"Success! Data saved to {output_filename} ({len(final_dataset):,} rows).")

    return final_dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape MLB arm-angle training data from Statcast.")
    parser.add_argument("--start-year", type=int, default=2022)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--min-pitches", type=int, default=50)
    args = parser.parse_args()

    train_df = scrape_arm_angle_training_data(
        start_year=args.start_year,
        end_year=args.end_year,
        min_pitches=args.min_pitches,
    )
