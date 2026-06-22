# ArmAngleModel

Estimate **Baseball Savant-style arm angle** from **TrackMan** release data and generate Savant-style back-view arm angle graphics for college pitchers—without official shoulder tracking/measurements.

The project trains a model on MLB Statcast pitch data (where Savant arm angle is known), then applies that model to TrackMan CSV data.

---

## Overview

| Component | Role |
|-----------|------|
| `mlb-training-data-scrape.py` | One-time setup: builds MLB training CSV from Statcast |
| `download_savant_backdrops.py` | One-time setup: downloads Savant backdrop PNGs |
| `model-builder.py` | Trains `arm-angle-model.pkl` from the training CSV |
| `arm-angles.py` | **Production script** — reads TrackMan data, predicts angles, renders PNGs |

### Examples

| High slot (LHP) | Middle slot (RHP) |
|:---:|:---:|
| ![High slot LHP example](Example-Output/HighLHP_EX_ArmAngle.png) | ![Middle slot RHP example](Example-Output/MiddleRHP_EX_ArmAngle.png) |

**Typical workflow**

1. Run setup scripts once (training data + backdrops).
2. Train the model with `model-builder.py`.
3. Run `arm-angles.py` against a TrackMan CSV whenever you need new graphics.

---

## `arm-angle-model.pkl`

The serialized model is a **scikit-learn `RandomForestRegressor`** trained to predict Savant arm angle (degrees) from release geometry and pitcher metadata.

### Features

| Feature | Source | Description |
|---------|--------|-------------|
| `abs_rel_x` | TrackMan `RelSide` | Absolute horizontal release position, converted to inches (`\|RelSide\| × 12`) |
| `rel_z` | TrackMan `RelHeight` | Vertical release height in inches (`RelHeight × 12`) |
| `extension_inches` | TrackMan `Extension` | Release extension in inches (`Extension × 12`) |
| `HeightInches` | User prompt | Pitcher height in inches (not in TrackMan export) |
| `is_lh` | `PitcherThrows` / `RelSide` | `1` for left-handed, `0` for right-handed |

### Target

- `savant_arm_angle` — median Statcast arm angle from MLB training data

### Training settings (`model-builder.py`)

- Algorithm: `RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)`
- Train/test split: 80/20
- Output: `arm-angle-model.pkl` in the project root

The feature engineering in `model-builder.py` must stay aligned with `prepare_features()` in `arm-angles.py` so inference matches training.

---

## `model-builder.py`

Trains and saves the arm angle model.

**Input:** `mlb_arm_angle_training_2022_2026.csv` (or update `TRAINING_CSV` in the script)

**What it does**

1. Loads the MLB training CSV produced by `mlb-training-data-scrape.py`.
2. Engineers the five model features listed above.
3. Fits a random forest on `savant_arm_angle`.
4. Prints validation **R²** and **RMSE** (degrees).
5. Writes `arm-angle-model.pkl`.

---

## `arm-angles.py`

Main script for **TrackMan → predicted arm angle → Savant-style PNG**.

### Configuration

Set at the top of the file:

```python
PITCHER_TEAM = "YOUR_TEAM_CODE"  # must match TrackMan PitcherTeam column
```

Paths (defaults):

| Path | Purpose |
|------|---------|
| `arm-angle-model.pkl` | Trained model (required) |
| `back-arm-angles/` | Savant backdrop PNGs by slot and handedness |
| `outputs/{PitcherTeam}/` | Generated images |

### TrackMan input

1. A file dialog prompts you to select a **TrackMan CSV**.
2. Rows are filtered to `PITCHER_TEAM`.
3. Pitchers are grouped by `Pitcher` + `PitcherThrows`; medians are taken for:
   - `RelSide`
   - `RelHeight`
   - `Extension`

**Required CSV columns**

- `PitcherTeam`
- `Pitcher`
- `PitcherThrows`
- `RelSide`
- `RelHeight`
- `Extension`

### Height prompts

TrackMan does not include roster height. For each pitcher (alphabetical order), the script prompts:

```
Enter height in inches for Last, First:
```

Type `skip` to skip a pitcher. Expected range is 60–90 inches, with an optional override.

### Handedness

`PitcherThrows` is parsed (`Right`, `Left`, `RHP`, `LHP`, `R`, `L`, etc.). If ambiguous, **RelSide** is used as a fallback (negative → RHP, positive → LHP on back view).

### Prediction and slot selection

The model predicts arm angle in degrees. A **backdrop slot** is chosen from the angle:

| Predicted angle | Slot | Example backdrop |
|-----------------|------|------------------|
| ≥ 40° | `high` | `high_right_back.png` |
| 10°–40° | `middle` | `middle_left_back.png` |
| < 10° | `low` | `low_right_back.png` |

Handedness selects `right` vs `left` in the filename.

### Visualization

Each output is a **396×542** PNG matching Savant back-view framing:

- Official Savant silhouette backdrop (from `back-arm-angles/`)
- Black tapered arm wedge from the shoulder pivot (red dot on backdrop)
- White release ring at the arm tip
- Bottom-left: pitcher name, team, RHP/LHP
- Bottom-right: **Arm Angle** label and predicted value (e.g. `45°`)

**Output naming:** `outputs/{PitcherTeam}/{LastName_FirstName}_ArmAngle.png`

---

## Project setup

### `mlb-training-data-scrape.py`

Builds the MLB training dataset used by `model-builder.py`.

- Pulls pitch-level **Statcast** data (via `pybaseball`) by season and month
- Keeps regular-season rows with complete arm-angle fields
- Aggregates to one median row per pitcher-season (minimum pitch count, default 50)
- Joins **MLB Stats API** player heights
- Writes `mlb_arm_angle_training_{start_year}_{end_year}.csv`
- Caches per-season progress under `scrape_checkpoints/`

```bash
pip install pandas requests pybaseball
python mlb-training-data-scrape.py
```

Optional flags: `--start-year`, `--end-year`, `--min-pitches`

### `download_savant_backdrops.py`

Downloads Baseball Savant back-view arm-angle **SVG** templates and converts them to transparent **396×542 PNGs** in `back-arm-angles/`.

- Fetches six templates: high / middle / low × right / left
- Savant URL slot `top` maps to the **high** slot
- Crops and aligns each image so the shoulder pivot matches the rendering grid in `arm-angles.py`

---

## Credits

- **Author** - Kellen Swanson
- **Baseball Savant / MLB** — Arm angle methodology, terminology, and back-view visualization templates ([baseballsavant.mlb.com](https://baseballsavant.mlb.com)).