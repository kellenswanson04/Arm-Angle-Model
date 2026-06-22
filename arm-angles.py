from __future__ import annotations

import logging
import math
import re
import sys
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog

import joblib
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Circle, Polygon

# --- User configuration -------------------------------------------------------
PITCHER_TEAM = "EXA_MPL"

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "arm-angle-model.pkl"
BACKDROP_DIR = PROJECT_ROOT / "back-arm-angles"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"

CANVAS_WIDTH_PX = 396
CANVAS_HEIGHT_PX = 542

PIVOT_Y_BY_SLOT = {
    "high": 162.5,
    "middle": 201.0,
    "low": 269.0,
}

# Savant-style arm wedge (fixed geometry; angle only changes direction).
ARM_WEDGE_LENGTH_PX = 112.0
ARM_WIDTH_SHOULDER_PX = 24.0
ARM_WIDTH_TIP_PX = 11.0
ARM_SHOULDER_INSET_PX = 10.0
ARM_SHOULDER_CORNER_RADIUS_PX = 10.0
RELEASE_RING_RADIUS_PX = 8.0
RELEASE_RING_LW = 3.75
SAVANT_LABEL_COLOR = "#6892a2"
LABEL_FONT_FAMILY = "Bahnschrift"
LABEL_FONT_SIZE_PX = 14
ANGLE_LABEL_FONT_SIZE_PX = 14
ANGLE_VALUE_FONT_SIZE_PX = 26
ANGLE_LABEL_LINE_SPACING_PX = 4
ANGLE_VALUE_Y_OFFSET_PX = 3

REQUIRED_COLUMNS = [
    "PitcherTeam",
    "Pitcher",
    "PitcherThrows",
    "RelSide",
    "RelHeight",
    "Extension",
]

MIN_HEIGHT_IN = 60
MAX_HEIGHT_IN = 90

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _bold_label_font(size: float) -> font_manager.FontProperties:
    return font_manager.FontProperties(
        family=LABEL_FONT_FAMILY,
        weight="bold",
        size=size,
    )


def _font_height_px(fontsize_pt: float, dpi: float = 100) -> float:
    """Convert matplotlib font size (points) to canvas pixels."""
    return fontsize_pt * dpi / 72.0


@dataclass(frozen=True)
class PitcherProfile:
    name: str
    team: str
    pitcher_throws: str
    handedness: str  # "right" or "left"
    rel_side_ft: float
    rel_height_ft: float
    extension_ft: float
    height_inches: int
    estimated_arm_angle: float

    @property
    def handedness_key(self) -> str:
        return self.handedness

    @property
    def slot(self) -> str:
        angle = self.estimated_arm_angle
        if angle >= 40:
            return "high"
        if angle >= 10:
            return "middle"
        return "low"

    @property
    def backdrop_filename(self) -> str:
        return f"{self.slot}_{self.handedness_key}_back.png"

    @property
    def output_filename(self) -> str:
        return f"{_format_pitcher_filename(self.name)}_ArmAngle.png"


def resolve_handedness(pitcher_throws: str, rel_side_ft: float) -> str:
    """
    Resolve RHP/LHP from TrackMan PitcherThrows, with RelSide fallback.

    TrackMan release side: RHP is typically negative RelSide, LHP positive.
    """
    raw = str(pitcher_throws).strip().lower()

    left_tokens = {"left", "l", "lh", "lhp", "left-handed", "left handed", "left_hand"}
    right_tokens = {"right", "r", "rh", "rhp", "right-handed", "right handed", "right_hand"}

    if raw in left_tokens or raw.startswith("left"):
        return "left"
    if raw in right_tokens or raw.startswith("right"):
        return "right"

    if rel_side_ft < 0:
        logger.warning(
            "Unrecognized PitcherThrows %r; inferring RHP from RelSide (%.2f ft).",
            pitcher_throws,
            rel_side_ft,
        )
        return "right"

    logger.warning(
        "Unrecognized PitcherThrows %r; inferring LHP from RelSide (%.2f ft).",
        pitcher_throws,
        rel_side_ft,
    )
    return "left"


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Match the training feature pipeline in arm-angle.py exactly."""
    processed = df.copy()
    processed["abs_rel_x"] = processed["RelSide"].abs() * 12
    processed["rel_z"] = processed["RelHeight"] * 12
    processed["extension_inches"] = processed["Extension"] * 12
    processed["is_lh"] = processed.apply(
        lambda row: int(resolve_handedness(row["PitcherThrows"], row["RelSide"]) == "left"),
        axis=1,
    )
    feature_cols = ["abs_rel_x", "rel_z", "extension_inches", "HeightInches", "is_lh"]
    return processed[feature_cols]


def categorize_slot(angle: float) -> str:
    if angle >= 40:
        return "high"
    if angle >= 10:
        return "middle"
    return "low"


def _format_pitcher_filename(pitcher_name: str) -> str:
    name = pitcher_name.strip()
    if "," in name:
        last, first = (part.strip() for part in name.split(",", 1))
    else:
        parts = name.split()
        if len(parts) >= 2:
            last, first = parts[-1], " ".join(parts[:-1])
        else:
            last, first = name, "Pitcher"

    def sanitize(value: str) -> str:
        return re.sub(r"[^\w\-]+", "", value.replace(" ", "_"))

    return f"{sanitize(last)}_{sanitize(first)}"


def select_trackman_csv() -> Path | None:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    filepath = filedialog.askopenfilename(
        parent=root,
        title="Select TrackMan CSV",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
    )
    root.destroy()
    if not filepath:
        return None
    return Path(filepath)


def prompt_height_inches(pitcher_name: str) -> int | None:
    while True:
        raw = input(f"Enter height in inches for {pitcher_name}: ").strip()
        if raw.lower() == "skip":
            logger.warning("Skipping %s at user request.", pitcher_name)
            return None
        try:
            height = int(raw)
        except ValueError:
            logger.warning("Invalid height %r for %s. Enter inches, or type 'skip'.", raw, pitcher_name)
            continue

        if MIN_HEIGHT_IN <= height <= MAX_HEIGHT_IN:
            return height

        logger.warning(
            "Height %s in outside expected range (%s-%s inches) for %s.",
            height,
            MIN_HEIGHT_IN,
            MAX_HEIGHT_IN,
            pitcher_name,
        )
        retry = input("Use this height anyway? [y/N/skip]: ").strip().lower()
        if retry == "y":
            return height
        if retry == "skip":
            logger.warning("Skipping %s.", pitcher_name)
            return None


def load_trackman_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")
    return df


def load_model() -> object:
    if not MODEL_PATH.exists():
        print("Model Path not found")
        sys.exit(1)
    return joblib.load(MODEL_PATH)


def aggregate_team_pitchers(df: pd.DataFrame, team: str) -> pd.DataFrame:
    team_df = df[df["PitcherTeam"].astype(str).str.strip() == team.strip()].copy()
    if team_df.empty:
        raise ValueError(f"No rows found for PitcherTeam={team!r}.")

    return (
        team_df.groupby(["Pitcher", "PitcherThrows"], as_index=False)
        .agg(
            RelSide=("RelSide", "median"),
            RelHeight=("RelHeight", "median"),
            Extension=("Extension", "median"),
            pitch_count=("RelSide", "size"),
        )
        .sort_values("Pitcher", key=lambda s: s.str.lower())
    )


def build_pitcher_profiles(grouped: pd.DataFrame, team: str) -> list[PitcherProfile]:
    model = load_model()
    profiles: list[PitcherProfile] = []

    for row in grouped.itertuples(index=False):
        pitcher_name = str(row.Pitcher)
        height = prompt_height_inches(pitcher_name)
        if height is None:
            logger.warning("Skipping %s due to invalid height input.", pitcher_name)
            continue

        feature_row = pd.DataFrame(
            [
                {
                    "RelSide": row.RelSide,
                    "RelHeight": row.RelHeight,
                    "Extension": row.Extension,
                    "PitcherThrows": row.PitcherThrows,
                    "HeightInches": height,
                }
            ]
        )
        features = prepare_features(feature_row)
        predicted_angle = float(model.predict(features)[0])
        handedness = resolve_handedness(str(row.PitcherThrows), float(row.RelSide))

        profile = PitcherProfile(
            name=pitcher_name,
            team=team,
            pitcher_throws=str(row.PitcherThrows),
            handedness=handedness,
            rel_side_ft=float(row.RelSide),
            rel_height_ft=float(row.RelHeight),
            extension_ft=float(row.Extension),
            height_inches=height,
            estimated_arm_angle=predicted_angle,
        )
        profiles.append(profile)
        logger.info(
            "Predicted arm angle for %s: %.1f° (%s slot, %s)",
            pitcher_name,
            predicted_angle,
            profile.slot,
            profile.handedness_key,
        )

    return profiles


def _shoulder_pixel(slot: str) -> tuple[float, float]:
    """Pivot matches the red-dot anchor baked into each Savant backdrop PNG."""
    return CANVAS_WIDTH_PX / 2.0, PIVOT_Y_BY_SLOT[slot]


def _arm_tip_pixel(
    shoulder_x: float,
    shoulder_y: float,
    arm_angle_deg: float,
    handedness: str,
) -> tuple[float, float]:
    """
    Savant arm-angle convention on back-view templates:
      0°  = horizontal (sidearm)
      +°  = above horizontal (toward over-the-top)
      -°  = below horizontal (toward submarine)

    RHP wedge extends toward +x; LHP mirrors toward -x.
    """
    radians = math.radians(arm_angle_deg)
    reach = ARM_WEDGE_LENGTH_PX
    dx = reach * math.cos(radians)
    dy = reach * math.sin(radians)

    if handedness == "right":
        tip_x = shoulder_x + dx
    else:
        tip_x = shoulder_x - dx

    tip_y = shoulder_y - dy
    return tip_x, tip_y


def _arm_base_pixel(
    shoulder_x: float,
    shoulder_y: float,
    tip_x: float,
    tip_y: float,
) -> tuple[float, float]:
    """Offset wedge base slightly back into the shoulder/torso."""
    dx = tip_x - shoulder_x
    dy = tip_y - shoulder_y
    length = math.hypot(dx, dy)
    if length == 0:
        return shoulder_x, shoulder_y

    ux, uy = dx / length, dy / length
    return (
        shoulder_x - ux * ARM_SHOULDER_INSET_PX,
        shoulder_y - uy * ARM_SHOULDER_INSET_PX,
    )


def _tapered_arm_polygon(
    start: tuple[float, float],
    end: tuple[float, float],
    width_start: float,
    width_end: float,
    shoulder_corner_radius: float = ARM_SHOULDER_CORNER_RADIUS_PX,
) -> list[tuple[float, float]]:
    x0, y0 = start
    x1, y1 = end
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length == 0:
        return []

    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    half_start = width_start / 2.0
    half_end = width_end / 2.0

    p_shoulder_a = (x0 + px * half_start, y0 + py * half_start)
    p_shoulder_b = (x0 - px * half_start, y0 - py * half_start)
    p_tip_a = (x1 - px * half_end, y1 - py * half_end)
    p_tip_b = (x1 + px * half_end, y1 + py * half_end)

    corners = [p_shoulder_a, p_shoulder_b, p_tip_a, p_tip_b]
    if shoulder_corner_radius <= 0:
        return corners

    prev_pts = [p_tip_b, p_shoulder_a, p_shoulder_b, p_tip_a]
    next_pts = [p_shoulder_b, p_tip_a, p_tip_b, p_shoulder_a]

    points: list[tuple[float, float]] = []
    for idx, corner in enumerate(corners):
        if idx in (0, 1):
            arc = _fillet_corner(
                corner,
                prev_pts[idx],
                next_pts[idx],
                shoulder_corner_radius,
            )
            if not arc:
                points.append(corner)
                continue
            if points and _points_close(points[-1], arc[0]):
                arc = arc[1:]
            points.extend(arc)
        else:
            if points and _points_close(points[-1], corner):
                continue
            points.append(corner)

    return points


def _points_close(a: tuple[float, float], b: tuple[float, float], eps: float = 1e-6) -> bool:
    return math.hypot(a[0] - b[0], a[1] - b[1]) <= eps


def _fillet_corner(
    corner: tuple[float, float],
    prev_pt: tuple[float, float],
    next_pt: tuple[float, float],
    radius: float,
    segments: int = 8,
) -> list[tuple[float, float]]:
    """Replace a sharp shoulder corner with a rounded interior fillet."""
    v1x = corner[0] - prev_pt[0]
    v1y = corner[1] - prev_pt[1]
    v2x = next_pt[0] - corner[0]
    v2y = next_pt[1] - corner[1]
    len1 = math.hypot(v1x, v1y)
    len2 = math.hypot(v2x, v2y)
    if len1 == 0 or len2 == 0:
        return [corner]

    u1x, u1y = v1x / len1, v1y / len1
    u2x, u2y = v2x / len2, v2y / len2

    dot = max(-1.0, min(1.0, u1x * u2x + u1y * u2y))
    theta = math.acos(dot)
    if theta < 1e-4:
        return [corner]

    trim = radius / math.tan(theta / 2.0)
    trim = min(trim, len1 * 0.45, len2 * 0.45)
    if trim <= 0:
        return [corner]

    effective_radius = trim * math.tan(theta / 2.0)
    bis_x = u1x + u2x
    bis_y = u1y + u2y
    bis_len = math.hypot(bis_x, bis_y)
    if bis_len == 0:
        return [corner]
    bis_x /= bis_len
    bis_y /= bis_len

    center_dist = effective_radius / math.sin(theta / 2.0)
    cx = corner[0] + bis_x * center_dist
    cy = corner[1] + bis_y * center_dist

    t_start = (corner[0] - u1x * trim, corner[1] - u1y * trim)
    t_end = (corner[0] + u2x * trim, corner[1] + u2y * trim)

    start_angle = math.atan2(t_start[1] - cy, t_start[0] - cx)
    end_angle = math.atan2(t_end[1] - cy, t_end[0] - cx)
    sweep = end_angle - start_angle
    while sweep <= 0:
        sweep += 2 * math.pi
    while sweep > math.pi:
        sweep -= 2 * math.pi

    arc_points = [t_start]
    for i in range(1, segments):
        angle = start_angle + sweep * (i / segments)
        arc_points.append(
            (cx + effective_radius * math.cos(angle), cy + effective_radius * math.sin(angle))
        )
    arc_points.append(t_end)
    return arc_points


def _draw_savant_arm(ax: plt.Axes, profile: PitcherProfile) -> None:
    shoulder = _shoulder_pixel(profile.slot)
    tip = _arm_tip_pixel(
        shoulder[0],
        shoulder[1],
        profile.estimated_arm_angle,
        profile.handedness_key,
    )
    base = _arm_base_pixel(shoulder[0], shoulder[1], tip[0], tip[1])

    wedge = _tapered_arm_polygon(
        base,
        tip,
        ARM_WIDTH_SHOULDER_PX,
        ARM_WIDTH_TIP_PX,
    )
    if wedge:
        ax.add_patch(
            Polygon(
                wedge,
                closed=True,
                facecolor="#111111",
                edgecolor="#111111",
                linewidth=0,
                joinstyle="round",
                zorder=4,
            )
        )

    ax.add_patch(
        Circle(
            tip,
            radius=RELEASE_RING_RADIUS_PX,
            fill=True,
            facecolor="white",
            edgecolor="#111111",
            linewidth=RELEASE_RING_LW,
            zorder=5,
        )
    )


def _draw_savant_angle_labels(ax: plt.Axes, arm_angle: float) -> None:
    label_x = CANVAS_WIDTH_PX - 20
    degree_y = CANVAS_HEIGHT_PX - 14 + ANGLE_VALUE_Y_OFFSET_PX
    value_height = _font_height_px(ANGLE_VALUE_FONT_SIZE_PX)
    text_kwargs = {
        "ha": "right",
        "va": "bottom",
        "zorder": 6,
    }

    ax.text(
        label_x,
        degree_y,
        f"{arm_angle:.0f}\u00b0",
        fontproperties=_bold_label_font(ANGLE_VALUE_FONT_SIZE_PX),
        color="#111111",
        **text_kwargs,
    )
    ax.text(
        label_x,
        degree_y - value_height - ANGLE_LABEL_LINE_SPACING_PX,
        "Arm Angle",
        fontproperties=_bold_label_font(ANGLE_LABEL_FONT_SIZE_PX),
        color=SAVANT_LABEL_COLOR,
        **text_kwargs,
    )


def render_visual(profile: PitcherProfile, backdrop_path: Path, output_path: Path) -> None:
    dpi = 100
    fig, ax = plt.subplots(
        figsize=(CANVAS_WIDTH_PX / dpi, CANVAS_HEIGHT_PX / dpi),
        dpi=dpi,
    )
    fig.patch.set_facecolor("white")

    backdrop = mpimg.imread(backdrop_path)
    ax.imshow(
        backdrop,
        extent=[0, CANVAS_WIDTH_PX, CANVAS_HEIGHT_PX, 0],
        origin="upper",
        aspect="equal",
        zorder=1,
    )

    _draw_savant_arm(ax, profile)

    throws_label = "RHP" if profile.handedness_key == "right" else "LHP"
    ax.text(
        16,
        CANVAS_HEIGHT_PX - 14,
        f"{profile.name}\n{profile.team} | {throws_label}",
        fontproperties=_bold_label_font(LABEL_FONT_SIZE_PX),
        color="#1f2937",
        va="bottom",
        ha="left",
        zorder=6,
    )
    _draw_savant_angle_labels(ax, profile.estimated_arm_angle)

    ax.set_xlim(0, CANVAS_WIDTH_PX)
    ax.set_ylim(CANVAS_HEIGHT_PX, 0)
    ax.set_position([0, 0, 1, 1])
    ax.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path,
        dpi=dpi,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0,
    )
    plt.close(fig)


def generate_visuals(profiles: list[PitcherProfile]) -> list[Path]:
    saved: list[Path] = []

    for profile in profiles:
        backdrop_path = BACKDROP_DIR / profile.backdrop_filename
        if not backdrop_path.exists():
            logger.warning("Backdrop missing for %s (%s). Skipping.", profile.name, backdrop_path.name)
            continue

        output_path = OUTPUT_ROOT / _sanitize_team_dir(profile.team) / profile.output_filename
        try:
            render_visual(profile, backdrop_path, output_path)
            saved.append(output_path)
            logger.info("Saved visualization: %s", output_path)
        except Exception as exc:
            logger.warning("Failed to render %s: %s", profile.name, exc)

    return saved


def _sanitize_team_dir(team: str) -> str:
    return re.sub(r"[^\w\-]+", "_", team.strip())


def main() -> int:
    try:
        csv_path = select_trackman_csv()
        if csv_path is None:
            print("No CSV selected.")
            return 1
        team = PITCHER_TEAM.strip()
        if not team or team == "YourTeamNameHere":
            logger.error("Set PITCHER_TEAM at the top of arm-angles.py before running.")
            return 1

        df = load_trackman_csv(csv_path)
        grouped = aggregate_team_pitchers(df, team)
        logger.info("Found %s pitcher(s) for %s.", len(grouped), team)

        profiles = build_pitcher_profiles(grouped, team)
        if not profiles:
            logger.error("No pitcher profiles were created.")
            return 1

        saved = generate_visuals(profiles)
        if not saved:
            logger.error("No visualizations were saved.")
            return 1

        output_dir = OUTPUT_ROOT / _sanitize_team_dir(team)
        print(f"\nCompleted. Saved {len(saved)} image(s) to {output_dir}/")
        return 0

    except KeyboardInterrupt:
        print("\nCancelled by user.")
        return 130
    except Exception as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
