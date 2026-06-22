"""
Download Baseball Savant arm-angle back-view SVG assets and render transparent PNGs.

Setup (engine + HTTP):
    pip install requests cairosvg pillow

Savant uses the URL slot prefix ``top`` for over-the-top (high) templates.

Output framing matches ``front-arm-angles/``: 396x542 PNGs with the red
shoulder pivot dot centered on the same anchor grid used by the front templates.
"""

from __future__ import annotations

import re
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import cairosvg
import requests

BASE_URL = (
    "https://baseballsavant.mlb.com/sections/player-update/images/arm-angles/"
    "SavantPitchers_{slot}_{handedness}_back.svg"
)
OUTPUT_DIR = Path("back-arm-angles")
OUTPUT_WIDTH_PX = 396
OUTPUT_HEIGHT_PX = 542
VIEWBOX_WIDTH = 90.0
VIEWBOX_HEIGHT = 130.0
REQUEST_TIMEOUT_SEC = 30
MAX_RETRIES = 3
RETRY_DELAY_SEC = 2.0

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)

# Pivot Y targets derived from front-arm-angles reference PNGs (red dot position).
PIVOT_Y_BY_SLOT = {
    "high": 162.5,
    "middle": 201.0,
    "low": 269.0,
}

TEMPLATE_MATRIX: list[tuple[str, str, str]] = [
    ("high", "top", "right"),
    ("middle", "mid", "right"),
    ("low", "low", "right"),
    ("high", "top", "left"),
    ("middle", "mid", "left"),
    ("low", "low", "left"),
]

BACKGROUND_FILL_PATTERN = re.compile(
    r"^(#fff(?:fff)?|#ffffff|white|#f[0-9a-f]{5}|#e[0-9a-f]{5}|#d[0-9a-f]{5}|#cfd|#cfe0de)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TemplateJob:
    slot_label: str
    url_slot: str
    handedness: str

    @property
    def url(self) -> str:
        return BASE_URL.format(slot=self.url_slot, handedness=self.handedness)

    @property
    def output_filename(self) -> str:
        return f"{self.slot_label}_{self.handedness}_back.png"


def _svg_tag(local_name: str) -> str:
    return f"{{{SVG_NS}}}{local_name}"


def _class_tokens(element: ET.Element) -> set[str]:
    raw = element.get("class") or element.get("className") or ""
    return {token.strip() for token in raw.split() if token.strip()}


def _is_background_rect(element: ET.Element) -> bool:
    if element.tag != _svg_tag("rect"):
        return False

    fill = (element.get("fill") or "").strip().lower()
    if fill in {"none", "transparent"}:
        return False

    style = element.get("style") or ""
    if "fill:none" in style.replace(" ", "") or "fill:transparent" in style.replace(" ", ""):
        return False

    if not fill:
        try:
            width = float(element.get("width", "0"))
            height = float(element.get("height", "0"))
        except ValueError:
            return False
        return width >= 100 and height >= 100

    return bool(BACKGROUND_FILL_PATTERN.match(fill))


def _find_pivot(element: ET.Element) -> tuple[float, float]:
    for circle in element.iter(_svg_tag("circle")):
        if "cls-4" in _class_tokens(circle):
            return float(circle.get("cx", "0")), float(circle.get("cy", "0"))
    raise ValueError("No cls-4 shoulder pivot circle found in SVG.")


def _dedupe_pivot_circles(root: ET.Element) -> None:
    """Savant SVGs duplicate the release circle; keep a single marker."""
    seen = False
    for parent in root.iter():
        for child in list(parent):
            if child.tag == _svg_tag("circle") and "cls-4" in _class_tokens(child):
                if seen:
                    parent.remove(child)
                else:
                    seen = True


def preprocess_svg(svg_bytes: bytes, slot_label: str) -> bytes:
    """
    Strip artboard backgrounds, keep silhouette + grid + red pivot dot, and crop
    the viewBox so the pivot aligns with front-arm-angles framing.
    """
    root = ET.fromstring(svg_bytes)

    for parent in root.iter():
        for child in list(parent):
            if _is_background_rect(child):
                parent.remove(child)

    _dedupe_pivot_circles(root)
    pivot_x, pivot_y = _find_pivot(root)

    pivot_px_x = OUTPUT_WIDTH_PX / 2.0
    pivot_px_y = PIVOT_Y_BY_SLOT[slot_label]

    min_x = pivot_x - (pivot_px_x / OUTPUT_WIDTH_PX) * VIEWBOX_WIDTH
    min_y = pivot_y - (pivot_px_y / OUTPUT_HEIGHT_PX) * VIEWBOX_HEIGHT

    root.set("viewBox", f"{min_x:.3f} {min_y:.3f} {VIEWBOX_WIDTH} {VIEWBOX_HEIGHT}")
    root.set("width", str(OUTPUT_WIDTH_PX))
    root.set("height", str(OUTPUT_HEIGHT_PX))
    root.set("style", "background-color: transparent;")

    style_block = root.find(f".//{_svg_tag('style')}")
    if style_block is not None and style_block.text:
        style_block.text = style_block.text.replace("background:", "/*background*/")

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def download_svg(url: str, session: requests.Session) -> bytes:
    last_error: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = session.get(
                url,
                timeout=REQUEST_TIMEOUT_SEC,
                headers={"User-Agent": "Mozilla/5.0 (ArmAngleModel backdrop fetch)"},
            )
            if response.status_code == 404:
                raise FileNotFoundError(f"Asset not found (404): {url}")
            response.raise_for_status()

            content_type = response.headers.get("Content-Type", "")
            if "svg" not in content_type and "<svg" not in response.text[:500].lower():
                raise ValueError(f"Unexpected content type for {url}: {content_type}")

            return response.content
        except (requests.RequestException, ValueError, FileNotFoundError) as exc:
            last_error = exc
            if attempt < MAX_RETRIES and not isinstance(exc, FileNotFoundError):
                time.sleep(RETRY_DELAY_SEC * attempt)
                continue
            raise

    raise RuntimeError(f"Failed to download {url}") from last_error


def svg_to_png(svg_bytes: bytes, output_path: Path) -> None:
    png_bytes = cairosvg.svg2png(
        bytestring=svg_bytes,
        output_width=OUTPUT_WIDTH_PX,
        output_height=OUTPUT_HEIGHT_PX,
    )
    output_path.write_bytes(png_bytes)


def build_jobs() -> list[TemplateJob]:
    return [
        TemplateJob(slot_label=slot_label, url_slot=url_slot, handedness=handedness)
        for slot_label, url_slot, handedness in TEMPLATE_MATRIX
    ]


def generate_backdrops(output_dir: Path = OUTPUT_DIR) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    saved: list[Path] = []
    failures: list[str] = []

    for job in build_jobs():
        print(f"Fetching {job.url}")
        try:
            raw_svg = download_svg(job.url, session)
            cleaned_svg = preprocess_svg(raw_svg, job.slot_label)
            output_path = output_dir / job.output_filename
            svg_to_png(cleaned_svg, output_path)
            saved.append(output_path)
            print(f"  Saved {output_path}")
        except Exception as exc:
            failures.append(f"{job.output_filename}: {exc}")
            print(f"  ERROR: {exc}", file=sys.stderr)

    if failures:
        print("\nCompleted with errors:", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)

    if not saved:
        raise RuntimeError("No backdrop PNGs were generated.")

    return saved


if __name__ == "__main__":
    paths = generate_backdrops()
    print(f"\nGenerated {len(paths)} backdrop(s) in {OUTPUT_DIR}/")
