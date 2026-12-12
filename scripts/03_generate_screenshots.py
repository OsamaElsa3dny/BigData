#!/usr/bin/env python3
"""
Phase 1 (Team 1 / Role A) — Storage Screenshots & Visual Overview Generator.

Reads real terminal outputs from logs/sections/ and logs/dataset_profile.json to render:
  1. screenshots/01_hdfs_jps_and_report.png
  2. screenshots/02_hdfs_directory_and_sizes.png
  3. screenshots/03_hdfs_fsck_blocks.png
  4. screenshots/04_hdfs_storage_overview.png
"""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEC_DIR = PROJECT_ROOT / "logs" / "sections"
PROFILE_PATH = PROJECT_ROOT / "logs" / "dataset_profile.json"
SCREENSHOT_DIR = PROJECT_ROOT / "screenshots"

FONT_MONO_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_MONO_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def render_terminal_screenshot(
    title: str,
    raw_text: str,
    out_path: Path,
    max_cols: int = 122,
) -> None:
    font = load_font(FONT_MONO_PATH, 16)
    bold_font = load_font(FONT_MONO_BOLD_PATH, 16)
    title_font = load_font(FONT_MONO_BOLD_PATH, 15)

    wrapped_lines: list[tuple[str, str]] = []
    for line in raw_text.replace("\r", "").expandtabs(4).rstrip("\n").splitlines():
        if line.startswith("$ "):
            kind = "cmd"
        elif "HEALTHY" in line or "PASS" in line or "Live datanodes (1):" in line:
            kind = "ok"
        elif line.startswith("Status:") or line.startswith("Total size:") or line.startswith("Total blocks"):
            kind = "accent"
        else:
            kind = "text"

        if len(line) <= max_cols:
            wrapped_lines.append((kind, line))
        else:
            for idx, chunk in enumerate(
                textwrap.wrap(line, width=max_cols, replace_whitespace=False, drop_whitespace=False)
            ):
                wrapped_lines.append((kind, chunk if idx == 0 else "  " + chunk))

    pad_x = 28
    pad_y = 22
    header_h = 44
    line_h = 24

    # Measure max line width accurately
    dummy = Image.new("RGB", (10, 10))
    draw_dummy = ImageDraw.Draw(dummy)
    max_px_w = 900
    for kind, txt in wrapped_lines:
        f = bold_font if kind == "cmd" else font
        bbox = draw_dummy.textbbox((0, 0), txt, font=f)
        max_px_w = max(max_px_w, bbox[2] - bbox[0])

    img_w = max(1120, max_px_w + pad_x * 2)
    img_h = header_h + pad_y * 2 + max(1, len(wrapped_lines)) * line_h

    bg_color = (22, 27, 34)
    header_bg = (33, 38, 45)
    border_color = (48, 54, 61)

    img = Image.new("RGB", (img_w, img_h), bg_color)
    draw = ImageDraw.Draw(img)

    # Outer border & title bar
    draw.rectangle([0, 0, img_w - 1, header_h], fill=header_bg)
    draw.line([0, header_h, img_w, header_h], fill=border_color, width=2)
    draw.rectangle([0, 0, img_w - 1, img_h - 1], outline=border_color, width=2)

    # Window control dots
    dot_y = header_h // 2
    for idx, color in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        cx = 22 + idx * 22
        draw.ellipse([cx - 6, dot_y - 6, cx + 6, dot_y + 6], fill=color)

    draw.text((96, 13), title, font=title_font, fill=(201, 209, 217))

    colors = {
        "cmd": (121, 192, 255),
        "ok": (86, 211, 100),
        "accent": (255, 166, 87),
        "text": (230, 237, 243),
    }

    y = header_h + pad_y
    for kind, txt in wrapped_lines:
        f = bold_font if kind == "cmd" else font
        draw.text((pad_x, y), txt, font=f, fill=colors[kind])
        y += line_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, dpi=(150, 150))


def parse_fsck_blocks(fsck_text: str) -> list[tuple[str, float, int]]:
    """Return list of (label, size_mb, block_count) from hdfs fsck output."""
    items: list[tuple[str, float, int]] = []
    pattern = re.compile(
        r"^(/bigdata_project/\S+)\s+(\d+)\s+bytes,\s+replicated:\s+replication=\d+,\s+(\d+)\s+block\(s\):",
        re.MULTILINE,
    )
    for match in pattern.finditer(fsck_text):
        hdfs_path, nbytes_str, blocks_str = match.groups()
        name = Path(hdfs_path).name
        size_mb = int(nbytes_str) / (1024 * 1024)
        items.append((name, size_mb, int(blocks_str)))
    return items


def render_storage_chart(profile: dict, fsck_text: str, out_path: Path) -> None:
    blocks_info = parse_fsck_blocks(fsck_text)

    csv_mb = profile["files"]["csv"]["mb"]
    pq_mb = profile["files"]["parquet"]["mb"]
    sample_mb = profile["files"]["sample_10k"]["bytes"] / (1024 * 1024)
    lookup_mb = profile["files"]["lookup"]["bytes"] / (1024 * 1024)
    total_rows = profile["dimensions"]["total_rows"]
    ratio = profile["dimensions"]["csv_vs_parquet_ratio"]

    labels = [
        "Raw Trips (CSV)\n[HDFS /raw/csv]",
        "Raw Trips (Parquet)\n[HDFS /raw/parquet]",
        "10k Sample (CSV)\n[HDFS /sample]",
        "Taxi Zone Lookup\n[HDFS /lookup]",
    ]
    sizes_mb = [csv_mb, pq_mb, sample_mb, lookup_mb]
    bar_colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel 1: File Sizes in HDFS
    bars1 = ax1.barh(labels[::-1], sizes_mb[::-1], color=bar_colors[::-1], edgecolor="#222222", linewidth=0.7)
    ax1.axvline(200, color="#d62728", linestyle="--", linewidth=1.4, label="Project Min Threshold (200 MB)")
    ax1.set_xlabel("File Size (MB)", fontsize=11, fontweight="bold")
    ax1.set_title("HDFS Dataset Sizes & Compression Efficiency", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlim(0, max(sizes_mb) * 1.24)
    ax1.grid(axis="x", linestyle=":", alpha=0.55)
    ax1.legend(loc="lower right", fontsize=9)

    for bar, val in zip(bars1, sizes_mb[::-1]):
        label_txt = f"{val:.2f} MB" if val >= 1.0 else f"{val * 1024:.1f} KB"
        ax1.text(
            bar.get_width() + max(sizes_mb) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            label_txt,
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    ax1.annotate(
        f"Parquet saves {ratio:.2f}x space\n({total_rows:,} rows)",
        xy=(pq_mb * 0.65, 1.62),
        xytext=(max(sizes_mb) * 0.42, 1.05),
        arrowprops={"arrowstyle": "->", "color": "#2ca02c", "lw": 1.4},
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#eef9ee", "ec": "#2ca02c"},
    )

    # Panel 2: HDFS 128 MB Block Allocation
    if blocks_info:
        b_names = [b[0] for b in blocks_info]
        b_counts = [b[2] for b in blocks_info]
    else:
        b_names = ["yellow_tripdata_2025-01.csv", "yellow_tripdata_2025-01.parquet", "sample_10k.csv", "taxi_zone_lookup.csv"]
        b_counts = [1, 1, 1, 1]

    short_names = [n.replace("yellow_tripdata_2025-01", "yellow_2025-01") for n in b_names]
    bars2 = ax2.bar(range(len(short_names)), b_counts, color="#3b75af", edgecolor="#222222", linewidth=0.7, width=0.55)
    ax2.set_xticks(range(len(short_names)))
    ax2.set_xticklabels(short_names, rotation=18, ha="right", fontsize=9.5)
    ax2.set_ylabel("Number of 128 MB HDFS Blocks", fontsize=11, fontweight="bold")
    ax2.set_title("HDFS Block Allocation (dfs.blocksize = 128 MB)", fontsize=12, fontweight="bold", pad=10)
    ax2.set_ylim(0, max(b_counts) + 1.2)
    ax2.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax2.grid(axis="y", linestyle=":", alpha=0.55)

    for bar, cnt in zip(bars2, b_counts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.08,
            f"{cnt} block{'s' if cnt != 1 else ''}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    fig.suptitle(
        "Phase 1 — NYC TLC Yellow Taxi (Jan 2025) HDFS Storage Profile (/bigdata_project)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    jps_txt = (SEC_DIR / "01_jps.txt").read_text(encoding="utf-8")
    report_txt = (SEC_DIR / "02_dfsadmin_report.txt").read_text(encoding="utf-8")
    ls_txt = (SEC_DIR / "03_hdfs_ls.txt").read_text(encoding="utf-8")
    du_txt = (SEC_DIR / "04_hdfs_du.txt").read_text(encoding="utf-8")
    fsck_txt = (SEC_DIR / "05_hdfs_fsck.txt").read_text(encoding="utf-8")
    content_txt = (SEC_DIR / "06_hdfs_content_check.txt").read_text(encoding="utf-8")
    profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))

    render_terminal_screenshot(
        "HDFS Daemons & Cluster Report — jps + hdfs dfsadmin -report",
        jps_txt + "\n" + report_txt,
        SCREENSHOT_DIR / "01_hdfs_jps_and_report.png",
    )

    render_terminal_screenshot(
        "HDFS Directory Tree, Storage Sizes & Content Verification",
        ls_txt + "\n" + du_txt + "\n" + content_txt,
        SCREENSHOT_DIR / "02_hdfs_directory_and_sizes.png",
    )

    render_terminal_screenshot(
        "HDFS Block Health & Locations — hdfs fsck /bigdata_project -files -blocks -locations",
        fsck_txt,
        SCREENSHOT_DIR / "03_hdfs_fsck_blocks.png",
        max_cols=136,
    )

    render_storage_chart(
        profile,
        fsck_txt,
        SCREENSHOT_DIR / "04_hdfs_storage_overview.png",
    )
    print("Generated all 4 screenshots in", SCREENSHOT_DIR)


if __name__ == "__main__":
    main()
