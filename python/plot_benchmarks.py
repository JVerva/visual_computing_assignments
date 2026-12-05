#!/usr/bin/env python3
"""Build an interactive HTML dashboard from detector runtime CSV files."""

import argparse
import csv
from html import escape
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = ROOT / "assets" / "measurements" / "benchmarks"
DEFAULT_OUTPUT = DEFAULT_INPUT_DIR / "benchmark_dashboard.html"
RUNTIME_PREFIX = "feature_tracker_runtime_"
QUERY_IMAGE_WIDTH_PX = 240
QUERY_IMAGE_HEIGHT_PX = 240
QUERY_IMAGE_AREA_PX = QUERY_IMAGE_WIDTH_PX * QUERY_IMAGE_HEIGHT_PX
DETECTOR_ORDER = ("SIFT", "ORB", "SURF", "AKAZE")

REQUIRED_COLUMNS = {
    "frame",
    "detector_type",
    "tracking_time_ms",
    "match_count",
    "good_match_count",
    "homography_inlier_count",
    "has_homography",
    "pose_inlier_count",
    "has_estimated_pose",
}
TIMING_METRICS = {
    "tracking_time_ms": "Total tracking time (ms)",
    "detection_time_ms": "Detection time (ms)",
    "matching_time_ms": "Matching time (ms)",
    "homography_time_ms": "Homography time (ms)",
    "pose_time_ms": "Pose estimation time (ms)",
}
CONDITION_COLUMNS = [
    "video",
    "target_size_px",
    "target_query_area_ratio_pct",
    "target_query_area_ratio_label",
    "angle_deg",
    "condition",
    "detector_type",
]
GLOBAL_DESCRIPTIONS = {
    "k": "Nearest-neighbor candidates requested for the Lowe ratio test.",
    "min_matches": "Minimum good matches required before attempting homography.",
    "match_ratio": "Lowe ratio threshold; lower values apply a stricter match test.",
    "min_inliers": "Minimum homography inliers required before attempting pose estimation.",
    "h_reproj_thresh": "Homography RANSAC reprojection threshold, in pixels.",
    "h_max_iterations": "Maximum RANSAC iterations for homography estimation.",
    "h_confidence": "Desired RANSAC confidence for homography estimation.",
    "pnp_reproj_thresh": "PnP RANSAC reprojection threshold, in pixels.",
    "pnp_max_iterations": "Maximum RANSAC iterations for pose estimation.",
    "pnp_confidence": "Desired RANSAC confidence for pose estimation.",
}
DETECTOR_DESCRIPTIONS = {
    "matcher_norm": "Distance norm used by the brute-force matcher.",
    "matcher_type": "Descriptor matcher implementation.",
    "WTA_K": "Number of points compared for each ORB descriptor element.",
    "contrastThreshold": "SIFT contrast cutoff; higher values reject more weak features.",
    "descriptorChannels": "Number of channels used by the AKAZE descriptor.",
    "descriptorSize": "AKAZE descriptor size in bits; zero selects the full descriptor.",
    "descriptorType": "AKAZE descriptor family enum (5 is MLDB).",
    "diffusivity": "Diffusion model enum used to build the AKAZE scale space.",
    "edgeThreshold": "Border exclusion/edge threshold used by the detector.",
    "extended": "SURF descriptor mode; enabled produces the extended descriptor.",
    "fastThreshold": "ORB FAST corner detector threshold.",
    "firstLevel": "ORB pyramid level containing the original image.",
    "hessianThreshold": "SURF minimum Hessian response for a keypoint.",
    "nfeatures": "Maximum retained features; zero means no SIFT feature cap.",
    "nlevels": "Number of ORB image-pyramid levels.",
    "nOctaveLayers": "Number of scale-space layers per octave.",
    "nOctaves": "Number of scale-space octaves.",
    "patchSize": "ORB descriptor patch size, in pixels.",
    "scaleFactor": "Scale multiplier between adjacent ORB pyramid levels.",
    "scoreType": "ORB keypoint ranking enum (0 is Harris, 1 is FAST).",
    "sigma": "SIFT Gaussian sigma for the initial octave.",
    "threshold": "AKAZE detector response threshold; higher values reject more features.",
    "upright": "SURF orientation mode; enabled skips orientation estimation.",
}


def load_benchmark_data(input_dir: Path) -> pd.DataFrame:
    """Load per-video CSVs and derive target/query area and angle conditions."""
    csv_paths = sorted(input_dir.glob(f"{RUNTIME_PREFIX}*.csv"))
    if not csv_paths:
        raise ValueError(f"No runtime CSV files found in {input_dir}")

    frames = []
    for csv_path in csv_paths:
        frame = pd.read_csv(csv_path)
        missing = REQUIRED_COLUMNS - set(frame.columns)
        if missing:
            raise ValueError(
                f"{csv_path.name} is missing required columns: "
                f"{', '.join(sorted(missing))}"
            )

        video = csv_path.stem.removeprefix(RUNTIME_PREFIX)
        try:
            target_square_side_text, angle_text = video.rsplit("_", 1)
            target_size_px = int(target_square_side_text)
            angle_deg = int(angle_text)
        except ValueError as error:
            raise ValueError(
                f"Expected video filename '<target_square_side_px>_<angle_deg>', "
                f"got {video!r}"
            ) from error
        if target_size_px <= 0:
            raise ValueError(
                f"Target square side length must be positive in {csv_path.name}"
            )

        target_area_px = target_size_px**2
        area_ratio_pct = 100.0 * target_area_px / QUERY_IMAGE_AREA_PX
        frame["video"] = video
        frame["target_size_px"] = target_size_px
        frame["target_query_area_ratio_pct"] = area_ratio_pct
        frame["target_query_area_ratio_label"] = f"{area_ratio_pct:.1f}%"
        frame["angle_deg"] = angle_deg
        frame["condition"] = f"{area_ratio_pct:.1f}% | {angle_deg} deg"
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    for column in data.columns:
        if column not in {
            "detector_type",
            "video",
            "target_query_area_ratio_label",
            "condition",
        }:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    data["match_percentage"] = (
        100.0 * data["good_match_count"] / data["match_count"]
    ).where(data["match_count"] > 0)
    data["homography_inlier_percentage"] = (
        100.0 * data["homography_inlier_count"] / data["good_match_count"]
    ).where(data["good_match_count"] > 0)
    data["pose_inlier_percentage"] = (
        100.0 * data["pose_inlier_count"] / data["homography_inlier_count"]
    ).where(data["homography_inlier_count"] > 0)
    return data


def apply_plot_style(figure, title: str):
    figure.update_layout(
        title=title,
        template="plotly_white",
        margin={"l": 60, "r": 30, "t": 75, "b": 95},
        legend_title_text="Detector",
        hovermode="closest",
    )
    figure.update_xaxes(tickangle=-35)
    return figure


def ordered_detectors(values) -> list[str]:
    present = set(values)
    return [detector for detector in DETECTOR_ORDER if detector in present] + sorted(
        present.difference(DETECTOR_ORDER)
    )


def add_box_distribution(
    charts: list,
    data: pd.DataFrame,
    metric: str,
    title: str,
    y_label: str,
    section: str,
    note: str | None = None,
) -> None:
    if metric not in data.columns:
        return
    valid = data.dropna(subset=[metric])
    if valid.empty:
        return
    figure = px.box(
        valid,
        x="detector_type",
        y=metric,
        color="detector_type",
        points="outliers",
        category_orders={"detector_type": ordered_detectors(valid["detector_type"])},
        hover_data=["video", "frame", "condition"],
        labels={
            "detector_type": "Detector",
            metric: y_label,
        },
    )
    figure.update_layout(boxmode="group", height=520, showlegend=False)
    figure = apply_plot_style(figure, title)
    figure.update_xaxes(tickangle=0)
    charts.append((section, figure))


def add_condition_trend(
    charts: list,
    data: pd.DataFrame,
    metric: str,
    title: str,
    y_label: str,
    section: str,
) -> None:
    if metric not in data.columns:
        return
    valid = data.dropna(subset=[metric])
    if valid.empty:
        return

    summary = (
        valid.groupby(
            [
                "target_size_px",
                "target_query_area_ratio_pct",
                "target_query_area_ratio_label",
                "angle_deg",
                "video",
                "detector_type",
            ],
            as_index=False,
        )[metric]
        .agg(median="median", p95=lambda values: values.quantile(0.95))
    )
    ratios = (
        data[["target_query_area_ratio_pct", "target_query_area_ratio_label"]]
        .drop_duplicates()
        .sort_values("target_query_area_ratio_pct")["target_query_area_ratio_label"]
        .tolist()
    )
    figure = px.line(
        summary,
        x="angle_deg",
        y="median",
        color="target_query_area_ratio_label",
        facet_col="detector_type",
        facet_col_wrap=2,
        markers=True,
        custom_data=["video", "p95"],
        category_orders={
            "target_query_area_ratio_label": ratios,
            "detector_type": ordered_detectors(valid["detector_type"]),
        },
        labels={
            "angle_deg": "Target angle (degrees)",
            "median": y_label,
            "target_query_area_ratio_label": "Size ratio",
            "detector_type": "Detector",
        },
    )
    figure.update_traces(
        hovertemplate=(
            "Angle: %{x} deg<br>Size ratio: %{fullData.name}"
            "<br>Median: %{y:.3f}<br>P95: %{customdata[1]:.3f}"
            "<br>Video: %{customdata[0]}<extra></extra>"
        )
    )
    figure.update_layout(
        height=650,
        legend_title_text="Size ratio",
    )
    charts.append((section, apply_plot_style(figure, title)))


def add_success_heatmap(
    charts: list,
    data: pd.DataFrame,
    flag_column: str,
    title: str,
) -> None:
    summary = (
        data.groupby(
            [
                "target_query_area_ratio_pct",
                "angle_deg",
                "detector_type",
            ],
            as_index=False,
        )
        .agg(
            total_frames=("frame", "size"),
            successful_frames=(flag_column, "sum"),
        )
    )
    summary["success_pct"] = (
        100.0 * summary["successful_frames"] / summary["total_frames"]
    )

    detectors = ordered_detectors(summary["detector_type"].dropna().unique())
    ratios = sorted(data["target_query_area_ratio_pct"].dropna().unique())
    angles = sorted(data["angle_deg"].dropna().unique())
    columns = min(2, len(detectors))
    rows = ceil(len(detectors) / columns)
    figure = make_subplots(
        rows=rows,
        cols=columns,
        subplot_titles=detectors,
        horizontal_spacing=0.12,
        vertical_spacing=0.2 if rows > 1 else 0,
    )

    for index, detector in enumerate(detectors):
        row, column = divmod(index, columns)
        row += 1
        column += 1
        detector_data = summary[summary["detector_type"] == detector]
        values = detector_data.pivot(
            index="target_query_area_ratio_pct",
            columns="angle_deg",
            values="success_pct",
        ).reindex(index=ratios, columns=angles)
        successful = detector_data.pivot(
            index="target_query_area_ratio_pct",
            columns="angle_deg",
            values="successful_frames",
        ).reindex(index=ratios, columns=angles)
        totals = detector_data.pivot(
            index="target_query_area_ratio_pct",
            columns="angle_deg",
            values="total_frames",
        ).reindex(index=ratios, columns=angles)
        text = np.empty(values.shape, dtype=object)
        customdata = np.empty((*values.shape, 4), dtype=float)
        for y_index in range(len(ratios)):
            for x_index in range(len(angles)):
                value = values.iloc[y_index, x_index]
                if pd.isna(value):
                    text[y_index, x_index] = ""
                    customdata[y_index, x_index] = [np.nan, np.nan, np.nan, np.nan]
                else:
                    text[y_index, x_index] = f"{value:.0f}%"
                    customdata[y_index, x_index] = [
                        successful.iloc[y_index, x_index],
                        totals.iloc[y_index, x_index],
                        ratios[y_index],
                        angles[x_index],
                    ]

        figure.add_trace(
            go.Heatmap(
                x=list(range(len(angles))),
                y=list(range(len(ratios))),
                z=values.to_numpy(),
                text=text,
                texttemplate="%{text}",
                textfont={"size": 16},
                customdata=customdata,
                zmin=0,
                zmax=100,
                colorscale="Viridis",
                showscale=index == 0,
                colorbar={"title": "Frames (%)"} if index == 0 else None,
                hovertemplate=(
                    "Target/query area: %{customdata[2]:.1f}%"
                    "<br>Angle: %{customdata[3]:.0f} deg"
                    "<br>Success: %{z:.1f}%"
                    "<br>Frames found/total: %{customdata[0]:.0f}/"
                    "%{customdata[1]:.0f}<extra></extra>"
                ),
            ),
            row=row,
            col=column,
        )

    figure.update_xaxes(
        title_text="Target angle (degrees)",
        tickmode="array",
        tickvals=list(range(len(angles))),
        ticktext=[f"{angle:g}" for angle in angles],
    )
    figure.update_yaxes(
        title_text="Target/query area ratio (%)",
        tickmode="array",
        tickvals=list(range(len(ratios))),
        ticktext=[f"{ratio:.1f}%" for ratio in ratios],
    )
    figure.update_layout(
        title=title,
        template="plotly_white",
        height=max(350, rows * 330),
        margin={"l": 80, "r": 50, "t": 90, "b": 60},
    )
    charts.append(("Reliability", figure))


def add_no_data_chart(charts: list, title: str, message: str, section: str) -> None:
    figure = go.Figure()
    figure.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 16},
    )
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    figure.update_layout(
        title=title,
        template="plotly_white",
        height=300,
        margin={"l": 30, "r": 30, "t": 70, "b": 30},
    )
    charts.append((section, figure))


def rotation_matrix(rvec: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rvec))
    if angle < 1e-12:
        return np.eye(3)

    x, y, z = rvec / angle
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)
    return (
        np.eye(3)
        + np.sin(angle) * skew
        + (1 - np.cos(angle)) * (skew @ skew)
    )


def calculate_pose_jitter(data: pd.DataFrame) -> pd.DataFrame:
    vector_columns = [
        "rvec_x",
        "rvec_y",
        "rvec_z",
        "tvec_x",
        "tvec_y",
        "tvec_z",
    ]
    if not set(vector_columns).issubset(data.columns):
        return pd.DataFrame()

    jitter_rows = []
    for (video, detector), group in data.groupby(["video", "detector_type"]):
        previous = None
        for row in group.sort_values("frame").itertuples(index=False):
            values = np.array(
                [getattr(row, column) for column in vector_columns], dtype=float
            )
            if (
                row.has_estimated_pose != 1
                or not np.isfinite(values).all()
            ):
                previous = None
                continue

            if previous is not None and row.frame - previous["frame"] == 1:
                previous_rotation = rotation_matrix(previous["rvec"])
                current_rotation = rotation_matrix(values[:3])
                relative_rotation = current_rotation @ previous_rotation.T
                cosine = np.clip(
                    (np.trace(relative_rotation) - 1) / 2, -1.0, 1.0
                )
                rotation_change = float(np.degrees(np.arccos(cosine)))
                translation_change = float(np.linalg.norm(values[3:] - previous["tvec"]))
                jitter_rows.append(
                    {
                        "video": video,
                        "detector_type": detector,
                        "frame": row.frame,
                        "target_size_px": row.target_size_px,
                        "target_query_area_ratio_pct": (
                            row.target_query_area_ratio_pct
                        ),
                        "target_query_area_ratio_label": (
                            row.target_query_area_ratio_label
                        ),
                        "angle_deg": row.angle_deg,
                        "condition": row.condition,
                        "rotation_jitter_deg": rotation_change,
                        "translation_jitter_pose_units": translation_change,
                    }
                )

            previous = {
                "frame": row.frame,
                "rvec": values[:3],
                "tvec": values[3:],
            }

    return pd.DataFrame(jitter_rows)


def load_configuration_tables(input_dir: Path) -> tuple[list[dict], list[dict]]:
    globals_path = input_dir / "feature_tracker_globals.csv"
    detector_path = input_dir / "feature_tracker_detectors.csv"

    global_rows = []
    if globals_path.exists():
        with globals_path.open(newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            for record in reader:
                for parameter, value in record.items():
                    if parameter is None or value is None:
                        continue
                    global_rows.append(
                        {
                            "parameter": parameter,
                            "value": value,
                            "description": GLOBAL_DESCRIPTIONS.get(
                                parameter, "Feature-tracking configuration value."
                            ),
                        }
                    )

    detector_rows = []
    if detector_path.exists():
        with detector_path.open(newline="", encoding="utf-8") as csv_file:
            reader = csv.reader(csv_file)
            headers = None
            for row in reader:
                if not row or not any(value.strip() for value in row):
                    continue
                if row[0].strip() == "detector_type":
                    headers = [value.strip() for value in row]
                    continue
                if headers is None:
                    raise ValueError(
                        f"Expected detector_type header in {detector_path.name}"
                    )
                if len(row) != len(headers):
                    raise ValueError(
                        f"Malformed detector parameter row in {detector_path.name}"
                    )

                detector = row[0].strip()
                for parameter, value in zip(headers[1:], row[1:]):
                    description = DETECTOR_DESCRIPTIONS.get(
                        parameter, "Detector-specific configuration value."
                    )
                    if parameter == "nfeatures":
                        description = (
                            "Maximum SIFT features; zero means no feature-count limit."
                            if detector == "SIFT"
                            else "Maximum number of features retained by the detector."
                        )
                    detector_rows.append(
                        {
                            "detector": detector,
                            "parameter": parameter,
                            "value": value.strip(),
                            "description": description,
                        }
                    )
                headers = None

    return global_rows, detector_rows


def render_parameter_table(
    title: str,
    rows: list[dict],
    columns: list[tuple[str, str]],
) -> str:
    if not rows:
        return (
            f"<div class=\"config-table\"><h3>{escape(title)}</h3>"
            "<p>Configuration CSV not available.</p></div>"
        )

    header_html = "".join(
        f"<th scope=\"col\">{escape(label)}</th>" for _, label in columns
    )
    body_html = "".join(
        "<tr>"
        + "".join(
            f"<td>{escape(str(row.get(key, '')))}</td>" for key, _ in columns
        )
        + "</tr>"
        for row in rows
    )
    return (
        f"<div class=\"config-table\"><h3>{escape(title)}</h3>"
        "<div class=\"table-scroll\"><table>"
        f"<thead><tr>{header_html}</tr></thead>"
        f"<tbody>{body_html}</tbody>"
        "</table></div></div>"
    )


def build_charts(data: pd.DataFrame):
    charts = []

    add_success_heatmap(
        charts,
        data,
        "has_homography",
        "Frames with a homography",
    )
    add_success_heatmap(
        charts,
        data,
        "has_estimated_pose",
        "Frames with an estimated pose",
    )

    for metric, label in TIMING_METRICS.items():
        if metric not in data.columns:
            continue
        add_box_distribution(
            charts,
            data,
            metric,
            f"Overall per-frame {label.lower()} across videos",
            label,
            "Runtime",
        )
        add_condition_trend(
            charts,
            data,
            metric,
            f"Median {label.lower()} by angle and size ratio",
            label,
            "Runtime",
        )

    for metric, label in (
        ("match_percentage", "Good matches / candidate matches (%)"),
        ("homography_inlier_percentage", "Homography inliers / good matches (%)"),
        ("pose_inlier_percentage", "Pose inliers / homography inliers (%)"),
    ):
        add_box_distribution(
            charts,
            data,
            metric,
            f"Overall per-frame {label.lower()} across videos",
            label,
            "Match quality",
        )
        add_condition_trend(
            charts,
            data,
            metric,
            f"Median {label.lower()} by angle and size ratio",
            label,
            "Match quality",
        )

    if {"has_homography", "homography_reprojection_error"}.issubset(data.columns):
        reprojection = data[
            (data["has_homography"] == 1)
            & data["homography_reprojection_error"].notna()
        ]
        add_box_distribution(
            charts,
            reprojection,
            "homography_reprojection_error",
            "Homography reprojection error across videos (successful estimates only)",
            "Reprojection error (pixels)",
            "Geometry",
        )
        add_condition_trend(
            charts,
            reprojection,
            "homography_reprojection_error",
            "Median reprojection error by angle and size ratio",
            "Reprojection error (pixels)",
            "Geometry",
        )

    if "pose_reprojection_error" in data.columns:
        pose_reprojection = data[
            (data["has_estimated_pose"] == 1)
            & data["pose_reprojection_error"].notna()
        ]
    else:
        pose_reprojection = data.iloc[0:0]
    if pose_reprojection.empty:
        add_no_data_chart(
            charts,
            "Pose reprojection error",
            "No pose reprojection values found. Rerun the benchmark to collect them.",
            "Geometry",
        )
    else:
        add_box_distribution(
            charts,
            pose_reprojection,
            "pose_reprojection_error",
            "Pose reprojection error across videos (PnP inliers)",
            "Pose reprojection error (pixels)",
            "Geometry",
        )
        add_condition_trend(
            charts,
            pose_reprojection,
            "pose_reprojection_error",
            "Median pose reprojection error by angle and size ratio",
            "Pose reprojection error (pixels)",
            "Geometry",
        )

    jitter = calculate_pose_jitter(data)
    if not jitter.empty:
        for metric, label in (
            ("rotation_jitter_deg", "Frame-to-frame rotation change (degrees)"),
            (
                "translation_jitter_pose_units",
                "Frame-to-frame translation change (pose units)",
            ),
        ):
            add_box_distribution(
                charts,
                jitter,
                metric,
                f"Overall per-frame-pair {label.lower()} across videos",
                label,
                "Pose stability",
            )
            add_condition_trend(
                charts,
                jitter,
                metric,
                f"Median {label.lower()} by angle and size ratio",
                label,
                "Pose stability",
            )

    return charts, jitter


def write_dashboard(
    data: pd.DataFrame,
    output_path: Path,
    jitter: pd.DataFrame,
    charts: list,
    global_parameters: list[dict],
    detector_parameters: list[dict],
) -> None:
    if not charts:
        raise ValueError("No charts could be created from the available CSV data")

    video_count = data["video"].nunique()
    detector_count = data["detector_type"].nunique()
    condition_count = data[["target_size_px", "angle_deg"]].drop_duplicates().shape[0]
    frame_count = len(data)

    chart_sections = []
    plotly_loaded = False
    for section in dict.fromkeys(section for section, _ in charts):
        section_charts = []
        for chart_section, figure in charts:
            if chart_section != section:
                continue
            section_charts.append(
                pio.to_html(
                    figure,
                    full_html=False,
                    include_plotlyjs="cdn" if not plotly_loaded else False,
                    config={"responsive": True, "displaylogo": False},
                )
            )
            plotly_loaded = True
        chart_sections.append(
            f"<section class=\"dashboard-section\"><h2>{section}</h2>"
            f"<div class=\"charts\">"
            f"{''.join(f'<div class=\"chart\">{chart}</div>' for chart in section_charts)}"
            f"</div></section>"
        )

    jitter_note = (
        f"{len(jitter):,} consecutive valid-pose frame pairs were used for jitter."
        if not jitter.empty
        else "Pose jitter was omitted because no consecutive valid pose pairs were available."
    )
    global_table = render_parameter_table(
        "Feature-tracker globals",
        global_parameters,
        [
            ("parameter", "Parameter"),
            ("value", "Value"),
            ("description", "Description"),
        ],
    )
    detector_table = render_parameter_table(
        "Detector parameters",
        detector_parameters,
        [
            ("detector", "Detector"),
            ("parameter", "Parameter"),
            ("value", "Value"),
            ("description", "Description"),
        ],
    )
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Detector benchmark dashboard</title>
  <style>
    body {{ margin: 0; padding: 2rem; background: #f5f7fa; color: #172033;
            font: 16px system-ui, sans-serif; }}
    main {{ max-width: 1700px; margin: auto; }}
    h1 {{ margin-bottom: .35rem; }}
    .subtitle, .note {{ color: #526078; }}
    .summary {{ display: flex; flex-wrap: wrap; gap: .75rem; margin: 1.5rem 0; }}
    .card {{ background: white; border: 1px solid #e1e6ef; border-radius: 8px;
             padding: .8rem 1rem; min-width: 150px; }}
    .card strong {{ display: block; font-size: 1.35rem; }}
    .dashboard-section {{ margin: 2rem 0; }}
    .configuration {{ display: grid;
                      grid-template-columns: repeat(auto-fit, minmax(min(100%, 520px), 1fr));
                      gap: 1rem; margin: 1.5rem 0; }}
    .config-table {{ background: white; border: 1px solid #e1e6ef; border-radius: 8px;
                     padding: 1rem; min-width: 0; }}
    .config-table h3 {{ margin-top: 0; }}
    .table-scroll {{ overflow-x: auto; }}
    table {{ border-collapse: collapse; width: 100%; font-size: .9rem; }}
    th, td {{ border-bottom: 1px solid #e8ecf2; padding: .5rem; text-align: left;
              vertical-align: top; }}
    th {{ background: #f5f7fa; position: sticky; top: 0; }}
    .charts {{ display: grid;
               grid-template-columns: repeat(auto-fit, minmax(min(100%, 520px), 1fr));
               gap: 1rem; }}
    .chart {{ min-width: 0; max-width: 100%; box-sizing: border-box;
              background: white; border: 1px solid #e1e6ef; border-radius: 8px;
              overflow: hidden; }}
    .chart > div {{ min-width: 0; max-width: 100%; }}
    .chart .plotly-graph-div {{ max-width: 100%; }}
    @media (max-width: 600px) {{
      body {{ padding: .75rem; }}
      .charts {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <main>
    <h1>Detector benchmark dashboard</h1>
    <p class="subtitle">Interactive per-frame and condition-level analysis.</p>
    <section class="summary">
      <div class="card"><strong>{video_count}</strong>videos</div>
      <div class="card"><strong>{condition_count}</strong>size/angle conditions</div>
      <div class="card"><strong>{detector_count}</strong>detectors</div>
      <div class="card"><strong>{frame_count:,}</strong>detector-frame rows</div>
    </section>
    <p class="note">
      Target/query area ratio is the target square area divided by the
      {QUERY_IMAGE_WIDTH_PX}x{QUERY_IMAGE_HEIGHT_PX}px query image area.
      The target square's side length comes from each video filename.
      Box plots pool available frame samples across videos per detector;
      angle/size trend charts and reliability heatmaps remain condition-specific.
      Longer videos contribute more frame samples to pooled box plots.
      Success rates use all frames; reprojection error uses frames with a
      homography. Pose reprojection error uses PnP inliers only. Pose jitter
      compares consecutive frames with valid poses and reports translation in
      the tracker’s pose units.
      {jitter_note}
    </p>
    <section>
      <h2>Benchmark configuration</h2>
      <div class="configuration">
        {global_table}
        {detector_table}
      </div>
    </section>
    {''.join(chart_sections)}
  </main>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"directory containing {RUNTIME_PREFIX}*.csv files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="destination HTML file",
    )
    args = parser.parse_args()

    try:
        data = load_benchmark_data(args.input_dir)
        global_parameters, detector_parameters = load_configuration_tables(
            args.input_dir
        )
        charts, jitter = build_charts(data)
        write_dashboard(
            data,
            args.output,
            jitter,
            charts,
            global_parameters,
            detector_parameters,
        )
    except (OSError, ValueError, pd.errors.ParserError) as error:
        parser.error(str(error))

    print(f"Dashboard written to {args.output} ({len(charts)} charts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
