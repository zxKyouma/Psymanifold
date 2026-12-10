from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans


def _decode_matlab_char(dataset: h5py.Dataset) -> str:
    return "".join(chr(int(x)) for x in np.asarray(dataset).ravel())


def load_detailed_timeseries(path: Path) -> tuple[np.ndarray, str, str]:
    with h5py.File(path, "r") as h5:
        root_name = "detailed_output" if "detailed_output" in h5 else "detailed_subject_output"
        root = h5[root_name]
        ts = np.asarray(root["ts_subj_rois"], dtype=np.float64)
        try:
            condition = _decode_matlab_char(root["condition_name"])
            filename = _decode_matlab_char(root["subject_filename"])
        except (ValueError, TypeError):
            filename = path.name
            condition = next((name for name in ["Psychedelic", "Placebo", "DMT", "LSD"] if f"_{name}_detailed" in filename), "Unknown")
    # Stored as (time, ROI) for every cohort; no shape heuristic (LSD run 3 has
    # fewer timepoints than ROIs, 217 < 333, and was previously transposed).
    return ts, condition, filename


def leading_vectors(ts: np.ndarray, window: int = 30) -> np.ndarray:
    n_time, n_roi = ts.shape
    if n_time < window:
        raise ValueError(f"Time series has {n_time} rows, shorter than window={window}")
    output = np.empty((n_time - window + 1, n_roi), dtype=np.float32)
    for index in range(output.shape[0]):
        x = ts[index : index + window]
        x = x - np.nanmean(x, axis=0, keepdims=True)
        scale = np.nanstd(x, axis=0, ddof=1, keepdims=True)
        scale[~np.isfinite(scale) | (scale < 1e-10)] = 1.0
        x = np.nan_to_num(x / scale)
        # The right singular vector is the leading eigenvector of the
        # windowed correlation matrix, without materializing the NxN matrix.
        v = np.linalg.svd(x, full_matrices=False)[2][0]
        if v[np.argmax(np.abs(v))] < 0:
            v = -v
        output[index] = v
    return output


def _aligned_labels(labels: np.ndarray, centers: np.ndarray, templates: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    if templates is None or templates.shape != centers.shape:
        order = np.argsort(-np.bincount(labels, minlength=centers.shape[0]))
        mapping = np.empty_like(order)
        mapping[order] = np.arange(len(order))
        return mapping[labels], centers[order]
    centered_a = centers - centers.mean(axis=1, keepdims=True)
    centered_b = templates - templates.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(centered_a, axis=1)[:, None] * np.linalg.norm(centered_b, axis=1)[None, :]
    similarity = centered_a @ centered_b.T / np.maximum(denom, 1e-12)
    rows, cols = linear_sum_assignment(-np.abs(similarity))
    mapping = np.empty(centers.shape[0], dtype=int)
    mapping[rows] = cols
    aligned_centers = np.empty_like(centers)
    aligned_centers[cols] = centers[rows]
    return mapping[labels], aligned_centers


def compute_scan(
    ts: np.ndarray,
    seed: int,
    templates: np.ndarray | None = None,
    k: int = 6,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    vectors = leading_vectors(ts)
    model = KMeans(n_clusters=k, n_init=10, max_iter=500, random_state=seed, algorithm="lloyd")
    labels = model.fit_predict(vectors)
    labels, centers = _aligned_labels(labels, model.cluster_centers_, templates)
    occupancy = np.bincount(labels, minlength=k).astype(float) / len(labels)
    switch_rate = float(np.mean(labels[1:] != labels[:-1]))
    entropy = float(-np.sum(occupancy[occupancy > 0] * np.log2(occupancy[occupancy > 0])))
    matrix = np.zeros((k, k), dtype=float)
    np.add.at(matrix, (labels[:-1], labels[1:]), 1)
    row_sum = matrix.sum(axis=1, keepdims=True)
    matrix = np.divide(matrix, row_sum, out=np.zeros_like(matrix), where=row_sum > 0)
    metrics = {"SwitchRate": switch_rate, "Entropy": entropy}
    metrics.update({f"State{i + 1}_Occupancy": float(value) for i, value in enumerate(occupancy)})
    return metrics, matrix, centers


def condition_templates(state_centroids: pd.DataFrame) -> dict[str, np.ndarray]:
    roi_cols = [column for column in state_centroids.columns if column.startswith("ROI_")]
    templates: dict[str, np.ndarray] = {}
    for condition, frame in state_centroids.groupby("Condition"):
        matrix = frame.groupby("StateID")[roi_cols].mean().sort_index().to_numpy(float)
        if matrix.shape[0] == 6:
            templates[str(condition)] = matrix
    return templates


def discover_scans(root: Path) -> list[tuple[str, Path]]:
    scans: list[tuple[str, Path]] = []
    psilocybin = root / "BL_code/outputs/grand_unified_pipeline/per_subject_details"
    for path in sorted(psilocybin.glob("*Drug*_detailed.mat")):
        scans.append(("Psilocybin", path))
    for path in sorted((root / "advanced_analysis_outputs_DMT/per_subject_details").glob("*_detailed_outputs.mat")):
        scans.append(("DMT", path))
    for path in sorted((root / "advanced_analysis_outputs_LSD/per_subject_details").glob("*run-03*_detailed_outputs.mat")):
        scans.append(("LSD", path))
    return scans


def recompute_leida(
    root: Path,
    cache_dir: Path,
    state_centroids: pd.DataFrame,
    seed: int = 20260715,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics_path = cache_dir / "leida_recomputed.csv"
    transition_path = cache_dir / "leida_transitions.csv"
    if metrics_path.exists() and transition_path.exists() and not force:
        metrics_existing = pd.read_csv(metrics_path)
        if len(metrics_existing) == len(discover_scans(root)):
            return metrics_existing, pd.read_csv(transition_path)

    cache_dir.mkdir(parents=True, exist_ok=True)
    if force:
        metrics_path.unlink(missing_ok=True)
        transition_path.unlink(missing_ok=True)
    templates = condition_templates(state_centroids)
    metric_rows: list[dict[str, object]] = pd.read_csv(metrics_path).to_dict("records") if metrics_path.exists() else []
    transition_rows: list[dict[str, object]] = pd.read_csv(transition_path).to_dict("records") if transition_path.exists() else []
    processed = {str(row["SourcePath"]) for row in metric_rows if "SourcePath" in row}
    for scan_index, (cohort, path) in enumerate(discover_scans(root)):
        source_path = str(path.relative_to(root))
        if source_path in processed:
            continue
        ts, condition, filename = load_detailed_timeseries(path)
        display_condition = condition
        if cohort == "DMT":
            display_condition = "DMT" if condition.upper() == "DMT" else "Placebo"
        elif cohort == "LSD":
            display_condition = "LSD" if condition.upper() == "LSD" else "Placebo"
        subject_match = re.search(r"sub-(\d+)|LongS(\d+)", filename)
        subject_digits = next((group for group in subject_match.groups() if group), str(scan_index)) if subject_match else str(scan_index)
        subject_id = f"{cohort}-{subject_digits}" if cohort != "Psilocybin" else f"sub-{int(subject_digits)}"
        template = templates.get(condition) if cohort == "Psilocybin" else None
        metrics, matrix, _ = compute_scan(ts, seed + scan_index, template)
        metric_rows.append(
            {
                "Cohort": cohort,
                "SubjectID": subject_id,
                "Condition": display_condition,
                "OriginalCondition": condition,
                "FileKey": filename,
                "Timepoints": ts.shape[0],
                "ROIs": ts.shape[1],
                "SourcePath": source_path,
                **metrics,
            }
        )
        for source in range(6):
            for target in range(6):
                transition_rows.append(
                    {
                        "Cohort": cohort,
                        "SubjectID": subject_id,
                        "Condition": display_condition,
                        "FileKey": filename,
                        "FromState": source + 1,
                        "ToState": target + 1,
                        "Probability": matrix[source, target],
                    }
                )
        print(f"LEiDA {scan_index + 1:02d}: {cohort} {subject_id} {display_condition}", flush=True)
        pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
        pd.DataFrame(transition_rows).to_csv(transition_path, index=False)

    metrics_frame = pd.DataFrame(metric_rows)
    transition_frame = pd.DataFrame(transition_rows)
    metrics_frame.to_csv(metrics_path, index=False)
    transition_frame.to_csv(transition_path, index=False)
    return metrics_frame, transition_frame
