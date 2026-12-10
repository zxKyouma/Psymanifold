from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def _read_csv(path: Path, required: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return frame


class RepositoryData:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.analysis_root = self.root / "BL_code/outputs"
        self.vertex_root = self.root / "BL_code/outputs_vertex"
        self.exports = self.analysis_root / "csv_exports"
        self.paths: dict[str, Path] = {}

    def _track(self, key: str, path: Path) -> Path:
        self.paths[key] = path
        return path

    def primary(self) -> pd.DataFrame:
        path = self._track("primary", self.exports / "results.csv")
        return _read_csv(path, ["SubjectID", "Condition", "FileKey", "MeanFD", "QED", "NGSC", "NGSC_vtx"])

    def topology(self) -> pd.DataFrame:
        path = self._track("topology", self.exports / "TopoTbl.csv")
        return _read_csv(path, ["SubjectID", "Condition", "FileKey", "MeanFD", "FC_within", "FC_between"])

    def dynamics(self) -> pd.DataFrame:
        path = self._track("dynamics", self.exports / "DynTbl.csv")
        required = ["SubjectID", "Condition", "FileKey", "SwitchRate", "Entropy"] + [f"State{i}_Occupancy" for i in range(1, 7)]
        return _read_csv(path, required)

    def vertex_charm(self) -> pd.DataFrame:
        path = self._track("vertex_charm", self.vertex_root / "vertex_charm_latdim1000_all_scans.csv")
        frame = _read_csv(path, ["SubjectID", "Condition", "QED", "MeanFD"])
        frame = frame.rename(columns={"File": "VertexFile"})
        return frame

    def network_global(self) -> pd.DataFrame:
        path = self._track("network_global", self.exports / "GlobalTbl.csv")
        return _read_csv(path, ["SubjectID", "Condition", "Network", "NetToGlobalDist"])

    def network_pairs(self) -> pd.DataFrame:
        path = self._track("network_pairs", self.exports / "netproc_tbl.csv")
        frame = _read_csv(path, ["SubjectID", "Condition", "FileKey", "Pair", "ProcrustesNetDist"])
        return frame.rename(columns={"ProcrustesNetDist": "Procrustes"})

    def state_network(self) -> pd.DataFrame:
        path = self._track("state_network", self.analysis_root / "leida_viz_data/state_network_correlations.csv")
        return _read_csv(path, ["Condition", "StateID", "Network", "mean_Correlation"])

    def state_centroids(self) -> pd.DataFrame:
        path = self._track("state_centroids", self.analysis_root / "leida_viz_data/state_centroids.csv")
        return _read_csv(path, ["SubjectID", "Condition", "StateID"])

    def vertex_map(self) -> Path:
        path = self.root / "BL_code/outputs/vertex_wise_analysis/Psychedelic-Placebo_SD_tstat.dscalar.nii"
        return self._track("vertex_map", path)

    def cross_drug(self) -> pd.DataFrame:
        dmt = self._read_matlab_conditions(
            self._track("dmt_metrics", self.root / "DMT_Processed_Metrics_Analysis_112ROI_20251212_124215.mat"),
            cohort="DMT",
        )
        lsd = self._read_matlab_conditions(
            self._track("lsd_metrics", self.root / "processed_fmri_NIFTI_metrics_ALL_333ROI_20251212_124805_runrun-03.mat"),
            cohort="LSD",
        )
        return pd.concat([dmt, lsd], ignore_index=True)

    @staticmethod
    def _decode_char(h5: h5py.File, value: object) -> str:
        if isinstance(value, h5py.Dataset):
            array = np.asarray(value)
        elif isinstance(value, h5py.Reference):
            array = np.asarray(h5[value])
        else:
            array = np.asarray(value)
            if array.size == 1 and isinstance(array.ravel()[0], h5py.Reference):
                array = np.asarray(h5[array.ravel()[0]])
        return "".join(chr(int(x)) for x in array.ravel())

    @staticmethod
    def _scalar(group: h5py.Group, field: str) -> float:
        value = np.asarray(group[field]).squeeze()
        return float(value) if value.size == 1 else np.nan

    def _read_matlab_conditions(self, path: Path, cohort: str) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        with h5py.File(path, "r") as h5:
            conditions = h5["conditions"]
            for condition_index in range(conditions["name"].shape[0]):
                condition = self._decode_char(h5, conditions["name"][condition_index, 0])
                cell = h5[conditions["subject_metrics"][condition_index, 0]]
                for subject_ref in cell[:, 0]:
                    subject = h5[subject_ref]
                    filename = self._decode_char(h5, subject["subject_filename"])
                    digits = "".join(x for x in filename if x.isdigit())
                    rows.append(
                        {
                            "Cohort": cohort,
                            "SubjectID": f"{cohort}-{digits[:3] if cohort == 'LSD' else digits[:2]}",
                            "Condition": condition,
                            "Dimensionality": self._scalar(subject, "quantum_embedding_PR"),
                            "ROI_NGSC": self._scalar(subject, "NGSC_Eigen"),
                            "ClusterEntropy": self._scalar(subject, "quantum_cluster_occupancy_entropy"),
                            "MeanDwell": self._scalar(subject, "quantum_dwell_time_mean"),
                            "FileKey": filename,
                        }
                    )
        return pd.DataFrame(rows)

    def manifest(self) -> pd.DataFrame:
        rows = []
        for key, path in sorted(self.paths.items()):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(
                {
                    "key": key,
                    "path": str(path.relative_to(self.root)),
                    "bytes": path.stat().st_size,
                    "mtime_ns": path.stat().st_mtime_ns,
                    "sha256": digest,
                }
            )
        return pd.DataFrame(rows)

    def validate(self) -> dict[str, object]:
        primary = self.primary()
        counts = primary.groupby("Condition").size().to_dict()
        expected = {"Baseline": 34, "Placebo": 7, "Psychedelic": 7, "Between": 23, "After": 30}
        if counts != expected:
            raise ValueError(f"Unexpected primary condition counts: {counts}; expected {expected}")
        if primary["SubjectID"].nunique() != 7:
            raise ValueError("Expected seven psilocybin participants")
        cross = self.cross_drug()
        cohort_n = cross.groupby("Cohort")["SubjectID"].nunique().to_dict()
        if cohort_n != {"DMT": 20, "LSD": 15}:
            raise ValueError(f"Unexpected cross-drug participant counts: {cohort_n}")
        vertex = self.vertex_charm()
        vertex_counts = vertex.groupby("Condition")["QED"].count().to_dict()
        return {
            "condition_counts": counts,
            "cross_drug_subjects": cohort_n,
            "vertex_charm_nonmissing_counts": vertex_counts,
            "vertex_charm_followup_available": bool(vertex_counts.get("After", 0)),
        }
