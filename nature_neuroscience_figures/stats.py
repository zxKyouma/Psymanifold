from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class Contrast:
    metric: str
    contrast: str
    estimate: float
    ci_low: float
    ci_high: float
    t: float
    df: int
    p: float
    effect_dz: float
    n: int

    def row(self) -> dict[str, float | int | str]:
        return asdict(self)


def bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int = 5000) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return (np.nan, np.nan)
    draws = rng.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
    return tuple(np.quantile(draws, [0.025, 0.975]))


def paired_contrast(
    data: pd.DataFrame,
    value: str,
    condition_a: str,
    condition_b: str,
    rng: np.random.Generator,
    metric: str | None = None,
) -> tuple[Contrast, pd.DataFrame]:
    work = (
        data.loc[data["Condition"].isin([condition_a, condition_b]), ["SubjectID", "Condition", value]]
        .dropna()
        .groupby(["SubjectID", "Condition"], as_index=False)[value]
        .mean()
    )
    wide = work.pivot(index="SubjectID", columns="Condition", values=value).dropna()
    if condition_a not in wide.columns or condition_b not in wide.columns:
        result = Contrast(
            metric=metric or value,
            contrast=f"{condition_a} - {condition_b}",
            estimate=np.nan,
            ci_low=np.nan,
            ci_high=np.nan,
            t=np.nan,
            df=0,
            p=np.nan,
            effect_dz=np.nan,
            n=0,
        )
        return result, pd.DataFrame(columns=["SubjectID", condition_a, condition_b, "Difference"])
    diff = (wide[condition_a] - wide[condition_b]).to_numpy(float)
    n = len(diff)
    t, p = stats.ttest_1samp(diff, 0.0) if n >= 2 else (np.nan, np.nan)
    lo, hi = bootstrap_mean_ci(diff, rng)
    sd = np.std(diff, ddof=1) if n >= 2 else np.nan
    dz = np.mean(diff) / sd if np.isfinite(sd) and sd > 0 else np.nan
    result = Contrast(
        metric=metric or value,
        contrast=f"{condition_a} - {condition_b}",
        estimate=float(np.mean(diff)) if n else np.nan,
        ci_low=float(lo),
        ci_high=float(hi),
        t=float(t),
        df=max(n - 1, 0),
        p=float(p),
        effect_dz=float(dz),
        n=n,
    )
    paired = wide.reset_index().assign(Difference=lambda x: x[condition_a] - x[condition_b])
    return result, paired


def independent_effect_difference(a: Contrast, b: Contrast) -> tuple[float, float]:
    za = np.arctanh(np.clip(a.effect_dz / np.sqrt(a.effect_dz**2 + 4), -0.999999, 0.999999))
    zb = np.arctanh(np.clip(b.effect_dz / np.sqrt(b.effect_dz**2 + 4), -0.999999, 0.999999))
    se = np.sqrt(1 / max(a.n - 3, 1) + 1 / max(b.n - 3, 1))
    z = (za - zb) / se
    return float(z), float(2 * stats.norm.sf(abs(z)))


def bh_fdr(p_values: list[float] | np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    out = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return out
    order = valid[np.argsort(p[valid])]
    ranked = p[order] * len(valid) / np.arange(1, len(valid) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out[order] = np.clip(ranked, 0, 1)
    return out


def holm_adjust(p_values: list[float] | np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    out = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return out
    order = valid[np.argsort(p[valid])]
    adjusted = p[order] * np.arange(len(valid), 0, -1)
    adjusted = np.maximum.accumulate(adjusted)
    out[order] = np.clip(adjusted, 0, 1)
    return out


def standardized_within_study(
    data: pd.DataFrame,
    value: str,
    drug: str,
    control: str,
    rng: np.random.Generator,
    metric: str,
) -> tuple[Contrast, pd.DataFrame]:
    contrast, paired = paired_contrast(data, value, drug, control, rng, metric)
    control_sd = paired[control].std(ddof=1)
    if np.isfinite(control_sd) and control_sd > 0:
        standardized = paired["Difference"].to_numpy(float) / control_sd
        # t-based 95% CI so the interval excludes zero exactly when the paired t-test p < 0.05
        n = len(standardized)
        half = stats.t.ppf(0.975, n - 1) * np.std(standardized, ddof=1) / np.sqrt(n)
        lo, hi = np.mean(standardized) - half, np.mean(standardized) + half
        contrast = Contrast(
            metric=contrast.metric,
            contrast=contrast.contrast,
            estimate=float(np.mean(standardized)),
            ci_low=float(lo),
            ci_high=float(hi),
            t=contrast.t,
            df=contrast.df,
            p=contrast.p,
            effect_dz=contrast.effect_dz,
            n=contrast.n,
        )
    return contrast, paired
