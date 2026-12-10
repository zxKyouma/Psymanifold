# Figure pipeline

Builds the six main figures and their statistics, including the cross-cohort effect-size contrasts (Fisher z with Holm adjustment across the 12 comparisons; `stats.py`, `build_all.py`):

```bash
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/charm-mpl \
python nature_neuroscience_figures/build_all.py --figure all
```

Outputs are written to `BL_code/outputs/nature_neuroscience/`. The first run recomputes and caches the missing LEiDA transition data from stored ROI time series. Use `--force-leida` only when deliberately replacing that cache.

The manuscript-matching ROI analyses are read from `BL_code/outputs/`; the dedicated vertex CHARM analysis is read from `BL_code/outputs_vertex/`. Keeping those roots distinct prevents the vertex QED export from being mislabeled as ROI CHARM.

Each figure is exported at 183 mm width as editable PDF, 300 dpi PNG preview, and 600 dpi RGB TIFF. The build also emits per-figure source data, exact statistics, an input checksum manifest, data-availability audit, validation report, figure legends, and manuscript parity report.
