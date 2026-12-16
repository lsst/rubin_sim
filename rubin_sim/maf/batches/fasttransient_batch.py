"""Fast transient batches that use LightCurveLynx.

Only the M dwarf flare batch (precomputed lightcurves, static slicer) is
here so far. Transients that are simulated dynamically (LFBOTs, GRB
afterglows) can be added to this file as their own batch functions.
"""

__all__ = ("mdwarf_flares_batch",)

import rubin_sim.maf.metric_bundles as mb
import rubin_sim.maf.metrics as metrics
import rubin_sim.maf.slicers as slicers
from rubin_sim.maf.metrics.mdwarf_flares_metrics import MDwarfMetrics


def mdwarf_flares_batch(run_name="opsim"):
    """Metrics for M dwarf flares, from saved LightCurveLynx lightcurves.

    These bundles read a parquet file of lightcurves (one row per flare),
    not an opsim database. The MetricBundleGroup must be given the parquet
    file path and db_table="lightcurves".

    MDwarfMetrics reduces to a True/False per flare for each criterion
    (value_count: detected at least once; value_measure: confirmed by the
    Hilton 2011 criteria), so the Mean summary statistic is the fraction
    of flares meeting that criterion.

    Parameters
    ----------
    run_name : `str`, optional
        The name of the simulated survey.

    Returns
    -------
    metric_bundleDict : `dict` of `maf.MetricBundle`
    """
    bundle_list = []

    display_dict = {
        "group": "Fast Transients",
        "subgroup": "M dwarf flares",
        "order": 0,
        "caption": (
            "Fraction of M dwarf flares detected at least once (value_count) "
            "and confirmed by the Hilton (2011) criteria (value_measure)."
        ),
    }
    bundle_list.append(
        mb.MetricBundle(
            MDwarfMetrics(from_results=True),
            slicers.LynxResultsSlicer(),
            constraint="",
            info_label="M dwarf flares",
            summary_metrics=[metrics.MeanMetric()],
            display_dict=display_dict,
        )
    )

    # Set the run_name for all bundles and return the bundleDict.
    for b in bundle_list:
        b.set_run_name(run_name)
    return mb.make_bundles_dict_from_list(bundle_list)
