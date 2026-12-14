__all__ = ("generate_lynx_commands", "generate_fasttransient_lynx", "simulate_mdwarf", "run_mdwarf_metrics")

# Batch for M dwarf flares, which use the static (non-interactive) slicer:
# Lynx simulates the lightcurves once and saves them, then MAF runs the metrics
# on the saved file. (Transients run dynamically, e.g. LFBOTs and GRB
# afterglows, do not go here.)
# Modeled on generate_ss.py.
#
# This generates a shell script with one line per simulation db:
#
#     simulate ; metrics
#
#   simulate : Lynx simulates M dwarf flares against the opsim and writes
#              a parquet of lightcurves (+ a csv of the flare parameters).
#   metrics  : MAF runs the count metric, keeps the flares it detected, runs
#              the measure metric on those, then writes detection fractions
#              (csv) and a plot.
#
#
# Everything goes to  ./{sim_name}_lynx/  by default.
#
# Typical use: run `generate` once, then run the script it writes.
# (`simulate` and `metrics` are what the script calls for you; you only run
# them by hand to debug or redo one piece. If you do, give both the same
# --num_samples.)
#
# This file can be run directly as a module, e.g.
#   python -m rubin_sim.maf.generate_fasttransient_lynx generate
#   bash lynx_script.sh
#   python -m rubin_sim.maf.generate_fasttransient_lynx simulate --help
#   python -m rubin_sim.maf.generate_fasttransient_lynx metrics  --help

import argparse
import glob
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

# generate_ss calls installed commands (make_lsst_obs, ...). We have no
# installed commands, so the script lines call this file as a module instead.
CMD = "python -m rubin_sim.maf.generate_fasttransient_lynx"

# ---------------------------------------------------------------------------
# M dwarf flare settings
# ---------------------------------------------------------------------------

NUM_SAMPLES = 100000  # number of flares to simulate (--num_samples overrides)
BANDS = ["u", "g", "r"]  # only simulate visits in these bands
MIN_SNR = 10  # drop points below this snr before the (slow) re-simulation
# Window around peak for the first pass (loosely from Hilton 2011).
OBS_WINDOW = (-1000/(60*60*24), 0.2)
# Window for the second pass: the whole pre-flare history + 1 d after,
# so the metrics can compare flare flux to quiescent flux.
FULL_WINDOW = (-365 * 10, 1)
# Name of the flare FWHM parameter in the model; points later than
# 2 x FWHM after peak are dropped.
FWHM_PARAM = "MDwarfFlareModel_0.flare_fwhm"


# ---------------------------------------------------------------------------
# Step 1: simulate
# ---------------------------------------------------------------------------


def simulate_mdwarf(simulation_db, out_dir, num_samples=NUM_SAMPLES, seed=42):
    """Simulate M dwarf flares against one opsim and save lightcurves.

    Writes {out_dir}/mdwarf_results.parquet and mdwarf_params.csv.
    """
    from lightcurvelynx.graph_state import GraphState
    from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
    from lightcurvelynx.models.mdwarf_flare_model import MDwarfFlareModel
    from lightcurvelynx.obstable.opsim import OpSim
    from lightcurvelynx.simulate import simulate_lightcurves
    from lightcurvelynx.survey_info import SurveyInfo
    from lightcurvelynx.utils.post_process_results import results_augment_lightcurves, results_drop_empty

    os.makedirs(out_dir, exist_ok=True)

    # Opsim restricted to the bands we care about.
    ops_data = OpSim.from_db(simulation_db, use_detector_footprint="lsst")
    mask = ops_data["band"].isin(BANDS)
    survey_info = SurveyInfo(obstable=ops_data.filter_rows(mask), survey_name="LSST")
    moc = ops_data.build_moc()  # only place objects where LSST can see them

    # Flare peak times: uniform over the whole survey.
    t0 = NumpyRandomFunc("uniform", low=np.min(ops_data["time"]), high=np.max(ops_data["time"]))
    model = MDwarfFlareModel(t0=t0, MOC=moc)

    # Pass 1: a short window around peak, to find which flares are ever
    # observed usefully
    rng = np.random.default_rng(seed)
    df = simulate_lightcurves(
        model=model,
        num_samples=num_samples,
        survey_info=survey_info,
        rng=rng,
        obs_time_window_offset=OBS_WINDOW,
        drop_empty_rows=True,
    )
    aug = results_augment_lightcurves(df, min_snr=MIN_SNR)

    # Drop observations more than 2 x FWHM after peak.
    param_state = GraphState.from_list(aug["params"])
    fwhm_per_sample = np.asarray(param_state[FWHM_PARAM])
    lc_indices = np.asarray(aug["lightcurve"]["flux"].index)
    keep = aug["lightcurve"]["time_rel"] < 2.0 * fwhm_per_sample[lc_indices]
    aug["lightcurve"] = aug["lightcurve"][keep]

    # Drop low-snr points, then flares with nothing left.
    aug["lightcurve"] = aug["lightcurve"][aug["lightcurve"]["detection"]]
    aug = results_drop_empty(aug)

    # Pass 2: replay the survivors from their saved parameters, now over the
    # full window, to get the pre-flare (quiescent) observations too.
    states = GraphState.from_list(aug["params"].to_numpy())
    df = simulate_lightcurves(
        model=model,
        graph_state=states,
        num_samples=states.num_samples,
        survey_info=survey_info,
        obs_time_window_offset=FULL_WINDOW,
    )
    params = df["params"].copy()
    df = df.drop(columns=["params"])
    lc_augmented = results_augment_lightcurves(df)

    lc_augmented.to_parquet(os.path.join(out_dir, "mdwarf_results.parquet"))
    params.to_csv(os.path.join(out_dir, "mdwarf_params.csv"))


# ---------------------------------------------------------------------------
# Step 2: metrics
# ---------------------------------------------------------------------------


def _run_one_metric(metric_class, parquet_file, out_dir):
    """Run one metric on a parquet of lynx lightcurves; return its metric values."""
    from rubin_sim.maf import db, metricBundles, slicers

    slicer = slicers.LynxResultsSlicer()
    # With from_results=True, BaseLynxMetric sets col="lightcurve" itself,
    # so we don't pass col here.
    metric = metric_class(from_results=True)
    bundle = metricBundles.MetricBundle(metric, slicer, constraint="")
    results_db = db.ResultsDb(out_dir=out_dir)
    group = metricBundles.MetricBundleGroup(
        [bundle], parquet_file, out_dir=out_dir, results_db=results_db, db_table="lightcurves"
    )
    group.run_all()
    results_db.close()
    return list(bundle.metric_values)


def _detected(values):
    """Boolean array: which flares the metric flagged as detected."""
    return np.array([bool(v["metric_value"]) if isinstance(v, dict) else False for v in values])


def run_mdwarf_metrics(out_dir, num_samples=NUM_SAMPLES):
    """Run the count metric, then the measure metric on the flares it detected.

    num_samples must be the same number given to simulate_mdwarf; it is the
    denominator for the detection fractions.

    Writes {out_dir}/mdwarf_summary.csv and {out_dir}/lynx_fractions.png.
    """
    import nested_pandas as npd

    from rubin_sim.maf.metrics.mdwarf_flares_metrics import MDwarfCountMetric, MDwarfMeasureMetric

    parquet_file = os.path.join(out_dir, "mdwarf_results.parquet")
    lcs = npd.read_parquet(parquet_file)
    n_prefilter = len(lcs)  # flares that survived the pre-filter in simulate

    # Stage 1: count, on every flare that survived the pre-filter.
    values = _run_one_metric(MDwarfCountMetric, parquet_file, os.path.join(out_dir, "count"))
    detected = _detected(values)
    n_count = int(detected.sum())

    # Stage 2: measure, only on flares that count detected (saves compute).
    n_measure = 0
    if n_count > 0:
        after_count = os.path.join(out_dir, "mdwarf_after_count.parquet")
        lcs[detected].to_parquet(after_count)
        values = _run_one_metric(MDwarfMeasureMetric, after_count, os.path.join(out_dir, "measure"))
        n_measure = int(_detected(values).sum())

    # Fractions are of ALL simulated flares, so every row is comparable.
    summary = pd.DataFrame(
        {
            "stage": ["simulated", "after_prefilter", "count", "measure"],
            "n_flares": [num_samples, n_prefilter, n_count, n_measure],
        }
    )
    summary["fraction_of_simulated"] = summary["n_flares"] / num_samples
    summary.to_csv(os.path.join(out_dir, "mdwarf_summary.csv"), index=False)
    _plot_summary(summary, out_dir)


def _plot_summary(summary, out_dir):
    """Bar chart of the detection fraction at each stage."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(summary["stage"], summary["fraction_of_simulated"])
    ax.set_ylabel("fraction of simulated flares")
    ax.set_title(os.path.basename(os.path.abspath(out_dir)))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "lynx_fractions.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Script generation
# ---------------------------------------------------------------------------


def generate_lynx_commands(dbfiles=None, num_samples=NUM_SAMPLES, seed=42, out_dir=None):
    """Write lynx_script.sh with one line per simulation db.

    num_samples goes on both the simulate and metrics commands, so they agree.
    out_dir is the parent directory for the {sim_name}_lynx folders
    (default: the current directory).
    """
    if dbfiles is None:
        dbfiles = sorted(glob.glob("*.db"))

    with open("lynx_script.sh", "w") as output_file:
        for filename in dbfiles:
            run = os.path.basename(filename).replace(".db", "")
            run_dir = f"{run}_lynx" if out_dir is None else os.path.join(out_dir, f"{run}_lynx")
            os.makedirs(run_dir, exist_ok=True)
            s1 = (
                f"{CMD} simulate --simulation_db {filename} --out_dir {run_dir}"
                f" --num_samples {num_samples} --seed {seed}"
            )
            s2 = f"{CMD} metrics --out_dir {run_dir} --num_samples {num_samples}"
            print(s1 + " ; " + s2, file=output_file)


def generate_fasttransient_lynx():
    """Command-line entry: generate | simulate | metrics."""
    parser = argparse.ArgumentParser(description="M dwarf flare (LightCurveLynx) batch")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="write lynx_script.sh")
    g.add_argument(
        "--db",
        type=str,
        default=None,
        help="path to one opsim sqlite file, e.g. baseline_v5.3.0_10yrs.db (default: all *.db in this dir)",
    )
    g.add_argument("--num_samples", type=int, default=NUM_SAMPLES, help="flares to simulate")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="parent directory for the {sim_name}_lynx folders (default: current directory)",
    )

    s = sub.add_parser("simulate", help="Lynx simulation for one db")
    s.add_argument("--simulation_db", type=str, required=True)
    s.add_argument("--out_dir", type=str, required=True)
    s.add_argument("--num_samples", type=int, default=NUM_SAMPLES)
    s.add_argument("--seed", type=int, default=42)

    m = sub.add_parser("metrics", help="run MAF metrics on the simulated flares")
    m.add_argument("--out_dir", type=str, required=True)
    m.add_argument("--num_samples", type=int, default=NUM_SAMPLES, help="must match the simulate step")

    args = parser.parse_args()
    if args.command == "generate":
        if args.db is None:
            dbfiles = sorted(glob.glob("*.db"))
            dbfiles = [f for f in dbfiles if f not in ("trackingDb_sqlite.db", "resultsDb_sqlite.db")]
        else:
            dbfiles = [args.db]
        generate_lynx_commands(
            dbfiles=dbfiles,
            num_samples=args.num_samples,
            seed=args.seed,
            out_dir=args.out_dir,
        )
    elif args.command == "simulate":
        simulate_mdwarf(args.simulation_db, args.out_dir, args.num_samples, args.seed)
    else:
        run_mdwarf_metrics(args.out_dir, args.num_samples)


if __name__ == "__main__":
    generate_fasttransient_lynx()