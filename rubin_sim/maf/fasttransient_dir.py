__all__ = ("fasttransient_dir",)
 
import argparse
import glob
import os
import shutil
 
import matplotlib
import numpy as np
 
import rubin_sim.maf.batches as batches
import rubin_sim.maf.db as db
import rubin_sim.maf.metric_bundles as mb
 
matplotlib.use("Agg")
 
# ---------------------------------------------------------------------------
# M dwarf flare simulation settings
# ---------------------------------------------------------------------------
 
# Number of flares to simulate.
NUM_SAMPLES = 100000
# Only simulate visits in these bands.
BANDS = ["u", "g", "r"]
# Drop points below this snr before the (slow) re-simulation.
MIN_SNR = 10
# Window around peak for the first pass (twice max from Hilton 2011).
OBS_WINDOW = (-0.11, 0.4)
# Window for the second pass: the whole pre-flare history plus 1.5 days
# after peak, so metrics can compare flare flux to quiescent flux.
FULL_WINDOW = (-365 * 10, 1.5)
# Name of the flare FWHM parameter in the model. Points later than
# 2 x FWHM after peak are dropped.
FWHM_PARAM = "MDwarfFlareModel_0.flare_fwhm"
 
 
def simulate_mdwarf_flares(simulation_db, out_dir, num_samples=NUM_SAMPLES, seed=42):
    """Simulate M dwarf flares against one opsim and save lightcurves.
 
    Writes mdwarf_results.parquet and mdwarf_params.csv to out_dir.
 
    Parameters
    ----------
    simulation_db : `str`
        Path to the opsim sqlite database.
    out_dir : `str`
        Directory for the outputs (created if needed).
    num_samples : `int`, optional
        Number of flares to simulate.
    seed : `int`, optional
        Random seed for the simulation.
 
    Returns
    -------
    parquet_file : `str`
        Path to the saved lightcurves.
    """
    # LightCurveLynx is an optional dependency, so import it only here.
    from lightcurvelynx.graph_state import GraphState
    from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
    from lightcurvelynx.models.mdwarf_flare_model import MDwarfFlareModel
    from lightcurvelynx.obstable.opsim import OpSim
    from lightcurvelynx.simulate import simulate_lightcurves
    from lightcurvelynx.survey_info import SurveyInfo
    from lightcurvelynx.utils.post_process_results import (
        results_augment_lightcurves,
        results_drop_empty,
    )
 
    os.makedirs(out_dir, exist_ok=True)
 
    # Opsim restricted to the bands we care about.
    ops_data = OpSim.from_db(simulation_db, use_detector_footprint="lsst")
    mask = ops_data["band"].isin(BANDS)
    survey_info = SurveyInfo(obstable=ops_data.filter_rows(mask), survey_name="LSST")
    # Only place objects where LSST can see them.
    moc = ops_data.build_moc()
 
    # Flare peak times: uniform over the whole survey.
    t0 = NumpyRandomFunc("uniform", low=np.min(ops_data["time"]), high=np.max(ops_data["time"]))
    model = MDwarfFlareModel(t0=t0, MOC=moc)
 
    # Pass 1: a short window around peak, to find which flares are ever
    # observed usefully.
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
    print(
        f"{len(aug)} of {num_samples} simulated flares have usable "
        "observations; detection fractions below are of those."
    )
 
    # Pass 2: replay the survivors from their saved parameters, now over
    # the full window, to get the pre-flare (quiescent) observations too.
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
 
    parquet_file = os.path.join(out_dir, "mdwarf_results.parquet")
    lc_augmented.to_parquet(parquet_file)
    params.to_csv(os.path.join(out_dir, "mdwarf_params.csv"))
    return parquet_file
 
 
def fasttransient_dir():
    """Run the fast transient batches on all .db files in a directory.
 
    Currently this runs the M dwarf flare batch (static slicer: lightcurves
    are simulated once with LightCurveLynx, saved, then measured).
    Results for each simulation go to {sim_name}_lynx.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=str, default=None)
    parser.add_argument(
        "--num_samples",
        type=int,
        default=NUM_SAMPLES,
        help="Number of M dwarf flares to simulate.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no_clobber",
        dest="no_clobber",
        action="store_true",
        default=False,
        help="Do not remove existing directory outputs",
    )
    parser.add_argument(
        "--skip_simulate",
        dest="skip_simulate",
        action="store_true",
        default=False,
        help="Reuse lightcurves already in the output directory and only "
        "rerun the metrics. Existing output directories are not removed.",
    )
    args = parser.parse_args()
 
    # If db not given, scan for databases in the current directory.
    if args.db is None:
        # Just look for any .db files in this directory
        db_files = glob.glob("*.db")
        # But remove trackingDb and results_db if they're there
        try:
            db_files.remove("trackingDb_sqlite.db")
        except ValueError:
            pass
        try:
            db_files.remove("resultsDb_sqlite.db")
        except ValueError:
            pass
    else:
        db_files = [args.db]
 
    sim_names = [os.path.basename(name).replace(".db", "") for name in db_files]
 
    for filename, sim_name in zip(db_files, sim_names):
        # Set and create if needed the output directory
        out_dir = sim_name + "_lynx"
        # Never remove the directory when reusing its lightcurves.
        if not args.no_clobber and not args.skip_simulate:
            if os.path.isdir(out_dir):
                shutil.rmtree(out_dir)
 
        # Static slicer: M dwarf flares. The lightcurves are simulated
        # first, then the batch's metrics are run on the saved file
        # (not on the opsim database).
        parquet_file = os.path.join(out_dir, "mdwarf_results.parquet")
        if not args.skip_simulate:
            parquet_file = simulate_mdwarf_flares(
                filename, out_dir, num_samples=args.num_samples, seed=args.seed
            )
        bdict = batches.mdwarf_flares_batch(run_name=sim_name)
        results_db = db.ResultsDb(out_dir=out_dir)
        group = mb.MetricBundleGroup(
            bdict,
            parquet_file,
            out_dir=out_dir,
            results_db=results_db,
            db_table="lightcurves",
            save_early=False,
        )
        group.run_all(clear_memory=True, plot_now=False)
        results_db.close()
 
        # Dynamic fast transients (LFBOTs, GRB afterglows, ...) go here.
        # They need no simulate step or saved parquet: build a bundle dict
        # with a batch function (using LynxSamplerSlicer), then run it on
        # the opsim database as metadata_dir does:
        #
        #   bdict = batches.<dynamic_batch>(run_name=sim_name, ...)
        #   results_db = db.ResultsDb(out_dir=out_dir)
        #   group = mb.MetricBundleGroup(
        #       bdict, filename, out_dir=out_dir, results_db=results_db
        #   )
        #   group.run_all(clear_memory=True, plot_now=True)
        #   results_db.close()
 
