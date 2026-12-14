# Base class for all metrics that use LightCurveLynx models. The can either
# take a precomputed light curve (saved in the slicepoint) or compute it
# dynamically using LightCurveLynx.

import glob
import os
from datetime import datetime

import numpy as np

from .base_metric import BaseMetric

# Column dtypes of the light curve, used to build an empty nested entry
# for objects with no observations.
_LC_DTYPES = {
    "mjd": float,
    "filter": object,
    "flux": float,
    "fluxerr": float,
    "flux_perfect": float,
    "survey_idx": int,
    "obs_idx": int,
    "is_saturated": bool,
}


class BaseLynxMetric(BaseMetric):
    """
    Base class for LightCurveLynx metrics, extending the BaseMetric class.

    This class can either use from the loaded "lightcurve" data (in the
    data_slice) via the `LynxResultsSlicer` or compute it dynamically using
    LightCurveLynx via the data by the `LynxSamplerSlicer`.

    Parameters
    ----------
    from_results : `bool` or `None`
        Whether to use precomputed results or compute them dynamically.
        This is a required keyword argument that must be specified as
        True or False. Default is None, which will raise an error.
    **kwargs
        Additional keyword arguments passed to the parent class (BaseMetric).
    """

    # The columns from the Opsim database that are required for simulations.
    _simulate_cols = [
        "fieldRA",
        "fieldDec",
        "band",
        "visitExposureTime",
        "numExposures",
        "seeingFwhmEff",
        "skyBrightness",
        "observationStartMJD",
        "airmass",
    ]

    # Keyword arguments for the LightCurveLynx simulation that the user
    # can override.
    _lynx_simulate_overridable = [
        "obstable_save_cols",
        "param_cols",
        "obs_time_window_offset",
        "rest_time_window_offset",
        "apply_saturation",
        "output_file_path",
        "drop_empty_rows",
    ]

    def __init__(self, *args, from_results=None, save_params=False, save_dir=None, **kwargs):
        if from_results is None:
            raise ValueError("from_results must be specified as True or False.")
        self.from_results = from_results

        if save_params and save_dir is None:
            raise ValueError("save_dir must be given when save_params=True.")
        if save_params and from_results:
            raise ValueError("save_params=True requires from_results=False.")
        self.save_params = save_params
        self.save_dir = save_dir
        self.parts_dir = None
        if self.save_params:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.parts_dir = os.path.join(self.save_dir, f"run_{stamp}")
            os.makedirs(self.parts_dir, exist_ok=True)

        if not self.from_results:
            # Update the columns that we need to fetch from the Opsim database
            # to ensure we have all the necessary columns for the simulation.
            kwargs["col"] = list(set(kwargs.get("col", []) + self._simulate_cols))
        else:
            # All we need are these columns from the result data.
            kwargs["col"] = ["lightcurve", "t_peak_mjd"]

        # Extract time window (and other simulation-related parameters) from
        # kwargs if provided.
        self.lynx_simulate_params = {}
        for key in self._lynx_simulate_overridable:
            if key in kwargs:
                self.lynx_simulate_params[key] = kwargs.pop(key)

        # Initialize the parent class with the updated keyword arguments.
        super().__init__(*args, **kwargs)

    def get_lightcurve(self, data_slice, slice_point):
        """
        Get the light curve for the given data slice and slice point. This
        may mean running a new LightCurveLynx simulation. The data is returned
        in a pandas DataFrame with columns such as mjd, flux, and fluxerr.

        Parameters
        ----------
        data_slice : `numpy.ndarray`, (N,)
           Values passed to metric by the slicer, which the metric will
           use to calculate metric values at each slice_point.
        slice_point : `dict` or None
           Dictionary of slice_point metadata passed to each metric.
           E.g. the ra/dec of the healpix pixel.

        Returns
        -------
        lightcurve : `Pandas DataFrame`
            A pandas data frame with the light curve information for the
            object.
        """
        # If we are computing metrics from the precomputed results, return the
        # lightcurve from the data slice.
        if self.from_results:
            return data_slice[0][0]

        # Check that we have the model and the parameters.
        if "lynx_model" not in slice_point or "lynx_params" not in slice_point:
            raise ValueError("Slice point must contain 'lynx_model' and 'lynx_params'.")

        # Make sure we can use the LightCurveLynx libraries.
        try:
            from lightcurvelynx.utils.maf_api import MAFQueryTable, execute_maf_query
        except ImportError:
            raise ImportError(
                "LightCurveLynx is needed to run the LynxDetectionMetric. "
                "It is not installed by default. Install it with "
                "`pip install lightcurvelynx`."
            )

        # Convert the numpy table into a dictionary and use that to
        # initialize the MAF query table.
        data_dict = {col: data_slice[col] for col in self._simulate_cols}
        maf_query_table = MAFQueryTable(data_dict)

        # Execute the MAF query to retrieve the lightcurve data for
        # this slice point.
        lightcurve_data, _ = execute_maf_query(
            slice_point["lynx_model"],
            maf_query_table,
            graph_state=slice_point["lynx_params"],
            **self.lynx_simulate_params,
        )
        return lightcurve_data

    def get_lynx_params(self, data_slice, slice_point):
        return slice_point.get("lynx_params", None)

    def get_peak_info(self, slice_point, band_wavelengths=None, **kwargs):
        """Per-band peak time/flux for this object,
        computed once and cached on the slice_point.

        Returns {band: {"t_peak_days", "flux_nJy", "at_edge"}}.
        """
        if "lynx_peaks" in slice_point:
            return slice_point["lynx_peaks"]
        model = slice_point["lynx_model"]
        if not hasattr(model, "peak_fluxes"):
            raise TypeError(f"{type(model).__name__} has no peak_fluxes method.")
        peaks = model.peak_fluxes(slice_point["lynx_params"], band_wavelengths=band_wavelengths, **kwargs)
        slice_point["lynx_peaks"] = peaks
        return peaks

    @staticmethod
    def flatten_peaks(peaks):
        """Flatten get_peak_info output into scalar columns for _write_part."""
        out = {}
        for band, d in peaks.items():
            out[f"peak_flux_{band}"] = d["flux_nJy"]
            out[f"peak_t_{band}"] = d["t_peak_days"]
            out[f"peak_at_edge_{band}"] = d["at_edge"]
        return out

    @staticmethod
    def _to_scalar(v):
        arr = np.asarray(v)
        return arr.item() if arr.size == 1 else arr.tolist()

    def _write_part(self, slice_point, lc, params, outcomes):
        """
        Helper function to write simulated objects to files.
        Later, parquet files can be combined with combine_results

        Parameters
        ----------
        slice_point : `dict` or None
           Dictionary of slice_point metadata passed to each metric.
           E.g. the ra/dec of the healpix pixel.
        lc : `Pandas DataFrame`
            A pandas data frame with the light curve information for the
            object. Result of self.get_lightcurve.
            None if the object had no observations; it is still saved
            (with nobs = 0) so that it counts in the efficiency denominator.
        params : `dict`-like or None
            The sampled model parameters for this object, as returned by
            `get_lynx_params`. Each entry is saved as a
            "param_<name>" column, with "." in names replaced by "_".
            Parameters matching `_save_skip_patterns` are left out. If
            None, no parameter columns are written.
        outcomes : `dict`
            The metric results for this object, as {column_name: value}.
            Each entry is saved as its own column. Values must be scalars
            (or convertible by `_to_scalar`)

        Returns
        -------
        None
            Writes `part_<sid>.parquet` into `self.parts_dir`.
        """
        import pandas as pd
        from nested_pandas import NestedFrame

        sid = int(slice_point["sid"])
        row = {
            "sid": [sid],
            "ra": [float(slice_point["ra"])],
            "dec": [float(slice_point["dec"])],
            "nobs": [0 if lc is None else len(lc)],
        }
        for name, value in outcomes.items():
            row[name] = [self._to_scalar(value)]
        skip = (
            "NumpyRandomFunc",
            "BasicMathNode",
            "ra_dec_sampler_ra",
            "ra_dec_sampler_dec",
            "table_index",
            "GivenValueSampler",
        )
        for k, v in params.to_dict().items():
            if any(s in str(k) for s in skip):
                continue
            row[f"{str(k).replace('.', '_')}"] = [self._to_scalar(v)]
        nf = NestedFrame(row, index=[sid])

        if lc is not None and len(lc) > 0:
            flat = pd.DataFrame(lc).copy()
            flat.index = [sid] * len(flat)
        else:
            flat = pd.DataFrame({c: pd.Series(dtype=t) for c, t in _LC_DTYPES.items()})
        nf = nf.join_nested(flat, "lightcurve")
        nf.to_parquet(os.path.join(self.parts_dir, f"part_{sid:07d}.parquet"))

    def combine_results(self, filename="results.parquet"):
        """
        Combine all part files from this run into a single NestedFrame
        and save it to `save_dir`.

        Parameters
        ----------
        filename : `str` or `None`, optional
            Name of the combined parquet file, written to `self.save_dir`
            (not the run subfolder). Defaults to "results.parquet". An
            existing file with the same name is overwritten.
            If `None`, file is not written to disk.

        Returns
        -------
        results : `nested_pandas.NestedFrame`
            NestedFrame with one row per slice point, with the scalar columns
            (sid, ra, dec, nobs, the metric outcomes, and the param_* columns)
            and a nested "lightcurve" column.

        Raises
        ------
        RuntimeError
            If `save_params` was not enabled, or if no part files are found
            in `self.parts_dir`.
        """
        from lightcurvelynx.utils.post_process_results import concat_results
        from nested_pandas import read_parquet

        if self.parts_dir is None:
            raise RuntimeError("combine_results requires save_params=True.")

        paths = sorted(glob.glob(os.path.join(self.parts_dir, "part_*.parquet")))
        if not paths:
            raise RuntimeError(f"No part files found in {self.parts_dir}.")
        results = concat_results([read_parquet(p) for p in paths])
        if filename is not None:
            results.to_parquet(os.path.join(self.save_dir, filename))
        return results

    def get_rise_cutoff(self, data_slice, slice_point, band_wavelengths=None):
        """
        MJD of the peak (rise cutoff),
        from saved results or computed from the model.
        """
        if self.from_results:
            return float(data_slice[0]["t_peak_mjd"])
        peaks = self.get_peak_info(slice_point, band_wavelengths=band_wavelengths or {"g": 4827.0})
        model, state = slice_point["lynx_model"], slice_point["lynx_params"]
        t0 = model.get_local_params(state)["t0"]
        return t0 + peaks["g"]["t_peak_days"]


class LynxObsCountMetric(BaseLynxMetric):
    """
    A simple test metric that will probably be removed later.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def run(self, data_slice, slice_point):
        """Calculate metric values.

        Parameters
        ----------
        data_slice : `numpy.ndarray`, (N,)
           Values passed to metric by the slicer, which the metric will
           use to calculate metric values at each slice_point.
        slice_point : `dict` or None
           Dictionary of slice_point metadata passed to each metric.
           E.g. the ra/dec of the healpix pixel.

        Returns
        -------
        metricValue : `int` `float` or `object`
            The metric value at each slice_point."""
        lc = self.get_lightcurve(data_slice, slice_point)
        if lc is None:
            return 0
        return len(lc["flux"])
