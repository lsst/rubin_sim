# Base class for all metrics that use LightCurveLynx models. The can either
# take a precomputed light curve (saved in the slicepoint) or compute it
# dynamically using LightCurveLynx.

from .base_metric import BaseMetric

import glob
import os
from datetime import datetime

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
            # All we need is the "lightcurve" column from the result data.
            kwargs["col"] = "lightcurve"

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
        # If twe are computing metrics from the precomputed results, return the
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

    @staticmethod
    def _to_scalar(v):
        arr = np.asarray(v)
        return arr.item() if arr.size == 1 else arr.tolist()

    def _write_part(self, lc, params,outcomes):
        """
        Helper function to write simulated objects to files.
        Later, parquet files can be combined with combine_results
        
        Parameters
        ----------
        lc : ``Pandas DataFrame`
            A pandas data frame with the light curve information for the
            object. Result of self.get_lightcurve
        params : 
        outcomes : metric results
            
        Returns
        -------
        Nothing, just saves files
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
            "ra_dec_sampler_ra",
            "ra_dec_sampler_dec",
            "param_ra_dec_sampler_selected_table_index",
        )
        for k, v in dict(params).items():
            if any(s in str(k) for s in skip):
                continue
            row[f"param_{str(k).replace('.', '_')}"] = [self._to_scalar(v)]
        nf = NestedFrame(row, index=[sid])

        if lc is not None and len(lc) > 0:
            flat = pd.DataFrame(lc).copy()
            flat.index = [sid] * len(flat)
        else:
            flat = pd.DataFrame({c: pd.Series(dtype=t) for c, t in _LC_DTYPES.items()})
        nf = nf.join_nested(flat, "lightcurve")
        nf.to_parquet(os.path.join(self.parts_dir, f"part_{sid:07d}.parquet"))

    def combine_results(self, filename="results.parquet"):
        from lightcurvelynx.utils.post_process_results import concat_results
        from nested_pandas import read_parquet
        if self.parts_dir is None:
            raise RuntimeError("combine_results requires save_params=True.")

        paths = sorted(glob.glob(os.path.join(self.parts_dir, "part_*.parquet")))
        if not paths:
            raise RuntimeError(f"No part files found in {self.parts_dir}.")
        results = concat_results([read_parquet(p) for p in paths])
        results.to_parquet(os.path.join(self.save_dir, filename))
        return results
        
    @staticmethod
    def _to_scalar(v):
        arr = np.asarray(v)
        return arr.item() if arr.size == 1 else arr.tolist()

    def _write_part(self, slice_point, lc, params, **metricnames):
        """
        Helper function to write simulated objects to files.
        Later, use combine_results to make it one parquet file.

        Params
        """
        sid = int(slice_point["sid"])
        row = {
            "sid": [sid],
            "ra": [float(slice_point["ra"])],
            "dec": [float(slice_point["dec"])],
            "nobs": [0 if lc is None else len(lc)],
            "recognize": [bool(recognize)],
            "spectrig": [bool(spectrig)],
        }
        skip = ( #unnecessary to save (duplicates)
            "NumpyRandomFunc",
            "ra_dec_sampler_ra",
            "ra_dec_sampler_dec",
            "param_ra_dec_sampler_selected_table_index",
        )
        for k, v in dict(params).items():
            if any(s in str(k) for s in skip):
                continue
            row[f"param_{str(k).replace('.', '_')}"] = [self._to_scalar(v)]
        nf = NestedFrame(row, index=[sid])

        if lc is not None and len(lc) > 0:
            flat = pd.DataFrame(lc).copy()
            flat.index = [sid] * len(flat)
        else:
            flat = pd.DataFrame({c: pd.Series(dtype=t) for c, t in _LC_DTYPES.items()})
        nf = nf.join_nested(flat, "lightcurve")
        nf.to_parquet(os.path.join(self.parts_dir, f"part_{sid:07d}.parquet"))

    def combine_results(self, filename="results.parquet"):
        from lightcurvelynx.utils.post_process_results import concat_results
        from nested_pandas import read_parquet

        paths = sorted(glob.glob(os.path.join(self.parts_dir, "part_*.parquet")))
        if not paths:
            raise RuntimeError(f"No part files found in {self.parts_dir}.")
        results = concat_results([read_parquet(p) for p in paths])
        results.to_parquet(os.path.join(self.save_dir, filename))
        return results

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
