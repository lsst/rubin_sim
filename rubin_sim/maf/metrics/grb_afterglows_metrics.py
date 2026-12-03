__all__ = ("GRBAfterglowMetric",)

import glob
import os
from datetime import datetime

import numpy as np
import pandas as pd
from lightcurvelynx.utils.post_process_results import lightcurve_compute_snr
from nested_pandas import NestedFrame

from rubin_sim.maf.metrics.base_lynx_metrics import BaseLynxMetric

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


class GRBAfterglowMetric(BaseLynxMetric):
    """
    Currently set up to use the dynamic Lynx slicer!
    To recognize a GRB afterglow: Requires 2 observations in different filters
    within 12 hours AND two observations in THE SAME filters showing magnitude
    change. As an additional metric, events are flagged as spectroscopically
    triggerable if they reach at least mag 21 in any filter.

    Optionally, can save parameters and light curves to file
    so that we can analyze their effect on metric results.
    """

    def __init__(self, *args, save_params=False, save_dir=None, **kwargs):
        if save_params and save_dir is None:
            raise ValueError("save_dir must be given when save_params=True.")
        self.save_params = save_params
        self.save_dir = save_dir
        if self.save_params:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.parts_dir = os.path.join(self.save_dir, f"run_{stamp}")
            os.makedirs(self.parts_dir, exist_ok=True)
        super().__init__(*args, **kwargs)
        self.metric_dtype = object

    @staticmethod
    def _to_scalar(v):
        arr = np.asarray(v)
        return arr.item() if arr.size == 1 else arr.tolist()

    def _write_part(self, slice_point, lc, params, recognize, spectrig):
        sid = int(slice_point["sid"])
        row = {
            "sid": [sid],
            "ra": [float(slice_point["ra"])],
            "dec": [float(slice_point["dec"])],
            "nobs": [0 if lc is None else len(lc)],
            "recognize": [bool(recognize)],
            "spectrig": [bool(spectrig)],
        }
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

        paths = sorted(glob.glob(os.path.join(self.parts_dir, "part_*.parquet")))
        if not paths:
            raise RuntimeError(f"No part files found in {self.parts_dir}.")
        results = concat_results([read_parquet(p) for p in paths])
        results.to_parquet(os.path.join(self.save_dir, filename))
        return results

    def run(self, data_slice, slice_point):
        """
        Calculate metric values.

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
            The metric value at each slice_point.
        """
        metric_value_recognize = False
        metric_value_spectrig = False
        params = None
        if self.save_params:
            lc, params = self.get_lightcurve_and_params(data_slice, slice_point)
        else:
            lc = self.get_lightcurve(data_slice, slice_point)
        if lc is not None:
            flux = lc["flux"].to_numpy()
            fluxerr = lc["fluxerr"].to_numpy()
            valid_mask = (flux > 0) & (fluxerr > 0)
            lc_valid = lc.copy()[valid_mask]
            lc_snr = lightcurve_compute_snr(flux[valid_mask], fluxerr[valid_mask])
            lc_valid["snr"] = lc_snr
            detected_mask = lc_valid["snr"] > 5  # only using detected data points
            if np.sum(detected_mask) > 2:
                observed_points = lc_valid[detected_mask]

                t = observed_points["mjd"].to_numpy()
                filt = observed_points["filter"].to_numpy()
                close_in_time = np.abs(t[:, None] - t[None, :]) < 0.5
                different_filter = filt[:, None] != filt[None, :]
                two_filters_close = np.any(close_in_time & different_filter)

                if two_filters_close:
                    # for each band, see if any data points are observed
                    for band in np.unique(filt):
                        observations_in_filter = observed_points[observed_points["filter"] == band]

                        if len(observations_in_filter) < 2:  # want two+ in same filter
                            continue

                        diff = (
                            observations_in_filter["flux"].to_numpy()[:, None]
                            - observations_in_filter["flux"].to_numpy()[None, :]
                        )
                        err_combo = np.sqrt(
                            observations_in_filter["fluxerr"].to_numpy()[:, None] ** 2
                            + observations_in_filter["fluxerr"].to_numpy()[None, :] ** 2
                        )
                        if np.any(np.abs(diff / err_combo) > 3):
                            metric_value_recognize = True
                            if np.any(observed_points["flux"] > 14454):  # 21 mags
                                metric_value_spectrig = True
                            break
        if self.save_params:
            self._write_part(slice_point, lc, params, metric_value_recognize, metric_value_spectrig)

        return {
            "metric_value_recognize": metric_value_recognize,
            "metric_value_spectrig": metric_value_spectrig,
        }

    def reduce_metric_value_recognize(self, metric_value):
        return metric_value["metric_value_recognize"]

    def reduce_metric_value_spectrig(self, metric_value):
        return metric_value["metric_value_spectrig"]
