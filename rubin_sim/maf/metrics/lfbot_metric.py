__all__ = ("LFBOTMetrics",)

import numpy as np
from lightcurvelynx.utils.post_process_results import lightcurve_compute_snr

from rubin_sim.maf.metrics.base_lynx_metrics import BaseLynxMetric


class LFBOTMetrics(BaseLynxMetric):
    """
    Two metrics:
    To catch a LFBOT on the rise and use it for single object studies:
    requires two epochs (>30min) with one having color info
    to flag it as both rapidly rising and blue

    To study an LFBOT in retrospect - useful for rate studies,
    not for single object studies -
    we require at least three epochs (separated by 30min-6 days)
    to reconstruct a sense of the halfmax, over a duration of under 9 days

    Can use the dynamic slicer or the static slicer!

    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.metric_dtype = object

    def get_rise_cutoff(self, data_slice, slice_point, band_wavelengths={"g": 4827.0}):
        """
        MJD of the peak (rise cutoff),
        from saved results or computed from the model.
        """
        if self.from_results:
            return float(data_slice[0]["t_peak_mjd"])
        model, state = slice_point["lynx_model"], slice_point["lynx_params"]
        peaks = model.peak_fluxes(slice_point["lynx_params"], band_wavelengths=band_wavelengths)
        t0 = model.get_local_params(state)["t0"]
        return t0 + peaks["g"]["t_peak_days"]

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
        metric_value_rise = False
        metric_value_autopsy = False
        params = self.get_lynx_params(data_slice, slice_point)
        lc = self.get_lightcurve(data_slice, slice_point)
        t_peak_mjd = None
        if lc is not None:
            flux = lc["flux"].to_numpy()
            fluxerr = lc["fluxerr"].to_numpy()
            valid_mask = (flux > 0) & (fluxerr > 0)
            lc_valid = lc.copy()[valid_mask]
            lc_snr = lightcurve_compute_snr(flux[valid_mask], fluxerr[valid_mask])
            lc_valid["snr"] = lc_snr
            detected_mask = lc_valid["snr"] > 5  # only using detected data points
            if np.sum(detected_mask) >= 3:
                observed_points = lc_valid[detected_mask]

                t = observed_points["mjd"].to_numpy()  # days
                t_sorted = np.sort(t)

                min_sep = 30 / 60 / 24  # 30 min in days
                max_sep = 6.0
                max_span = 9.0  # consider removing this criteria
                # if they are all simulated to be shorter than this

                # dt[i, j] = t[j] - t[i]; valid[i, j]
                # means j is an acceptable "next epoch" after i
                dt = t_sorted[None, :] - t_sorted[:, None]
                valid = (dt >= min_sep) & (dt <= max_sep)

                # For each point m treated as the MIDDLE epoch:
                # latest valid previous epoch and earliest valid next epoch
                t_prev = np.where(valid, t_sorted[:, None], -np.inf).max(axis=0)
                t_next = np.where(valid, t_sorted[None, :], np.inf).min(axis=1)

                # span of the tightest triple centered on each m
                span = t_next - t_prev  # inf where no valid triple exists
                metric_value_autopsy = bool(np.any(span < max_span))

                t_peak_mjd = self.get_rise_cutoff(data_slice, slice_point)

                lc_rise_mask = (observed_points["mjd"] < t_peak_mjd).to_numpy()
                observed_in_rise = observed_points[lc_rise_mask]
                filt = observed_in_rise["filter"].to_numpy()
                t_rise = observed_in_rise["mjd"].to_numpy()

                dt_rise = np.abs(t_rise[:, None] - t_rise[None, :])
                close_in_time = dt_rise < (0.5 / 24)
                far_in_time = dt_rise > (0.5 / 24)
                different_filter = filt[:, None] != filt[None, :]
                same_filt = filt[:, None] == filt[None, :]

                if np.any(close_in_time & different_filter) and np.any(same_filt & far_in_time):
                    metric_value_rise = True

        if self.save_params:
            self._write_part(
                slice_point,
                lc,
                params,
                {
                    "metric_value_rise": metric_value_rise,
                    "metric_value_autopsy": metric_value_autopsy,
                    "t_peak_mjd": t_peak_mjd,
                },
            )
        return {
            "metric_value_rise": metric_value_rise,
            "metric_value_autopsy": metric_value_autopsy,
            "t_peak_mjd": t_peak_mjd,
        }

    def reduce_metric_value_rise(self, metric_value):
        return metric_value["metric_value_rise"]

    def reduce_metric_value_autopsy(self, metric_value):
        return metric_value["metric_value_autopsy"]
