__all__ = ("GRBAfterglowMetric",)

import numpy as np
from lightcurvelynx.utils.post_process_results import lightcurve_compute_snr

from rubin_sim.maf.metrics.base_lynx_metrics import BaseLynxMetric


class GRBAfterglowMetric(BaseLynxMetric):
    """
    Can use the dynamic Lynx slicer! (The static slicer also works)
    To recognize a GRB afterglow: Requires 2 observations in different filters
    within 12 hours AND two observations in THE SAME filters showing magnitude
    change. As an additional metric, events are flagged as spectroscopically
    triggerable if they reach at least mag 21 in any filter.

    Optionally, can save parameters and light curves to file
    so that we can analyze their effect on metric results.
    """

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)
        self.metric_dtype = object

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
            params = self.get_lynx_params(data_slice, slice_point)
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
                        # compare the difference in flux to the error
                        # in quadrature
                        # and require >3 sigma difference to be recognized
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
            self._write_part(
                slice_point,
                lc,
                params,
                {"recognize": metric_value_recognize, "spectrig": metric_value_spectrig},
            )

        return {
            "metric_value_recognize": metric_value_recognize,
            "metric_value_spectrig": metric_value_spectrig,
        }

    def reduce_metric_value_recognize(self, metric_value):
        return metric_value["metric_value_recognize"]

    def reduce_metric_value_spectrig(self, metric_value):
        return metric_value["metric_value_spectrig"]
