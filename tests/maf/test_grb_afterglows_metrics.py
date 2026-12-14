import unittest

import numpy as np
import pandas as pd

from rubin_sim.maf.metrics.grb_afterglows_metrics import GRBAfterglowMetric


def _test_metric(metric_val):
    """
    This can test the GRBAfterglowMetric with
    simplistic data slices.

    Parameters
    ----------
    metric_val : metric_value_recognize or metric_value_spectrig
    """
    metric = GRBAfterglowMetric(save_params=False, from_results=True)
    # check that if there are no points near t0 then it's false
    filters = ["u", "g", "r"]
    time_rel = [-10, -9, -8]
    snr = [100, 100, 100]
    flux = [1000, 1001, 2000]
    fluxerr = [1, 1, 1]
    test_data_slice_too_early = [
        [pd.DataFrame({"filter": filters, "mjd": time_rel, "snr": snr, "flux": flux, "fluxerr": fluxerr})]
    ]
    assert not metric.run(test_data_slice_too_early, None)[metric_val]

    # check that it returns false if we have a densely sampled flat line
    filters = ["g"] * 100
    time_rel = np.linspace(-10, 10, 100)
    snr = np.full(100, 100)
    flux = [10000] * 100
    fluxerr = [1] * 100
    test_data_slice_flat = [
        [pd.DataFrame({"filter": filters, "mjd": time_rel, "snr": snr, "flux": flux, "fluxerr": fluxerr})]
    ]
    assert not metric.run(test_data_slice_flat, None)[metric_val]

    # check that it returns true if we have a densely sampled transient
    # that meets both color and mag change requirements
    filters = ["g", "u"] * 50
    time_rel = np.linspace(0, 10, 100)
    snr = np.full(100, 100)
    flux = ([10000] * 50) + ([20000] * 50)
    fluxerr = [1] * 100
    test_data_slice_transient = [
        [pd.DataFrame({"filter": filters, "mjd": time_rel, "snr": snr, "flux": flux, "fluxerr": fluxerr})]
    ]
    assert metric.run(test_data_slice_transient, None)[metric_val]

    # check that it returns false if we have color but not mag change

    filters = ["g", "u"] * 50
    time_rel = np.linspace(0, 10, 100)
    snr = np.full(100, 100)
    flux = [10000] * 100
    fluxerr = [1] * 100
    test_data_slice_transient = [
        [pd.DataFrame({"filter": filters, "mjd": time_rel, "snr": snr, "flux": flux, "fluxerr": fluxerr})]
    ]
    assert not metric.run(test_data_slice_transient, None)[metric_val]

    # check that it returns false if we have mag change but not color

    filters = ["g"] * 100
    time_rel = np.linspace(0, 10, 100)
    snr = np.full(100, 100)
    flux = ([10000] * 50) + ([20000] * 50)
    fluxerr = [1] * 100
    test_data_slice_transient = [
        [pd.DataFrame({"filter": filters, "mjd": time_rel, "snr": snr, "flux": flux, "fluxerr": fluxerr})]
    ]
    assert not metric.run(test_data_slice_transient, None)[metric_val]

    # check that it returns false if we have a good transient that's too noisy
    filters = ["g", "u"] * 50
    time_rel = np.linspace(-10, 10, 100)
    snr = np.full(100, 100)
    flux = ([10000] * 50) + ([20000] * 50)
    fluxerr = [20000] * 100
    test_data_slice_noisy_transient = [
        [pd.DataFrame({"filter": filters, "mjd": time_rel, "snr": snr, "flux": flux, "fluxerr": fluxerr})]
    ]
    assert not metric.run(test_data_slice_noisy_transient, None)[metric_val]


def _create_basic_opssim_data(num_points):
    """Create a data set that has all the rows we need for simulation.
    Copied from test_lynx_utils"""
    band_choices = ["u", "g", "r"]
    data = {
        "observationStartMJD": np.arange(60000, 60000 + num_points * 0.1, 0.1).tolist(),
        "fieldRA": np.full(num_points, 200.5).tolist(),
        "fieldDec": np.full(num_points, -10.0).tolist(),
        "rotSkyPos": np.full(num_points, 0.0).tolist(),
        "band": [band_choices[i % len(band_choices)] for i in range(num_points)],
        "visitExposureTime": np.full(num_points, 30.0).tolist(),
        "numExposures": np.full(num_points, 2).tolist(),
        "seeingFwhmEff": np.full(num_points, 0.8).tolist(),
        "skyBrightness": np.full(num_points, 21.0).tolist(),
        "airmass": np.full(num_points, 1.2).tolist(),
    }
    return data


class TestStaticGRBAfterglowMetric(unittest.TestCase):
    """
    Tests the GRB Afterglow Metrics
    """

    def test_simple_tests(self):
        for metric_val in ["metric_value_recognize", "metric_value_spectrig"]:
            _test_metric(metric_val)

    # test that if we have a dim real transient, it triggers
    # metric_value_recognize but not metric_value_spectrig
    def test_no_spectrig(self):
        metric = GRBAfterglowMetric(save_params=False, from_results=True)
        filters = ["g", "u"] * 50
        time_rel = np.linspace(0, 10, 100)
        snr = np.full(100, 100)
        flux = ([100] * 50) + ([200] * 50)
        fluxerr = [1] * 100
        test_data_slice_transient = [
            [pd.DataFrame({"filter": filters, "mjd": time_rel, "snr": snr, "flux": flux, "fluxerr": fluxerr})]
        ]
        assert metric.run(test_data_slice_transient, None)["metric_value_recognize"]
        assert not metric.run(test_data_slice_transient, None)["metric_value_spectrig"]


class TestDynamicGRBAfterglowMetric(unittest.TestCase):
    """
    Tests the GRB Afterglow Metrics with the sampler slicer
    """

    def setUp(self):
        from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
        from lightcurvelynx.models.basic_models import SinWaveModel

        # Create a basic data set with everything we need to run a simulation.
        self.data = _create_basic_opssim_data(num_points=10)

        # Create a basic LightCurveLynx model for simulation.
        # it should meet the requirements although it's a different shape.
        self.model = SinWaveModel(
            brightness=20000.0,
            amplitude=10000.0,
            frequency=0.25,  # rises by amp in one da
            t0=np.min(self.data["observationStartMJD"]),
            ra=NumpyRandomFunc("normal", loc=200.5, scale=0.01),
            dec=NumpyRandomFunc("normal", loc=10.0, scale=0.01),
            node_label="sin_wave_model",
        )

    def test_with_lynx_sampler_slicer(self):
        """Test using the lynx sampler slicer dynamically"""
        # Create a slice point with the model and a single sampled state.
        slice_point = {
            "sid": 0,
            "lynx_model": self.model,
            "lynx_params": self.model.sample_parameters(num_samples=1),
        }

        metric = GRBAfterglowMetric(save_params=False, from_results=False)
        assert metric.run(self.data, slice_point)["metric_value_recognize"]
        assert metric.run(self.data, slice_point)["metric_value_spectrig"]


if __name__ == "__main__":
    unittest.main()
