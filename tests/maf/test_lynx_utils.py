import os
import tempfile
import unittest

import numpy as np
import pandas as pd

try:
    import lightcurvelynx
except ImportError:
    lightcurvelynx = None

from rubin_sim.maf.metric_bundles.metric_bundle import MetricBundle
from rubin_sim.maf.metric_bundles.metric_bundle_group import MetricBundleGroup
from rubin_sim.maf.metrics.base_lynx_metrics import LynxObsCountMetric
from rubin_sim.maf.slicers.lynx_slicer import LynxResultsSlicer, LynxSamplerSlicer


def _create_basic_opssim_data(num_points):
    """Create a data set that has all the rows we need for simulation."""
    band_choices = ["u", "g", "r"]
    data = {
        "observationStartMJD": np.arange(60000, 60000 + num_points).tolist(),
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


def _create_basic_lc_data(num_samples):
    """Create a basic light curve data set."""
    lc_data = {
        "mjd": np.arange(num_samples).tolist(),
        "flux": np.full(num_samples, 1010.0).tolist(),
        "fluxerr": np.full(num_samples, 10.0).tolist(),
        "flux_perfect": np.full(num_samples, 1000.0).tolist(),
    }
    return lc_data


def _create_lightcurve_frame(num_samples=3):
    """A tiny light curve DataFrame with the columns _write_part expects."""
    return pd.DataFrame(
        {
            "mjd": [60000.0 + i for i in range(num_samples)],
            "filter": ["g"] * num_samples,
            "flux": [1000.0 + i for i in range(num_samples)],
            "fluxerr": [1.0] * num_samples,
            "flux_perfect": [1000.0 + i for i in range(num_samples)],
            "survey_idx": [0] * num_samples,
            "obs_idx": list(range(num_samples)),
            "is_saturated": [False] * num_samples,
        }
    )


def _create_slice_point(sid):
    """_write_part needs sid, ra, and dec in the slice point."""
    return {"sid": sid, "ra": 200.5, "dec": -10.0}


class TestLynxResults(unittest.TestCase):
    """Test cases for slicers and metrics that read LightCurveLynx results."""

    def test_metric_eval(self):
        """Test a metric that uses LightCurveLynx results."""
        # Create a slice point with the model and a single sampled state.
        slice_point = {"sid": 0}
        data_slice = [[_create_basic_lc_data(num_samples=15)]]

        # The count should match the number of observations in the data slice.
        metric = LynxObsCountMetric(from_results=True)
        assert metric.run(data_slice, slice_point) == 15

    @unittest.skipIf(lightcurvelynx is None, "lightcurvelynx not installed")
    def test_lynx_results_end_to_end(self):
        """Do an end-to-end test of using precomputed results."""
        from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
        from lightcurvelynx.models.basic_models import SinWaveModel
        from lightcurvelynx.obstable.opsim import OpSim
        from lightcurvelynx.simulate import simulate_lightcurves
        from lightcurvelynx.survey_info import SurveyInfo

        # Create a test model for the simulation.
        model = SinWaveModel(
            brightness=2000.0,
            amplitude=200.0,
            frequency=NumpyRandomFunc("uniform", low=0.01, high=0.1),
            t0=NumpyRandomFunc("uniform", low=0.0, high=10.0),
            ra=NumpyRandomFunc("normal", loc=200.5, scale=0.01),
            dec=NumpyRandomFunc("normal", loc=-50.0, scale=0.01),
            node_label="sin_wave_model",
        )

        # Create a basic data set with everything we need to run a simulation.
        ops_data = _create_basic_opssim_data(num_points=10)
        opsim = OpSim(ops_data)

        # Simulate light curves using the specified model and survey
        # information.
        lightcurves = simulate_lightcurves(
            model,  # The model to simulate (including effects).
            10,  # The number of light curves to simulate.
            SurveyInfo(opsim),  # The survey information.
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            # Save the resuts to a temporary file.
            fname = os.path.join(tmpdir, "test_results.parquet")
            lightcurves.to_parquet(fname)

            # Create the metric bundle and the metric bundle group
            bundle = MetricBundle(
                metric=LynxObsCountMetric(from_results=True),
                slicer=LynxResultsSlicer(),
                constraint="",
            )
            bundle_group = MetricBundleGroup([bundle], fname, out_dir=tmpdir)

            # Run the metric bundle group
            bundle_group.run_all()

            # Check that the metric bundle has metric values.
            assert len(bundle.metric_values) == 10
            assert np.all(bundle.metric_values >= 0)


@unittest.skipIf(lightcurvelynx is None, "lightcurvelynx not installed")
class TestLynxSampler(unittest.TestCase):
    """Tests for slicers and metrics that dynamically call LightCurveLynx."""

    def setUp(self):
        from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
        from lightcurvelynx.models.basic_models import SinWaveModel

        # Create a basic data set with everything we need to run a simulation.
        self.data = _create_basic_opssim_data(num_points=10)

        # Create a basic LightCurveLynx model for simulation.
        self.model = SinWaveModel(
            brightness=2000.0,
            amplitude=200.0,
            frequency=NumpyRandomFunc("uniform", low=0.01, high=0.1),
            t0=np.min(self.data["observationStartMJD"]) + 2.0,
            ra=NumpyRandomFunc("normal", loc=200.5, scale=0.01),
            dec=NumpyRandomFunc("normal", loc=-50.0, scale=0.01),
            node_label="sin_wave_model",
        )

    def test_iteration_on_states(self):
        """Test iteration goes through the samples given states."""
        states = self.model.sample_parameters(num_samples=20)

        # Set up a data set and the slicer.
        slicer = LynxSamplerSlicer(samples=states, model=self.model)
        slicer.setup_slicer(self.data)

        # Check that we get the pointer to the same model and
        # the correct state at each sample.
        for idx, sample in enumerate(slicer):
            assert sample["slice_point"]["lynx_model"] is self.model

            given_state_i = states.extract_single_sample(idx)
            iter_state_i = sample["slice_point"]["lynx_params"]
            assert given_state_i == iter_state_i

    def test_iteration_on_num_samples(self):
        """Test iteration goes through the samples given number."""
        from lightcurvelynx.graph_state import GraphState

        # Set up a data set and the slicer.
        slicer = LynxSamplerSlicer(samples=15, model=self.model)
        slicer.setup_slicer(self.data)

        # Check that we get the expected number of samples.
        assert len(list(slicer)) == 15
        for sample in slicer:
            assert sample["slice_point"]["lynx_model"] is self.model
            assert isinstance(sample["slice_point"]["lynx_params"], GraphState)

    def test_metric_eval(self):
        """Test a metric that uses LightCurveLynx sampling."""
        # Create a slice point with the model and a single sampled state.
        slice_point = {
            "sid": 0,
            "lynx_model": self.model,
            "lynx_params": self.model.sample_parameters(num_samples=1),
        }

        # The count should match the number of times we observe this point in
        # the fake OpSim.
        metric = LynxObsCountMetric(from_results=False)
        assert metric.run(self.data, slice_point) == 10

    def test_metric_eval_window(self):
        """Test a metric that uses LightCurveLynx evaluation with a
        time window in simulation (to ensure we can pass it along)."""
        # Create a slice point with the model and a single sampled state.
        slice_point = {
            "sid": 0,
            "lynx_model": self.model,
            "lynx_params": self.model.sample_parameters(num_samples=1),
        }

        # The count should match the number of times we observe this point in
        # the fake OpSim when the window of [t0-1.0, t0+1.0] is applied.
        metric = LynxObsCountMetric(
            from_results=False,
            obs_time_window_offset=(-1.0, 1.0),
        )
        assert metric.run(self.data, slice_point) == 3

    def test_save_params_and_combine(self):
        """Simulate a few objects, save each one, and combine the results."""
        num_samples = 3
        states = self.model.sample_parameters(num_samples=num_samples)

        with tempfile.TemporaryDirectory() as tmpdir:
            metric = LynxObsCountMetric(from_results=False, save_params=True, save_dir=tmpdir)
            for sid in range(num_samples):
                slice_point = {
                    "sid": sid,
                    "ra": 200.5,
                    "dec": -10.0,
                    "lynx_model": self.model,
                    "lynx_params": states.extract_single_sample(sid),
                }
                lc = metric.get_lightcurve(self.data, slice_point)
                params = metric.get_lynx_params(self.data, slice_point)
                metric._write_part(slice_point, lc, params, {"recognize": True})

            results = metric.combine_results()
            assert len(results) == num_samples
            assert np.all(results["nobs"] == 10)


@unittest.skipIf(lightcurvelynx is None, "lightcurvelynx not installed")
class TestRunLightCurveLynx(unittest.TestCase):
    """Tests the utility for running LightCurveLynx simulations."""

    def test_run_lightcurvelynx(self):
        """Test that we can call the LightCurveLynx simulation utility."""
        from nested_pandas import NestedFrame  # Included with LightCurveLynx

        from rubin_sim.maf.run_lightcurvelynx import run_lightcurvelynx

        # Create a basic light curve data set for simulation.
        num_objects = 5
        obs_per_obj = 4
        num_obs = num_objects * obs_per_obj
        lightcurve_column_data = {
            "mjd": [59000 + i for i in range(num_obs)],
            "flux": [1000 + i for i in range(num_obs)],
            "fluxerr": [10 + i for i in range(num_obs)],
        }
        lightcurve_frame = pd.DataFrame(
            lightcurve_column_data,
            index=np.repeat(range(num_objects), obs_per_obj).tolist(),
        )

        obj_id_list = list(range(num_objects))
        results_df = NestedFrame({"obj_id": obj_id_list}, index=obj_id_list)
        results_df = results_df.join_nested(lightcurve_frame, "lightcurve")

        with tempfile.TemporaryDirectory() as tmpdir:
            # Save the resuts to a temporary file.
            fname = os.path.join(tmpdir, "test_results.parquet")
            results_df.to_parquet(fname)

            # Run the LightCurveLynx simulation utility on the saved results.
            run_lightcurvelynx(fname, tmpdir)


class TestGetLynxParams(unittest.TestCase):
    """Tests for BaseLynxMetric.get_lynx_params."""

    def test_returns_params(self):
        metric = LynxObsCountMetric(from_results=False)
        params = {"source.brightness": 2000.0}
        assert metric.get_lynx_params(None, {"lynx_params": params}) == params

    def test_missing_params_returns_none(self):
        metric = LynxObsCountMetric(from_results=False)
        assert metric.get_lynx_params(None, {"sid": 0}) is None


@unittest.skipIf(lightcurvelynx is None, "lightcurvelynx not installed")
class TestSavingResults(unittest.TestCase):
    """Tests for _write_part and combine_results."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.save_dir = self._tmp.name
        self.addCleanup(self._tmp.cleanup)
        self.metric = LynxObsCountMetric(from_results=False, save_params=True, save_dir=self.save_dir)

    def _write(self, sid, lc="default", params=None):
        if lc == "default":
            lc = _create_lightcurve_frame()
        if params is None:
            params = {"source.brightness": 2000.0, "source.amplitude": 100.0}
        outcomes = {"recognize": True, "spectrig": False}
        self.metric._write_part(_create_slice_point(sid), lc, params, outcomes)

    def _part_path(self, sid):
        return os.path.join(self.metric.parts_dir, f"part_{sid:07d}.parquet")

    def test_write_part(self):
        from nested_pandas import read_parquet

        self._write(3)
        assert os.path.exists(self._part_path(3))

        row = read_parquet(self._part_path(3)).iloc[0]
        assert row["sid"] == 3
        assert row["nobs"] == 3
        assert row["recognize"]
        assert not row["spectrig"]
        # "." in parameter names becomes "_".
        assert row["param_source_brightness"] == 2000.0
        assert len(row["lightcurve"]) == 3

    def test_write_part_skips_sampler_params(self):
        from nested_pandas import read_parquet

        params = {"source.brightness": 2000.0, "ra_dec_sampler_ra": 200.5}
        self._write(0, params=params)
        part = read_parquet(self._part_path(0))
        assert "param_source_brightness" in part.columns
        assert "param_ra_dec_sampler_ra" not in part.columns

    def test_write_part_no_lightcurve(self):
        """Objects with no observations are still saved with nobs = 0."""
        from nested_pandas import read_parquet

        self._write(1, lc=None)
        row = read_parquet(self._part_path(1)).iloc[0]
        assert row["nobs"] == 0
        assert len(row["lightcurve"]) == 0

    def test_combine_results(self):
        for sid in [0, 1, 2]:
            self._write(sid)

        results = self.metric.combine_results(filename="combined.parquet")
        assert len(results) == 3
        assert sorted(results["sid"].tolist()) == [0, 1, 2]
        # The combined file goes in save_dir, not the run subfolder.
        assert os.path.exists(os.path.join(self.save_dir, "combined.parquet"))

    def test_combine_results_no_parts(self):
        with self.assertRaises(RuntimeError):
            self.metric.combine_results()

    def test_combine_results_requires_save_params(self):
        metric = LynxObsCountMetric(from_results=False)
        with self.assertRaises(RuntimeError):
            metric.combine_results()
