import glob
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from rubin_scheduler.data import get_data_dir
from rubin_scheduler.utils.code_utilities import sims_clean_up

import rubin_sim.maf.constraints as constraints
import rubin_sim.maf.db as db
import rubin_sim.maf.maps as maps
import rubin_sim.maf.metric_bundles as metric_bundles
import rubin_sim.maf.metrics as metrics
import rubin_sim.maf.slicers as slicers
import rubin_sim.maf.stackers as stackers
from rubin_sim.maf.constraints import PandasConstraint, SQLConstraint

TEST_DB = "example_v3.4_0yrs.db"


class TestMetricBundle(unittest.TestCase):
    @classmethod
    def tearDown_class(cls):
        sims_clean_up()

    def setUp(self):
        self.out_dir = tempfile.mkdtemp(prefix="TMB")

    def test_out(self):
        """
        Check that the metric bundle can generate the expected output
        """
        nside = 8
        slicer = slicers.HealpixSlicer(nside=nside)
        metric = metrics.MeanMetric(col="airmass")
        sql = "filter='r'"
        stacker1 = stackers.HourAngleStacker()
        stacker2 = stackers.GalacticStacker()
        map = maps.GalCoordsMap()

        metric_b = metric_bundles.MetricBundle(
            metric, slicer, sql, stacker_list=[stacker1, stacker2], maps_list=[map]
        )
        database = os.path.join(get_data_dir(), "tests", TEST_DB)

        results_db = db.ResultsDb(out_dir=self.out_dir)

        bgroup = metric_bundles.MetricBundleGroup(
            {0: metric_b}, database, out_dir=self.out_dir, results_db=results_db
        )
        bgroup.run_all()
        bgroup.plot_all()
        bgroup.write_all()

        out_thumbs = glob.glob(os.path.join(self.out_dir, "thumb*"))
        out_npz = glob.glob(os.path.join(self.out_dir, "*.npz"))
        out_pdf = glob.glob(os.path.join(self.out_dir, "*.pdf"))

        # By default, make 2 plots for healpix
        assert len(out_thumbs) == 2
        assert len(out_pdf) == 2
        assert len(out_npz) == 1

    def test_pandas_constraint(self):
        """
        Check that a pandas constraint gives the same results as the
        equivalent SQL constraint, and that the "repr1" format preserves
        the constraint type in saved bundles and the results database.
        """
        database = os.path.join(get_data_dir(), "tests", TEST_DB)
        sql = "filter='r'"
        pandas_constraint = PandasConstraint("filter == 'r'")
        with patch.object(constraints, "CONSTRAINT_FORMAT", "repr1"):
            results_db = db.ResultsDb(out_dir=self.out_dir)
            bundles = []
            for constraint in (sql, pandas_constraint):
                bundle = metric_bundles.MetricBundle(
                    metrics.MeanMetric(col="airmass"), slicers.HealpixSlicer(nside=8), constraint
                )
                bgroup = metric_bundles.MetricBundleGroup(
                    {0: bundle}, database, out_dir=self.out_dir, results_db=results_db
                )
                bgroup.run_all()
                bgroup.write_all()
                bundles.append(bundle)
            sql_bundle, pandas_bundle = bundles
            np.testing.assert_array_equal(pandas_bundle.metric_values, sql_bundle.metric_values)

            restored = metric_bundles.MetricBundle.load(
                os.path.join(self.out_dir, pandas_bundle.file_root + ".npz")
            )
            assert restored.constraint == pandas_constraint
            stored = results_db.get_metric_info()["sql_constraint"]
            assert {results_db.to_constraint(s) for s in stored} == {SQLConstraint(sql), pandas_constraint}
        results_db.close()

    def test_mo_metric_bundle_pandas_constraint(self):
        """
        Check that moving object bundles still interpret string
        constraints as pandas queries.
        """
        slicer = slicers.MoObjSlicer()
        slicer.orbit_file = "orbits.txt"
        slicer.obs_file = "obs.txt"
        slicer.slice_points = {"H": np.array([20.0])}
        slicer.all_obs = pd.DataFrame({"night": [1, 2, 3]})
        bundle = metric_bundles.MoMetricBundle(metrics.BaseMoMetric(), slicer, "night >= 2")
        assert bundle.constraint == PandasConstraint("night >= 2")
        group = metric_bundles.MoMetricBundleGroup({0: bundle}, out_dir=self.out_dir, verbose=False)
        with patch.object(group, "_run_compatible"):
            group.run_constraint("night >= 2")
        assert slicer.obs["night"].tolist() == [2, 3]

    def tearDown(self):
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)


if __name__ == "__main__":
    unittest.main()
