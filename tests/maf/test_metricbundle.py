import glob
import os
import shutil
import sqlite3
import tempfile
import unittest
import warnings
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
import rubin_sim.maf.plots as plots
import rubin_sim.maf.slicers as slicers
import rubin_sim.maf.stackers as stackers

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

    def make_bundle(self, constraint=None, **kwargs):
        return metric_bundles.MetricBundle(
            metrics.CountMetric(col="value"), slicers.UniSlicer(), constraint, **kwargs
        )

    def test_constraint_execution_and_persistence(self):
        """Legacy inputs and pandas selections survive execution and readback.

        Select visits, sum their values, save the bundle and summary, then
        reopen both outputs. Expected values are independent of either query
        engine. Source-format dispatch is covered by the visit-loader tests.
        """
        visits = pd.DataFrame(
            {"value": [2, 5, 11, 17, 23], "night": [0, 1, 2, 3, 4], "band": ["r", "g", "r", "r", "g"]}
        )
        database = os.path.join(self.out_dir, "visits.db")
        with sqlite3.connect(database) as connection:
            visits.to_sql("observations", connection, index=False)
        # Specify expected rows and sums independently of the query engines.
        cases = [
            ("sql", None, [2, 5, 11, 17, 23], 58),
            ("sql", "", [2, 5, 11, 17, 23], 58),
            ("sql", "band = 'r' AND night < 3", [2, 11], 13),
            ("repr1", constraints.PandasConstraint("band == 'r' and night in [0, 2]"), [2, 11], 13),
            ("repr1", constraints.BandConstraint("r"), [2, 11, 17], 30),
        ]
        for i, (mode, constraint, expected_rows, expected_sum) in enumerate(cases):
            with self.subTest(constraint=repr(constraint)):
                out_dir = os.path.join(self.out_dir, f"selection_{i}")
                os.mkdir(out_dir)
                with patch.object(constraints, "CONSTRAINT_FORMAT", mode):
                    results = db.ResultsDb(out_dir=out_dir)
                    self.addCleanup(results.close)
                    self.addCleanup(results.Session.kw["bind"].dispose)
                    bundle = metric_bundles.MetricBundle(
                        metrics.SumMetric(col="value"),
                        slicers.UniSlicer(),
                        constraint,
                        stacker_list=[],
                        summary_metrics=[metrics.MeanMetric()],
                        run_name="selection_run",
                    )
                    group = metric_bundles.MetricBundleGroup(
                        {0: bundle}, database, out_dir=out_dir, results_db=results
                    )
                    group.run_all()
                    group.write_all()
                    self.assertTrue(group.has_run[0])
                    np.testing.assert_array_equal(group.sim_data["value"], expected_rows)
                    self.assertEqual(group.sim_data.dtype.names, ("value",))
                    np.testing.assert_array_equal(bundle.metric_values.data, [expected_sum])
                    self.assertFalse(np.ma.getmaskarray(bundle.metric_values).any())
                    self.assertEqual(list(bundle.summary_values.values()), [expected_sum])
                    info = results.get_metric_info()
                    self.assertEqual(len(info), 1)
                    text = bundle.constraint.expression if mode == "sql" else repr(bundle.constraint)
                    self.assertEqual(info["sql_constraint"][0], text)
                    filename = os.path.join(out_dir, info["metric_datafile"][0])
                    with np.load(filename, allow_pickle=True) as saved:
                        self.assertEqual(saved["header"][()]["constraint"], text)
                    restored = metric_bundles.MetricBundle.load(filename)
                    self.assertEqual(restored.constraint, bundle.constraint)
                    np.testing.assert_array_equal(restored.metric_values.data, [expected_sum])
                    self.assertFalse(np.ma.getmaskarray(restored.metric_values).any())
                    self.assertEqual(restored.summary_values, bundle.summary_values)
                    # Check durable storage and decoding after reopening.
                    results.close()
                    reopened = db.ResultsDb(out_dir=out_dir)
                    self.addCleanup(reopened.close)
                    self.addCleanup(reopened.Session.kw["bind"].dispose)
                    stored = reopened.get_metric_info()["sql_constraint"][0]
                    self.assertEqual(reopened.to_constraint(stored), bundle.constraint)
                    np.testing.assert_array_equal(
                        reopened.get_summary_stats()["summary_value"], [expected_sum]
                    )

    def test_constraint_ownership_and_labels(self):
        """Normalize legacy inputs and preserve supplied objects and labels."""
        for value in (
            None,
            "",
            constraints.Constraint(),
            constraints.SQLConstraint(None),
            constraints.SQLConstraint(""),
            constraints.PandasConstraint(None),
            constraints.PandasConstraint(""),
        ):
            with self.subTest(value=repr(value)), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                bundle = self.make_bundle(value)
                self.assertEqual(bundle.info_label, "")
                self.assertNotIn("subset", bundle.display_dict["caption"])
                self.assertEqual(caught, [])
                if isinstance(value, constraints.Constraint):
                    self.assertIs(bundle.constraint, value)
                else:
                    self.assertEqual(bundle.constraint, constraints.Constraint())
        bundle = self.make_bundle('filter = "r"')
        self.assertEqual(bundle.constraint, constraints.SQLConstraint('filter = "r"'))
        self.assertEqual(bundle.info_label, "r")
        value = constraints.BandConstraint("g")
        bundle = self.make_bundle(value)
        self.assertEqual(bundle.info_label, "g")
        self.assertIn(str(value), bundle.display_dict["caption"])
        self.assertEqual(self.make_bundle(value, info_label="explicit").info_label, "explicit")
        bundle._reset_metric_bundle()
        self.assertEqual(bundle.constraint, constraints.Constraint())

    def test_group_selectors(self):
        """Preserve typed selectors and bypass loading for supplied data."""
        values = [
            None,
            "",
            'band = "r"',
            constraints.SQLConstraint(None),
            constraints.SQLConstraint(""),
            constraints.PandasConstraint("value > 0"),
        ]
        bundles = {i: self.make_bundle(value) for i, value in enumerate(values)}
        group = metric_bundles.MetricBundleGroup(bundles, None, out_dir=self.out_dir)
        self.assertEqual(len(group.constraints), 5)
        for selector, keys in [
            (None, {0, 1}),
            ("", {0, 1}),
            ('band = "r"', {2}),
            (constraints.SQLConstraint(None), {3}),
            (constraints.SQLConstraint(""), {4}),
            (values[5], {5}),
        ]:
            with self.subTest(selector=repr(selector)):
                group.set_current(selector)
                self.assertEqual(set(group.current_bundle_dict), keys)
        with (
            patch.object(group, "_run_compatible"),
            patch.object(group, "reduce_current"),
            patch.object(group, "summary_current"),
            patch.object(group, "get_data") as get_data,
        ):
            supplied = np.array([(1,)], dtype=[("value", int)])
            group.run_current(values[5], sim_data=supplied)
            get_data.assert_not_called()
            self.assertIs(group.sim_data, supplied)
            self.assertTrue(group.has_run[5])

    def test_textual_header_round_trips(self):
        """Preserve header expressions and, in repr1, concrete types."""
        values = [
            constraints.Constraint(),
            constraints.SQLConstraint(None),
            constraints.SQLConstraint(""),
            constraints.PandasConstraint(None),
            constraints.PandasConstraint(""),
            constraints.SQLConstraint('band = "r"'),
            constraints.PandasConstraint('value == "a\\\\b\\"c"'),
            constraints.BandConstraint("g"),
        ]
        for mode in ("sql", "repr1"):
            with patch.object(constraints, "CONSTRAINT_FORMAT", mode):
                for i, value in enumerate(values):
                    with self.subTest(mode=mode, value=repr(value)):
                        bundle = self.make_bundle(value, file_root=f"{mode}_{i}")
                        bundle.slicer.setup_slicer(np.array([(1,)], dtype=[("value", int)]))
                        bundle.metric_values = np.ma.array([1.0], mask=[False])
                        bundle.write(out_dir=self.out_dir)
                        filename = os.path.join(self.out_dir, bundle.file_root + ".npz")
                        with np.load(filename, allow_pickle=True) as saved:
                            text = saved["header"][()]["constraint"]
                        self.assertIsInstance(text, str)
                        self.assertEqual(text, value.expression if mode == "sql" else repr(value))
                        restored = metric_bundles.MetricBundle.load(filename)
                        expected = (
                            value
                            if mode == "repr1"
                            else (
                                constraints.SQLConstraint(value.expression)
                                if value.constrained
                                else constraints.Constraint()
                            )
                        )
                        self.assertEqual(restored.constraint, expected)
                        np.testing.assert_array_equal(restored.metric_values, bundle.metric_values)

    def test_header_settings_and_legacy_fallback(self):
        """Use current I/O settings independently of an open database."""
        bundle = self.make_bundle(constraints.PandasConstraint("value > 0"), file_root="settings")
        bundle.slicer.setup_slicer(np.array([(1,)], dtype=[("value", int)]))
        bundle.metric_values = np.ma.array([1.0], mask=[False])
        with patch.object(constraints, "CONSTRAINT_FORMAT", "sql"):
            results = db.ResultsDb(out_dir=self.out_dir)
            bundle.write(out_dir=self.out_dir)
        filename = os.path.join(self.out_dir, "settings.npz")
        with patch.object(constraints, "CONSTRAINT_FORMAT", "repr1"):
            with self.assertRaises((SyntaxError, ValueError)):
                metric_bundles.MetricBundle.load(filename)
            bundle.write(out_dir=self.out_dir, results_db=results)
            restored = metric_bundles.MetricBundle.load(filename)
            self.assertEqual(restored.constraint, bundle.constraint)
            self.assertEqual(results.constraint_format, "sql")
            self.assertEqual(results.get_metric_info()["sql_constraint"][0], "value > 0")
        with patch.object(constraints, "CONSTRAINT_FORMAT", "sql"):
            bundle.write(out_dir=self.out_dir)
            self.assertIsInstance(
                metric_bundles.MetricBundle.load(filename).constraint, constraints.SQLConstraint
            )
            for value in (None, "", "value > 0"):
                header = {"metric_name": "Count", "sim_data_name": "run", "sqlconstraint": value}
                with patch.object(
                    slicers.BaseSlicer,
                    "read_data",
                    return_value=(bundle.metric_values, bundle.slicer, header),
                ):
                    restored = metric_bundles.MetricBundle.load(filename)
                expected = constraints.Constraint() if not value else constraints.SQLConstraint(value)
                self.assertEqual(restored.constraint, expected)
            group = metric_bundles.MetricBundleGroup({0: bundle}, None, out_dir=self.out_dir)
            original = bundle.constraint
            group.read_all()
            self.assertIs(bundle.constraint, original)

    def test_plot_constraint_text_and_colors(self):
        """Retain plot captions and band colors for typed constraints."""
        bundles = [
            self.make_bundle(constraints.SQLConstraint('filter = "r"')),
            self.make_bundle(constraints.PandasConstraint('filter == "g"')),
        ]
        handler = plots.PlotHandler(savefig=False)
        handler.set_metric_bundles(bundles)
        self.assertEqual(set(handler.constraints.split("; ")), {str(b.constraint) for b in bundles})
        self.assertEqual(
            handler._build_colors(),
            [
                handler.filtercolors["r"] if b is bundles[0] else handler.filtercolors["g"]
                for b in handler.m_bundles
            ],
        )
        empty = self.make_bundle(constraints.PandasConstraint(""))
        handler.set_metric_bundles([empty])
        self.assertEqual(handler.constraints, "")
        self.assertEqual(handler._build_colors(), ["b"])
        # Retain empty text in the aggregation, as for legacy strings.
        handler.m_bundles = [empty, bundles[0]]
        handler._combine_constraints()
        self.assertEqual(set(handler.constraints.split("; ")), {"", str(bundles[0].constraint)})

    def tearDown(self):
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)


if __name__ == "__main__":
    unittest.main()
