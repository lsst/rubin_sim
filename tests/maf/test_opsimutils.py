import os
import sqlite3
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from numpy.lib import recfunctions
from rubin_scheduler.data import get_data_dir

import rubin_sim.maf.metric_bundles as metric_bundles
import rubin_sim.maf.metrics as metrics
import rubin_sim.maf.slicers as slicers
import rubin_sim.maf.utils.opsim_utils as opsimUtils
from rubin_sim.maf.constraints import BandConstraint, Constraint, PandasConstraint, SQLConstraint
from rubin_sim.sim_archive.util import opsimdb_to_hdf5

TEST_DB = "example_v3.4_0yrs.db"


class TestOpsimUtils(unittest.TestCase):
    def test_scale_benchmarks(self):
        """Test scaling the design and stretch benchmarks for the
        length of the run.
        """
        # First test that method returns expected dictionaries.
        for i in ("design", "stretch"):
            benchmark = opsimUtils.scale_benchmarks(10.0, i)
            self.assertIsInstance(benchmark, dict)
            expectedkeys = (
                "Area",
                "nvisitsTotal",
                "nvisits",
                "seeing",
                "skybrightness",
                "singleVisitDepth",
            )
            expectedfilters = ("u", "g", "r", "i", "z", "y")
            for k in expectedkeys:
                self.assertIn(k, benchmark)
            expecteddictkeys = (
                "nvisits",
                "seeing",
                "skybrightness",
                "singleVisitDepth",
            )
            for k in expecteddictkeys:
                for f in expectedfilters:
                    self.assertIn(f, benchmark[k])

    def test_calc_coadded_depth(self):
        """Test the expected coadded depth calculation."""
        benchmark = opsimUtils.scale_benchmarks(10, "design")
        coadd = opsimUtils.calc_coadded_depth(benchmark["nvisits"], benchmark["singleVisitDepth"])
        for f in coadd:
            self.assertLess(coadd[f], 1000)
        singlevisits = {"u": 1, "g": 1, "r": 1, "i": 1, "z": 1, "y": 1}
        coadd = opsimUtils.calc_coadded_depth(singlevisits, benchmark["singleVisitDepth"])
        for f in coadd:
            self.assertAlmostEqual(coadd[f], benchmark["singleVisitDepth"][f])

    def test_get_sim_data(self):
        """Test that we can get simulation data"""
        database_file = os.path.join(get_data_dir(), "tests", TEST_DB)
        dbcols = ["fieldRA", "fieldDec", "scheduler_note"]
        sql = "night < 10"
        full_sql = "SELECT fieldRA, fieldDec, scheduler_note FROM observations where night < 10;"
        # Check that we get data the usual way
        data = opsimUtils.get_sim_data(database_file, sql, dbcols)
        assert np.size(data) > 0

        # Check that we can pass a connection object
        con = sqlite3.connect(database_file)
        data = opsimUtils.get_sim_data(con, sql, dbcols)
        con.close()
        assert np.size(data) > 0

        # Check that kwarg overrides sqlconstraint and dbcols
        data = opsimUtils.get_sim_data(database_file, "blah blah", ["nocol"], full_sql_query=full_sql)
        assert np.size(data) > 0

        # Check that bad file raises an error
        with self.assertRaises(FileNotFoundError):
            opsimUtils.get_sim_data("not_a_file.db", sql, ["nocol"])

    def test_get_sim_data_hdf5(self):
        """Test that we can get simulation data from HDF5 files."""
        database_file = os.path.join(get_data_dir(), "tests", TEST_DB)

        # Create HDF5 file from database
        with TemporaryDirectory() as tmpdir:
            hdf5_file = os.path.join(tmpdir, "test_visits.h5")
            opsimdb_to_hdf5(database_file, hdf5_file)

            # Test basic HDF5 reading without constraints
            data = opsimUtils.get_sim_data(hdf5_file)
            assert np.size(data) > 0
            # Check that we got reasonable columns
            assert "observationId" in data.dtype.names

            # Test HDF5 with sqlconstraint
            data_filtered = opsimUtils.get_sim_data(hdf5_file, sqlconstraint="observationId < 10")
            assert np.size(data_filtered) > 0
            # Verify all rows satisfy the constraint
            assert np.all(data_filtered["observationId"] < 10)

            # Test HDF5 with full_sql_query
            full_sql = "SELECT observationId, fieldRA FROM observations WHERE observationId < 5;"
            data_query = opsimUtils.get_sim_data(hdf5_file, full_sql_query=full_sql)
            assert np.size(data_query) > 0
            assert "observationId" in data_query.dtype.names
            assert "fieldRA" in data_query.dtype.names
            assert np.all(data_query["observationId"] < 5)

            # Verify HDF5 results match SQLite results
            data_sqlite = opsimUtils.get_sim_data(database_file, sqlconstraint="observationId < 10")

            data_hdf5 = opsimUtils.get_sim_data(hdf5_file, sqlconstraint="observationId < 10")
            assert np.allclose(data_sqlite["fieldRA"], data_hdf5["fieldRA"])

    def test_save_visits_as_parquet_dataframe(self):
        """Test that a DataFrame round-trips through save_visits_as_parquet."""
        database_file = os.path.join(get_data_dir(), "tests", TEST_DB)
        original = opsimUtils.get_sim_data(database_file, return_class=pd.DataFrame)

        with TemporaryDirectory() as tmpdir:
            parquet_file = os.path.join(tmpdir, "visits.parquet")
            opsimUtils.save_visits_as_parquet(original, parquet_file)

            assert os.path.isfile(parquet_file)
            reloaded = pd.read_parquet(parquet_file)

            # Same number of rows
            assert len(reloaded) == len(original)

            # Numeric columns should survive the round-trip
            for col in ("fieldRA", "fieldDec", "observationStartMJD", "night"):
                assert col in reloaded.columns
                np.testing.assert_array_almost_equal(reloaded[col].values, original[col].values, decimal=10)

    def test_save_visits_as_parquet_recarray(self):
        """Test that a numpy recarray round-trips through
        save_visits_as_parquet."""
        database_file = os.path.join(get_data_dir(), "tests", TEST_DB)
        original_rec = opsimUtils.get_sim_data(database_file, return_class=np.recarray)

        with TemporaryDirectory() as tmpdir:
            parquet_file = os.path.join(tmpdir, "visits_rec.parquet")
            opsimUtils.save_visits_as_parquet(original_rec, parquet_file)

            assert os.path.isfile(parquet_file)
            reloaded = pd.read_parquet(parquet_file)

            assert len(reloaded) == len(original_rec)
            np.testing.assert_array_almost_equal(
                reloaded["fieldRA"].values, original_rec["fieldRA"], decimal=10
            )

    def test_save_visits_as_parquet_all_nan_object_column(self):
        """Test that object columns that are entirely NaN are cast to
        float64."""
        df = pd.DataFrame(
            {
                "fieldRA": [1.0, 2.0, 3.0],
                "all_nan_col": pd.array([None, None, None], dtype=object),
            }
        )

        with TemporaryDirectory() as tmpdir:
            parquet_file = os.path.join(tmpdir, "visits_nan.parquet")
            # Should not raise even though the column has no valid type info.
            opsimUtils.save_visits_as_parquet(df, parquet_file)

            reloaded = pd.read_parquet(parquet_file)
            assert "all_nan_col" in reloaded.columns
            # All values should be NaN in the reloaded data.
            assert reloaded["all_nan_col"].isna().all()

    def test_save_visits_as_parquet_string_nan_filled(self):
        """Test that NaN values in string columns are replaced with empty
        strings."""
        df = pd.DataFrame(
            {
                "fieldRA": [1.0, 2.0, 3.0],
                "note": ["a", None, "c"],
            }
        )

        with TemporaryDirectory() as tmpdir:
            parquet_file = os.path.join(tmpdir, "visits_str.parquet")
            opsimUtils.save_visits_as_parquet(df, parquet_file)

            reloaded = pd.read_parquet(parquet_file)
            assert reloaded["note"].iloc[1] == ""

    def test_get_sim_data_parquet_roundtrip(self):
        """Test that get_sim_data reads a parquet file written by
        save_visits_as_parquet."""
        database_file = os.path.join(get_data_dir(), "tests", TEST_DB)
        original = opsimUtils.get_sim_data(database_file, return_class=pd.DataFrame)

        with TemporaryDirectory() as tmpdir:
            parquet_file = os.path.join(tmpdir, "visits.parquet")
            opsimUtils.save_visits_as_parquet(original, parquet_file)

            # Read back via get_sim_data as a recarray (the default)
            reloaded_rec = opsimUtils.get_sim_data(parquet_file)
            assert isinstance(reloaded_rec, np.recarray)
            assert len(reloaded_rec) == len(original)
            np.testing.assert_array_almost_equal(
                reloaded_rec["fieldRA"], original["fieldRA"].values, decimal=10
            )

            # Read back via get_sim_data as a DataFrame
            reloaded_df = opsimUtils.get_sim_data(parquet_file, return_class=pd.DataFrame)
            assert isinstance(reloaded_df, pd.DataFrame)
            assert len(reloaded_df) == len(original)

    def test_get_sim_data_parquet_with_sqlconstraint(self):
        """Test that get_sim_data applies sqlconstraint when reading
        parquet."""
        database_file = os.path.join(get_data_dir(), "tests", TEST_DB)
        original = opsimUtils.get_sim_data(database_file, return_class=pd.DataFrame)

        with TemporaryDirectory() as tmpdir:
            parquet_file = os.path.join(tmpdir, "visits.parquet")
            opsimUtils.save_visits_as_parquet(original, parquet_file)

            filtered = opsimUtils.get_sim_data(parquet_file, sqlconstraint="night < 5")
            assert isinstance(filtered, np.recarray)
            assert len(filtered) > 0
            assert np.all(filtered["night"] < 5)

    def test_get_visit_data_parquet_roundtrip(self):
        """Test that get_visit_data reads a parquet file as a DataFrame."""
        database_file = os.path.join(get_data_dir(), "tests", TEST_DB)
        original = opsimUtils.get_visit_data(database_file)
        assert isinstance(original, pd.DataFrame)

        with TemporaryDirectory() as tmpdir:
            parquet_file = os.path.join(tmpdir, "visits.parquet")
            opsimUtils.save_visits_as_parquet(original, parquet_file)

            reloaded = opsimUtils.get_visit_data(parquet_file)
            assert isinstance(reloaded, pd.DataFrame)

            # Same number of rows and same set of columns.
            assert len(reloaded) == len(original)
            assert set(reloaded.columns) == set(original.columns)

            # Check every numeric column for exact value preservation.
            numeric_cols = original.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                np.testing.assert_array_almost_equal(
                    reloaded[col].values,
                    original[col].values,
                    decimal=10,
                    err_msg=f"Column '{col}' differs after parquet round-trip",
                )

            # Check string columns: original NaN/None should become ""
            # and non-null values should be preserved unchanged.
            string_cols = original.select_dtypes(include=["object"]).columns
            for col in string_cols:
                mask_null = original[col].isna()
                # Non-null values must be identical.
                np.testing.assert_array_equal(
                    reloaded.loc[~mask_null, col].values,
                    original.loc[~mask_null, col].values,
                    err_msg=f"String column '{col}' differs after round-trip",
                )
                # Where the original was null, the reloaded value is "".
                assert (reloaded.loc[mask_null, col] == "").all(), (
                    f"String column '{col}': expected '' for originally-null" " entries after round-trip"
                )


class TestConstraintLoading(unittest.TestCase):
    def setUp(self):
        self.tmpdir = TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.visits = pd.DataFrame({"visit_id": [1, 2, 3], "night": [0, 1, 2], "band": ["r", "g", "r"]})
        database = os.path.join(self.tmpdir.name, "visits.db")
        connection = sqlite3.connect(database)
        self.addCleanup(connection.close)
        self.visits.to_sql("observations", connection, index=False)
        hdf5 = os.path.join(self.tmpdir.name, "visits.h5")
        self.visits.to_hdf(hdf5, key="observations")
        pd.DataFrame({"limit_night": [2]}).to_hdf(hdf5, key="limits", mode="a")
        parquet = os.path.join(self.tmpdir.name, "visits.parquet")
        self.visits.to_parquet(parquet, index=False)
        self.sources = {"sqlite": database, "connection": connection, "hdf5": hdf5, "parquet": parquet}

    def test_constraints_and_projection(self):
        selections = [
            (None, [1, 2, 3]),
            ("", [1, 2, 3]),
            (Constraint(), [1, 2, 3]),
            (SQLConstraint(None), [1, 2, 3]),
            (SQLConstraint(""), [1, 2, 3]),
            (PandasConstraint(None), [1, 2, 3]),
            (PandasConstraint(""), [1, 2, 3]),
            ("night < 2", [1, 2]),
            (SQLConstraint("night < 2"), [1, 2]),
            (PandasConstraint("night < 2"), [1, 2]),
            (BandConstraint("r"), [1, 3]),
        ]
        for name, source in self.sources.items():
            for constraint, expected in selections:
                with self.subTest(source=name, constraint=repr(constraint)):
                    result = opsimUtils.get_sim_data(source, constraint, ["visit_id"])
                    self.assertIsInstance(result, np.recarray)
                    np.testing.assert_array_equal(result["visit_id"], expected)
                    # Unconstrained HDF5 retains all columns, as before.
                    if name != "hdf5" or (isinstance(constraint, Constraint) and constraint.constrained):
                        self.assertEqual(result.dtype.names, ("visit_id",))
                    result_df = opsimUtils.get_visit_data(source, constraint)
                    self.assertIsInstance(result_df, pd.DataFrame)
                    self.assertEqual(list(result_df.columns), list(self.visits.columns))
                    self.assertEqual(result_df["visit_id"].tolist(), expected)

    def test_dispatch_preserves_instances_and_filters_once(self):
        constraint = PandasConstraint("night < 2")
        with patch.object(
            PandasConstraint, "apply", autospec=True, side_effect=PandasConstraint.apply
        ) as apply:
            result = opsimUtils.get_sim_data(self.sources["sqlite"], constraint, ["visit_id"])
            self.assertEqual(len(result), 2)
            apply.assert_called_once()
            self.assertIs(apply.call_args.args[0], constraint)
            self.assertEqual(list(apply.call_args.args[1].columns), list(self.visits.columns))
        with patch.object(SQLConstraint, "apply", side_effect=AssertionError("SQL already applied")):
            for source in self.sources.values():
                self.assertEqual(len(opsimUtils.get_sim_data(source, SQLConstraint("night < 2"))), 2)
        with patch.object(Constraint, "apply", side_effect=AssertionError("Unconstrained load")):
            self.assertEqual(len(opsimUtils.get_sim_data(self.sources["sqlite"])), 3)

    def test_full_query_precedence_and_hdf5_tables(self):
        query = "SELECT visit_id FROM observations WHERE night = 1"
        with patch.object(PandasConstraint, "apply", side_effect=AssertionError("Full query wins")):
            for source in self.sources.values():
                for constraint in ("invalid SQL", PandasConstraint("missing > 0"), BandConstraint("r")):
                    with self.subTest(source=source, constraint=repr(constraint)):
                        result = opsimUtils.get_sim_data(
                            source, constraint, ["missing"], full_sql_query=query
                        )
                        self.assertEqual(result.dtype.names, ("visit_id",))
                        np.testing.assert_array_equal(result["visit_id"], [2])
        result = opsimUtils.get_sim_data(
            self.sources["hdf5"],
            PandasConstraint("missing > 0"),
            full_sql_query="SELECT visit_id FROM observations, limits WHERE night < limit_night",
        )
        np.testing.assert_array_equal(result["visit_id"], [1, 2])
        result = opsimUtils.get_sim_data(
            self.sources["hdf5"], SQLConstraint("night < (SELECT limit_night FROM limits)"), ["visit_id"]
        )
        np.testing.assert_array_equal(result["visit_id"], [1, 2])

    def test_missing_columns_and_unrelated_errors(self):
        for name, source in self.sources.items():
            for constraint in (None, "night < 2", SQLConstraint("night < 2"), PandasConstraint("night < 2")):
                with self.subTest(source=name, constraint=repr(constraint)):
                    with self.assertRaisesRegex(ValueError, "missing"):
                        opsimUtils.get_sim_data(source, constraint, ["missing"])
            with self.assertRaises(pd.errors.DatabaseError):
                opsimUtils.get_sim_data(source, "night <", ["visit_id"])
            with self.assertRaises(pd.errors.UndefinedVariableError):
                opsimUtils.get_sim_data(source, PandasConstraint("missing > 0"), ["visit_id"])

    def test_empty_results_before_stackers(self):
        for name, source in self.sources.items():
            for constraint in (
                SQLConstraint("night < 0"),
                PandasConstraint("night < 0"),
                BandConstraint("y"),
            ):
                with self.subTest(source=name, constraint=repr(constraint)):
                    stacker = Mock()
                    with self.assertRaises(UserWarning) as error:
                        opsimUtils.get_sim_data(source, constraint, ["visit_id"], stackers=[stacker])
                    self.assertEqual(
                        str(error.exception), f"No data found matching sqlconstraint {constraint}"
                    )
                    stacker.run.assert_not_called()

    def test_projection_before_record_array_stackers(self):
        def run(data):
            self.assertIsInstance(data, np.recarray)
            self.assertEqual(data.dtype.names, ("visit_id",))
            np.testing.assert_array_equal(data["visit_id"], [1, 2])
            return recfunctions.append_fields(data, "generated", data["visit_id"] * 2, usemask=False)

        for source in self.sources.values():
            for return_class in (np.recarray, pd.DataFrame):
                stacker = Mock(run=Mock(side_effect=run))
                result = opsimUtils.get_sim_data(
                    source,
                    PandasConstraint("night < 2"),
                    ["visit_id"],
                    stackers=[stacker],
                    return_class=return_class,
                )
                stacker.run.assert_called_once()
                self.assertIsInstance(result, return_class)
                np.testing.assert_array_equal(result["generated"], [2, 4])

    def test_legacy_group_loading_and_skip(self):
        """Legacy strings load visits and skip unavailable columns."""
        bundle = metric_bundles.MetricBundle(
            metrics.CountMetric(col="visit_id"), slicers.UniSlicer(), "night < 2", stacker_list=[]
        )
        group = metric_bundles.MetricBundleGroup(
            {0: bundle},
            self.sources["sqlite"],
            out_dir=self.tmpdir.name,
            verbose=False,
            save_early=False,
        )
        group.set_current("night < 2")
        group.get_data("night < 2")
        np.testing.assert_array_equal(group.sim_data["visit_id"], [1, 2])
        missing = metric_bundles.MetricBundle(
            metrics.CountMetric(col="missing"), slicers.UniSlicer(), "", stacker_list=[]
        )
        group = metric_bundles.MetricBundleGroup(
            {0: missing},
            self.sources["sqlite"],
            out_dir=self.tmpdir.name,
            verbose=False,
            save_early=False,
        )
        with self.assertWarnsRegex(UserWarning, "columns requested.*not available"):
            group.run_current("")
        self.assertIsNone(group.sim_data)
        self.assertFalse(group.has_run[0])
        self.assertIsNone(missing.metric_values)

    def test_typed_group_skips_failed_loads(self):
        """Failed loads warn and leave metrics uncalculated."""
        # Source-specific failures are covered by the direct loader tests.
        for constraint, column, warning in (
            (SQLConstraint("night < 2"), "missing", "columns requested.*not available"),
            (PandasConstraint("night in [0, 1]"), "missing", "columns requested.*not available"),
            (BandConstraint("r"), "missing", "columns requested.*not available"),
            (SQLConstraint("night < 0"), "visit_id", "No data matching constraint"),
            (PandasConstraint("night < 0"), "visit_id", "No data matching constraint"),
        ):
            with self.subTest(constraint=repr(constraint), column=column):
                bundle = metric_bundles.MetricBundle(
                    metrics.CountMetric(col=column), slicers.UniSlicer(), constraint, stacker_list=[]
                )
                group = metric_bundles.MetricBundleGroup(
                    {0: bundle},
                    self.sources["sqlite"],
                    out_dir=self.tmpdir.name,
                    verbose=False,
                    save_early=False,
                )
                with self.assertWarnsRegex(UserWarning, warning):
                    group.run_all()
                self.assertIsNone(group.sim_data)
                self.assertFalse(group.has_run[0])
                self.assertIsNone(bundle.metric_values)

    def test_group_supplied_data_bypasses_loading(self):
        """Legacy and typed selectors bypass loading for supplied visits."""
        supplied = np.array([(5,)], dtype=[("visit_id", int)]).view(np.recarray)
        for constraint in (
            "",
            SQLConstraint("night < 0"),
            PandasConstraint("night < 0"),
            BandConstraint("r"),
        ):
            with self.subTest(constraint=repr(constraint)):
                bundle = metric_bundles.MetricBundle(
                    metrics.CountMetric(col="visit_id"), slicers.UniSlicer(), constraint, stacker_list=[]
                )
                group = metric_bundles.MetricBundleGroup(
                    {0: bundle},
                    self.sources["sqlite"],
                    out_dir=self.tmpdir.name,
                    verbose=False,
                    save_early=False,
                )
                with patch.object(
                    group, "get_data", side_effect=AssertionError("Supplied data bypasses loading")
                ):
                    group.run_current(constraint, sim_data=supplied)
                self.assertIs(group.sim_data, supplied)
                self.assertTrue(group.has_run[0])
                np.testing.assert_array_equal(bundle.metric_values.compressed(), [1])


if __name__ == "__main__":
    unittest.main()
