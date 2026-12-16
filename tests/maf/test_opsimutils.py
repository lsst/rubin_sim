import os
import sqlite3
import unittest
from contextlib import closing
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
import pandas as pd
from rubin_scheduler.data import get_data_dir

import rubin_sim.maf.utils.opsim_utils as opsimUtils
from rubin_sim.maf.constraints import PandasConstraint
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

    def test_get_sim_data_pandas_constraint(self):
        """Test that a pandas constraint selects the same visits as the
        equivalent SQL constraint from each kind of source, even when the
        queried columns are not among those requested."""
        database_file = os.path.join(get_data_dir(), "tests", TEST_DB)
        dbcols = ["observationId", "fieldRA"]
        expected = opsimUtils.get_sim_data(database_file, "night < 2 and filter = 'r'", dbcols)
        assert np.size(expected) > 0
        constraint = PandasConstraint("night < 2 and filter == 'r'")

        with TemporaryDirectory() as tmpdir, closing(sqlite3.connect(database_file)) as con:
            hdf5_file = opsimdb_to_hdf5(database_file, os.path.join(tmpdir, "visits.h5"))
            parquet_file = os.path.join(tmpdir, "visits.parquet")
            opsimUtils.save_visits_as_parquet(opsimUtils.get_visit_data(database_file), parquet_file)
            for source in (database_file, con, hdf5_file, parquet_file):
                data = opsimUtils.get_sim_data(source, constraint, dbcols)
                assert data.dtype.names == tuple(dbcols)
                np.testing.assert_array_equal(data["observationId"], expected["observationId"])

    def test_get_sim_data_constraint_failures(self):
        """Test the failures that MetricBundleGroup relies on to skip
        metrics: unavailable columns and constraints that select nothing."""
        database_file = os.path.join(get_data_dir(), "tests", TEST_DB)
        for constraint in ("night < 2", PandasConstraint("night < 2")):
            with self.assertRaises(ValueError):
                opsimUtils.get_sim_data(database_file, constraint, ["nocol"])

        # Stackers must not run on empty visits.
        stacker = Mock()
        for constraint in ("night < 0", PandasConstraint("night < 0")):
            with self.assertRaisesRegex(UserWarning, "No data found"):
                opsimUtils.get_sim_data(database_file, constraint, ["night"], stackers=[stacker])
        stacker.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
