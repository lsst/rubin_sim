import os
import shutil
import sqlite3
import tempfile
import unittest
import warnings
from unittest.mock import patch

import numpy as np

import rubin_sim.maf.db as db
from rubin_sim.maf import constraints
from rubin_sim.maf.db import results_db


class TestResultsDb(unittest.TestCase):
    def setUp(self):
        self.out_dir = "Out"
        self.metric_name = "Count ExpMJD"
        self.slicer_name = "OneDSlicer"
        self.run_name = "fakeopsim"
        self.sql_constraint = ""
        self.info_label = "Dithered"
        self.metric_data_file = "testmetricdatafile.npz"
        self.plot_type = "BinnedData"
        self.plot_name = "testmetricplot_BinnedData.png"
        self.summary_stat_name1 = "Mean"
        self.summary_stat_value1 = 20
        self.summary_stat_name2 = "Median"
        self.summary_stat_value2 = 18
        self.summary_stat_name3 = "TableFrac"
        self.summary_stat_value3 = np.empty(10, dtype=[("name", "|S12"), ("value", float)])
        for i in range(10):
            self.summary_stat_value3["name"] = "test%d" % (i)
            self.summary_stat_value3["value"] = i
        self.display_dict = {
            "group": "seeing",
            "subgroup": "all",
            "order": 1,
            "caption": "lalalalal",
        }

    def test_db_creation(self):
        # Test default sqlite file created.
        tempdir = tempfile.mkdtemp(prefix="resDb")
        resultsdb = db.ResultsDb(out_dir=tempdir)
        self.assertTrue(os.path.isfile(os.path.join(tempdir, "resultsDb_sqlite.db")))
        resultsdb.close()
        # Test that get appropriate exception if directory doesn't exist.
        sqlitefilename = os.path.join(self.out_dir + "test", "testDb_sqlite.db")
        self.assertRaises(ValueError, db.ResultsDb, database=sqlitefilename)
        shutil.rmtree(tempdir)

    def test_add_data(self):
        tempdir = tempfile.mkdtemp(prefix="resDb")
        results_db = db.ResultsDb(out_dir=tempdir)
        # Add metric.
        metric_id = results_db.update_metric(
            self.metric_name,
            self.slicer_name,
            self.run_name,
            self.sql_constraint,
            self.info_label,
            self.metric_data_file,
        )
        # Try to re-add metric
        # (should get back same metric id as previous, with no add).
        metric_id2 = results_db.update_metric(
            self.metric_name,
            self.slicer_name,
            self.run_name,
            self.sql_constraint,
            self.info_label,
            self.metric_data_file,
        )
        self.assertEqual(metric_id, metric_id2)
        run1 = results_db.session.query(db.MetricRow).filter_by(metric_id=metric_id).all()
        self.assertEqual(len(run1), 1)
        # Add plot.
        results_db.update_plot(metric_id, self.plot_type, self.plot_name)
        # Add normal summary statistics.
        results_db.update_summary_stat(metric_id, self.summary_stat_name1, self.summary_stat_value1)
        results_db.update_summary_stat(metric_id, self.summary_stat_name2, self.summary_stat_value2)
        # Add something like tableFrac summary statistic.
        results_db.update_summary_stat(metric_id, self.summary_stat_name3, self.summary_stat_value3)
        # Test get warning when try to add a non-conforming summary stat
        # (not 'name' & 'value' cols).
        teststat = np.empty(10, dtype=[("col", "|S12"), ("value", float)])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            results_db.update_summary_stat(metric_id, "testfail", teststat)
            self.assertIn("not save", str(w[-1].message))
        # Test we get warning when try to add a string (non-conforming)
        # summary stat.
        teststat = "teststring"
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            results_db.update_summary_stat(metric_id, "testfail", teststat)
            self.assertIn("not save", str(w[-1].message))
        shutil.rmtree(tempdir)


class TestUseResultsDb(unittest.TestCase):
    def setUp(self):
        self.out_dir = "Out"
        self.metric_name = "Count ExpMJD"
        self.slicer_name = "OneDSlicer"
        self.run_name = "fakeopsim"
        self.constraint = ""
        self.info_label = "Dithered"
        self.metric_data_file = "testmetricdatafile.npz"
        self.plot_type = "BinnedData"
        self.plot_name = "testmetricplot_BinnedData.png"
        self.summary_stat_name1 = "Mean"
        self.summary_stat_value1 = 20
        self.summary_stat_name2 = "Median"
        self.summary_stat_value2 = 18
        self.tempdir = tempfile.mkdtemp(prefix="resDb")
        self.results_db = db.ResultsDb(self.tempdir)
        self.metric_id = self.results_db.update_metric(
            self.metric_name,
            self.slicer_name,
            self.run_name,
            self.constraint,
            self.info_label,
            self.metric_data_file,
        )
        self.results_db.update_plot(self.metric_id, self.plot_type, self.plot_name)
        self.results_db.update_summary_stat(self.metric_id, self.summary_stat_name1, self.summary_stat_value1)
        self.results_db.update_summary_stat(self.metric_id, self.summary_stat_name2, self.summary_stat_value2)

    def testget_ids(self):
        mids = self.results_db.get_all_metric_ids()
        self.assertEqual(mids[0], self.metric_id)
        mid = self.results_db.get_metric_id(self.metric_name)
        self.assertEqual(mid[0], self.metric_id)
        mid = self.results_db.get_metric_id("notreal")
        self.assertEqual(len(mid), 0)

    def testshow_summary(self):
        self.results_db.get_summary_stats()

    def tearDown(self):
        self.results_db.close()
        shutil.rmtree(self.tempdir)


class TestConstraintPersistence(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory(prefix="constraintDb")
        self.addCleanup(self.tempdir.cleanup)
        self.database = os.path.join(self.tempdir.name, "results.db")

    def make_db(self, mode="sql", database=None):
        with patch.object(constraints, "CONSTRAINT_FORMAT", mode):
            result = db.ResultsDb(database=self.database if database is None else database)
        self.addCleanup(result.Session.kw["bind"].dispose)
        self.addCleanup(result.close)
        return result

    def add_metric(self, result, constraint):
        return result.update_metric(
            metric_name="Count",
            slicer_name="UniSlicer",
            run_name="run",
            sql_constraint=constraint,
            metric_info_label="label",
            metric_datafile="metric.npz",
        )

    def test_new_database_marker_and_captured_format(self):
        """Record the dialect and keep it despite global setting changes."""
        for mode in ("sql", "repr1"):
            with self.subTest(mode=mode):
                filename = os.path.join(self.tempdir.name, f"{mode}.db")
                result = self.make_db(mode, filename)
                with sqlite3.connect(filename) as connection:
                    self.assertEqual(
                        connection.execute("select * from constraint_format").fetchall(), [(mode,)]
                    )
                    column = connection.execute("pragma table_info(constraint_format)").fetchall()[0]
                    self.assertEqual(column[1:4], ("constraint_format", "TEXT", 1))
                    with self.assertRaises(sqlite3.IntegrityError):
                        connection.execute("insert into constraint_format values (NULL)")
                opposite = "repr1" if mode == "sql" else "sql"
                with patch.object(constraints, "CONSTRAINT_FORMAT", opposite):
                    metric_id = self.add_metric(result, constraints.PandasConstraint("band == 'r'"))
                    stored = result.get_metric_info(metric_id)["sql_constraint"][0]
                    expected_constraint = (
                        constraints.SQLConstraint("band == 'r'")
                        if mode == "sql"
                        else constraints.PandasConstraint("band == 'r'")
                    )
                    expected = expected_constraint.expression if mode == "sql" else repr(expected_constraint)
                    self.assertEqual(stored, expected)
                    self.assertEqual(result.to_constraint(stored), expected_constraint)
                    with self.assertRaisesRegex(ValueError, "does not match"):
                        db.ResultsDb(database=filename)
                self.make_db(mode, filename)

    def test_sql_arguments_lookup_and_sentinel(self):
        """Legacy storage and lookup retain empty strings and NULL."""
        result = self.make_db()
        for value, stored in (
            (None, "NULL"),
            ("NULL", "NULL"),
            ("", ""),
            (constraints.Constraint(), ""),
            (constraints.SQLConstraint(None), ""),
            (constraints.PandasConstraint("band == 'r'"), "band == 'r'"),
            (constraints.BandConstraint("r"), "r"),
        ):
            with self.subTest(value=repr(value)):
                metric_id = self.add_metric(result, value)
                self.assertEqual(metric_id, self.add_metric(result, stored))
                self.assertEqual(result.get_metric_info(metric_id)["sql_constraint"][0], stored)
                expected = constraints.SQLConstraint(stored) if stored else constraints.Constraint()
                self.assertEqual(result.to_constraint(stored), expected)
        self.assertEqual(result.to_constraint(None), constraints.Constraint())
        # SQL mode does not guess constructor syntax or pandas dialects.
        text = "PandasConstraint('band == r')"
        self.assertEqual(result.to_constraint(text), constraints.SQLConstraint(text))

    def test_repr_arguments_and_typed_identity(self):
        """Preserve typed identity; legacy string arguments still mean SQL."""
        result = self.make_db("repr1")
        # Coerce None and strings, but preserve constraint objects.
        cases = [
            (None, constraints.Constraint()),
            ("", constraints.SQLConstraint("")),
            ("NULL", constraints.SQLConstraint("NULL")),
            ("band = 'r'", constraints.SQLConstraint("band = 'r'")),
        ]
        for value in (
            constraints.Constraint(),
            constraints.SQLConstraint(None),
            constraints.SQLConstraint(""),
            constraints.PandasConstraint(None),
            constraints.PandasConstraint(""),
            constraints.PandasConstraint('name == "a\'b\\c"\n'),
            constraints.BandConstraint("r"),
        ):
            cases.append((value, value))
        for value, typed in cases:
            with self.subTest(value=repr(value)):
                metric_id = self.add_metric(result, value)
                self.assertEqual(metric_id, self.add_metric(result, typed))
                info = result.get_metric_info(metric_id)
                self.assertEqual(info["sql_constraint"][0], repr(typed))
                self.assertEqual(info.dtype["sql_constraint"].kind, "U")
                self.assertEqual(result.to_constraint(info["sql_constraint"][0]), typed)
        with self.assertRaises(ValueError):
            result.to_constraint("band == 'r'")

    def test_invalid_markers_rejected_without_modification(self):
        """Reject corrupt markers before touching an existing database."""
        for index, values in enumerate(([], [None], ["unknown"], ["sql", "sql"], ["sql", "repr1"])):
            with self.subTest(values=values):
                filename = os.path.join(self.tempdir.name, f"invalid{index}.db")
                with sqlite3.connect(filename) as connection:
                    connection.execute("create table constraint_format (constraint_format TEXT)")
                    connection.executemany("insert into constraint_format values (?)", [(v,) for v in values])
                    connection.execute("create table metrics (sqlConstraint TEXT)")
                    connection.execute("insert into metrics values ('untouched')")
                with open(filename, "rb") as handle:
                    before = handle.read()
                with self.assertRaisesRegex(ValueError, "exactly one recognized format"):
                    self.make_db(database=filename)
                with open(filename, "rb") as handle:
                    self.assertEqual(handle.read(), before)

    def test_legacy_database_and_migration(self):
        """Read unmarked legacy databases and migrate only in SQL mode."""
        result = self.make_db()
        metric_id = self.add_metric(result, "band = 'r'")
        result.close()
        with sqlite3.connect(self.database) as connection:
            connection.execute("drop table constraint_format")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result.downgrade_database()
        with open(self.database, "rb") as handle:
            before = handle.read()
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.make_db("repr1")
        with open(self.database, "rb") as handle:
            self.assertEqual(handle.read(), before)
        with self.assertWarnsRegex(UserWarning, "Updating database"):
            legacy = self.make_db()
        self.assertEqual(legacy.get_metric_info(metric_id)["sql_constraint"][0], "band = 'r'")
        self.assertEqual(metric_id, self.add_metric(legacy, constraints.SQLConstraint("band = 'r'")))
        with sqlite3.connect(self.database) as connection:
            self.assertEqual(
                connection.execute(
                    "select name from sqlite_master where name='constraint_format'"
                ).fetchall(),
                [],
            )
        # Current snake-case legacy databases remain readable without a marker.
        self.make_db()

    def test_length_checks_and_current_module_default(self):
        """Prevent silent truncation and recover with a larger capacity."""
        for mode in ("sql", "repr1"):
            with self.subTest(mode=mode):
                filename = os.path.join(self.tempdir.name, f"length{mode}.db")
                value = constraints.PandasConstraint('name == "a\'b\\c"')
                stored = value.expression if mode == "sql" else repr(value)
                with patch.object(results_db, "STRING_LENGTH", len(stored) - 1):
                    result = self.make_db(mode, filename)
                self.assertEqual(result.slen, len(stored) - 1)
                with self.assertWarnsRegex(UserWarning, f"length {len(stored)}"):
                    metric_id = self.add_metric(result, value)
                result.update_display(metric_id, {"group": "g", "subgroup": "s", "order": 0, "caption": "c"})
                for reader in (result.get_metric_info, result.get_metric_display_info):
                    with self.assertRaisesRegex(ValueError, f"STRING_LENGTH to at least {len(stored)}"):
                        reader(metric_id)
                with self.assertRaisesRegex(ValueError, "STRING_LENGTH"):
                    result.to_constraint(stored)
                with patch.object(results_db, "STRING_LENGTH", len(stored)):
                    larger = self.make_db(mode, filename)
                    self.assertEqual(result.slen, len(stored) - 1)
                for reader in (larger.get_metric_info, larger.get_metric_display_info):
                    self.assertEqual(reader(metric_id)["sql_constraint"][0], stored)
                    self.assertEqual(reader([]).size, 0)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    self.assertEqual(self.add_metric(larger, value), metric_id)
                self.assertEqual(caught, [])
        self.assertNotIn("STRING_LENGTH", results_db.__all__)
        self.assertFalse(hasattr(db, "STRING_LENGTH"))

    def test_invalid_configured_format(self):
        """Invalid configuration must not create a database file."""
        with patch.object(constraints, "CONSTRAINT_FORMAT", "unknown"):
            with self.assertRaisesRegex(ValueError, "Unknown constraint format"):
                db.ResultsDb(database=self.database)
        self.assertFalse(os.path.exists(self.database))


if __name__ == "__main__":
    unittest.main()
