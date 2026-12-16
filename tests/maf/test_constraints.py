import unittest
import warnings
from dataclasses import FrozenInstanceError
from unittest.mock import patch

import pandas as pd

import rubin_sim.maf as maf
import rubin_sim.maf.constraints as constraints
from rubin_sim.maf.constraints import BandConstraint, Constraint, PandasConstraint, SQLConstraint


class TestConstraints(unittest.TestCase):
    def setUp(self):
        self.visits = pd.DataFrame({"band": ["r", "g", "r"], "night": [1, 2, 3]}, index=[4, 5, 6])

    def test_exports(self):
        """Export classes, but keep mutable configuration in its module."""
        for cls in (Constraint, SQLConstraint, PandasConstraint, BandConstraint):
            self.assertIs(getattr(maf, cls.__name__), cls)
        self.assertEqual(constraints.CONSTRAINT_FORMAT, "sql")
        self.assertNotIn("CONSTRAINT_FORMAT", constraints.__all__)
        self.assertFalse(hasattr(maf, "CONSTRAINT_FORMAT"))

    def test_backing_invariants(self):
        for value in ("", "night > 1", 0, False, []):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Constraint(value)
        for cls in (SQLConstraint, PandasConstraint):
            for value in (0, False, [], object()):
                with self.subTest(cls=cls, value=value), self.assertRaises(ValueError):
                    cls(value)
        for value in (None, "", 0, False, []):
            with self.subTest(value=value), self.assertRaises(TypeError):
                BandConstraint(value)
        with self.assertRaises(FrozenInstanceError):
            SQLConstraint("night > 1")._expression = "night > 2"

    def test_typed_equality_and_hash(self):
        """Grouping and persistence distinguish types and backing values."""
        values = [Constraint(), SQLConstraint(), SQLConstraint(""), PandasConstraint(), PandasConstraint("")]
        self.assertEqual(len(set(values)), len(values))
        for value in values + [
            SQLConstraint("night > 1"),
            PandasConstraint("night > 1"),
            BandConstraint("r"),
        ]:
            restored = Constraint.from_repr(repr(value))
            self.assertEqual(restored, value)
            self.assertEqual(hash(restored), hash(value))
            self.assertIs(type(restored), type(value))
        self.assertNotEqual(BandConstraint("r"), PandasConstraint("r"))
        self.assertNotEqual(SQLConstraint("night > 1"), "night > 1")

    def test_unconstrained(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for value in (
                Constraint(),
                SQLConstraint(),
                SQLConstraint(""),
                PandasConstraint(),
                PandasConstraint(""),
            ):
                with self.subTest(value=repr(value)):
                    self.assertEqual(value.expression, "")
                    self.assertEqual(str(value), "")
                    self.assertEqual(value.default_info_label, "")
                    self.assertFalse(value.constrained)
                    self.assertIs(value.apply(self.visits), self.visits)
            self.assertEqual(caught, [])
        self.assertEqual(repr(Constraint()), "Constraint(None)")
        self.assertIsNone(Constraint().sql_where_predicate)
        self.assertIsNone(Constraint().pandas_query)
        self.assertEqual(SQLConstraint().sql_where_predicate, "")
        self.assertIsNone(SQLConstraint().pandas_query)
        self.assertEqual(PandasConstraint().pandas_query, "")
        self.assertIsNone(PandasConstraint().sql_where_predicate)

    def test_sql_and_pandas_filtering(self):
        """Equivalent SQL and pandas predicates select the same visits."""
        sql = SQLConstraint('band = "r" AND night > 1')
        pandas = PandasConstraint('band == "r" and night > 1')
        for value in (sql, pandas):
            with self.subTest(constraint=repr(value)):
                self.assertTrue(value.constrained)
                self.assertEqual(str(value), value.expression)
                pd.testing.assert_frame_equal(
                    value.apply(self.visits).reset_index(drop=True),
                    self.visits.iloc[[2]].reset_index(drop=True),
                )
        self.assertEqual(sql.expression, 'band = "r" AND night > 1')
        self.assertEqual(pandas.expression, 'band == "r" and night > 1')
        for value in (SQLConstraint("night > 10"), PandasConstraint("night > 10")):
            with self.subTest(constraint=repr(value)):
                self.assertTrue(value.apply(self.visits).empty)

    def test_default_info_labels(self):
        """SQL keeps legacy label cleanup; pandas keeps its query text."""
        sql = SQLConstraint('band = "r" AND night > 1')
        pandas = PandasConstraint('band == "r" and night > 1')
        self.assertEqual(sql.default_info_label, "r AND night > 1")
        self.assertEqual(SQLConstraint("filter = 'g'").default_info_label, "g")
        self.assertEqual(pandas.default_info_label, pandas.expression)

    def test_pandas_query_scope(self):
        """Empty query scopes limit lookup, but are not a sandbox."""
        pandas = PandasConstraint('band == "r" and night > 1')
        with patch.object(pd.DataFrame, "query", return_value=self.visits) as query:
            pandas.apply(self.visits)
            query.assert_called_once_with(pandas.pandas_query, local_dict={}, global_dict={})

    def test_band_filtering(self):
        band = BandConstraint("r")
        self.assertEqual(band.expression, "r")
        self.assertEqual(band.default_info_label, "r")
        self.assertEqual(str(band), 'band == "r"')
        pd.testing.assert_frame_equal(band.apply(self.visits), self.visits.iloc[[0, 2]])

    def test_band_warnings(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for band in "urgizy":
                BandConstraint(band)
            self.assertEqual(caught, [])
        for band in ("x", "rr"):
            with self.subTest(band=band), self.assertWarnsRegex(UserWarning, "Suspicious band name"):
                self.assertEqual(BandConstraint(band).expression, band)

    def test_custom_subclasses(self):
        """Find indirect subclasses without double-counting diamonds."""

        class CustomConstraint(Constraint):
            @property
            def constrained(self):
                return True

        class IndirectConstraint(CustomConstraint):
            pass

        class LeftConstraint(Constraint):
            pass

        class RightConstraint(Constraint):
            pass

        class DiamondConstraint(LeftConstraint, RightConstraint):
            pass

        for cls in (CustomConstraint, IndirectConstraint, DiamondConstraint):
            self.assertEqual(Constraint.from_repr(f"{cls.__name__}()"), cls())
            self.assertEqual(Constraint.from_repr(repr(cls())), cls())
        with self.assertWarnsRegex(UserWarning, "No default info label"):
            self.assertEqual(CustomConstraint().default_info_label, "")
        self.assertEqual(SQLConstraint.from_repr("PandasConstraint()"), PandasConstraint())

    def test_quoted_round_trips(self):
        """Preserve quotes, escapes, and literal-looking expression text."""
        for expression in ('band == "r"', "name == 'O\\'Brien'", "backslash \\ and newline\n", "None", ""):
            for cls in (SQLConstraint, PandasConstraint):
                with self.subTest(cls=cls, expression=expression):
                    self.assertEqual(Constraint.from_repr(repr(cls(expression))), cls(expression))
        for text, expected in (
            ("Constraint()", Constraint()),
            ("SQLConstraint()", SQLConstraint()),
            ("PandasConstraint(None)", PandasConstraint()),
            ("BandConstraint('r')", BandConstraint("r")),
        ):
            self.assertEqual(Constraint.from_repr(text), expected)

    def test_reconstruction_rejects_unsafe_calls(self):
        """Accept only named constructors with literal arguments."""
        expressions = (
            "SQLConstraint",
            "'SQLConstraint()'",
            "UnknownConstraint()",
            "constraints.SQLConstraint()",
            "SQLConstraint(_expression='r')",
            "SQLConstraint('r', 'g')",
            "SQLConstraint(*['r'])",
            "SQLConstraint(**{})",
            "SQLConstraint(1)",
            "SQLConstraint(False)",
            "SQLConstraint([])",
            "SQLConstraint('r' + 'g')",
            "SQLConstraint(str(None))",
            "SQLConstraint(name)",
            "__import__('os').system('false')",
            "SQLConstraint.__class__()",
            "SQLConstraint() or Constraint()",
            "SQLConstraint(f'{1}')",
        )
        for expression in expressions:
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                Constraint.from_repr(expression)
        with self.assertRaises(SyntaxError):
            Constraint.from_repr("SQLConstraint(")
        with self.assertRaises(ValueError):
            Constraint.from_repr("Constraint('not None')")
        with self.assertRaises(TypeError):
            Constraint.from_repr("BandConstraint()")

    def test_duplicate_class_names(self):
        """Reject ambiguous names rather than reconstruct the wrong type."""
        first = type("DuplicateConstraint", (Constraint,), {})
        second = type("DuplicateConstraint", (SQLConstraint,), {})
        try:
            with self.assertRaisesRegex(ValueError, "Duplicate constraint class name"):
                Constraint.from_repr("Constraint()")
        finally:
            # Subclass names must not remain ambiguous for subsequent tests.
            first.__name__ = "FirstDuplicateConstraint"
            second.__name__ = "SecondDuplicateConstraint"


if __name__ == "__main__":
    unittest.main()
