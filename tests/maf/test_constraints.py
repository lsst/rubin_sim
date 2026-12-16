import unittest

import pandas as pd

from rubin_sim.maf.constraints import BandConstraint, Constraint, PandasConstraint, SQLConstraint


class TestConstraints(unittest.TestCase):
    def setUp(self):
        self.visits = pd.DataFrame({"band": ["r", "g", "r"], "night": [1, 2, 3]})

    def test_apply(self):
        """Each kind of constraint selects the expected visits."""
        for constraint, nights in (
            (SQLConstraint("band = 'r' AND night > 1"), [3]),
            (PandasConstraint("band == 'r' and night > 1"), [3]),
            (BandConstraint("r"), [1, 3]),
        ):
            with self.subTest(constraint=constraint):
                self.assertTrue(constraint.constrained)
                self.assertEqual(constraint.apply(self.visits)["night"].tolist(), nights)

    def test_unconstrained(self):
        """Empty constraints of any type select all visits, with no label."""
        for constraint in (Constraint(), SQLConstraint(), SQLConstraint(""), PandasConstraint("")):
            with self.subTest(constraint=constraint):
                self.assertFalse(constraint.constrained)
                self.assertIs(constraint.apply(self.visits), self.visits)
                self.assertEqual(constraint.default_info_label, "")

    def test_default_info_label(self):
        self.assertEqual(SQLConstraint("filter = 'r'").default_info_label, "r")
        self.assertEqual(PandasConstraint("night > 1").default_info_label, "night > 1")
        self.assertEqual(BandConstraint("r").default_info_label, "r")
        with self.assertWarnsRegex(UserWarning, "Suspicious band name"):
            BandConstraint("x")

    def test_from_repr(self):
        """repr text reconstructs the same type and value, despite quoting."""

        class CustomConstraint(PandasConstraint):
            pass

        for constraint in (
            Constraint(),
            SQLConstraint(None),
            SQLConstraint(""),
            PandasConstraint("name == 'O\\'Brien'\n"),
            BandConstraint("r"),
            CustomConstraint("night > 1"),
        ):
            with self.subTest(constraint=constraint):
                restored = Constraint.from_repr(repr(constraint))
                self.assertIs(type(restored), type(constraint))
                self.assertEqual(restored, constraint)

    def test_from_repr_rejects_other_code(self):
        """Text read from files must not be executed as arbitrary code."""
        for text in (
            "__import__('os').system('false')",
            "UnknownConstraint()",
            "SQLConstraint",
            "SQLConstraint('night' + ' > 1')",
            "SQLConstraint(_expression='night > 1')",
            "SQLConstraint('night > 1', 'night < 2')",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                Constraint.from_repr(text)

    def test_from_repr_rejects_duplicate_class_names(self):
        """An ambiguous class name must not reconstruct an arbitrary type."""
        first = type("DuplicateConstraint", (Constraint,), {})
        second = type("DuplicateConstraint", (SQLConstraint,), {})
        try:
            with self.assertRaisesRegex(ValueError, "Duplicate constraint class name"):
                Constraint.from_repr("Constraint()")
        finally:
            # The classes stay registered; leave their names unambiguous.
            first.__name__ = "FirstDuplicateConstraint"
            second.__name__ = "SecondDuplicateConstraint"


if __name__ == "__main__":
    unittest.main()
