"""Typed visit constraints and their textual representations.

Set ``rubin_sim.maf.constraints.CONSTRAINT_FORMAT`` to configure persistence
(``"sql"`` by default, or ``"repr1"``). The mutable setting is deliberately
not star-exported.
"""

__all__ = ("Constraint", "SQLConstraint", "PandasConstraint", "BandConstraint")

import ast
import sqlite3
import warnings
from contextlib import closing
from dataclasses import dataclass

import pandas as pd

CONSTRAINT_FORMAT = "sql"


@dataclass(frozen=True, eq=True)
class Constraint:
    """An unconstrained selection of visits.

    Parameters
    ----------
    _expression : `str` or None, optional
        Backing expression. The base class accepts only None; subclasses
        define their own validation and preserve the supplied value.
    """

    _expression: str | None = None

    def __post_init__(self):
        if self._expression is not None:
            raise ValueError("For the base Constraint class, expression must be None")

    @property
    def expression(self):
        return ""

    @property
    def sql_where_predicate(self):
        return None

    @property
    def pandas_query(self):
        return None

    @property
    def default_info_label(self):
        if self.constrained:
            warnings.warn("No default info label for this constraint")
        return ""

    @property
    def constrained(self):
        return False

    def apply(self, visits: pd.DataFrame) -> pd.DataFrame:
        """Return the visits unchanged."""
        return visits

    def __repr__(self):
        return f"{type(self).__name__}({self._expression!r})"

    @classmethod
    def from_repr(cls, value) -> "Constraint":
        """Reconstruct a constraint from a restricted constructor expression.

        Only already-loaded constraint classes and zero or one positional
        string/None literal are accepted. Parsing and constructor errors
        propagate. This does not sandbox the constructors of custom classes.
        """
        classes = {}
        seen = set()
        pending = [Constraint]
        while pending:
            constraint_class = pending.pop()
            if constraint_class in seen:
                continue
            seen.add(constraint_class)
            name = constraint_class.__name__
            if name in classes:
                raise ValueError(f"Duplicate constraint class name: {name}")
            classes[name] = constraint_class
            pending.extend(constraint_class.__subclasses__())

        call = ast.parse(value, mode="eval").body
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            raise ValueError("Expected a constraint constructor call")
        if call.func.id not in classes:
            raise ValueError(f"Unknown constraint class: {call.func.id}")
        if call.keywords or len(call.args) > 1:
            raise ValueError("Constraint constructors accept zero or one positional literal")
        args = []
        if call.args:
            argument = call.args[0]
            if not isinstance(argument, ast.Constant) or not (
                argument.value is None or isinstance(argument.value, str)
            ):
                raise ValueError("Constraint argument must be a string or None literal")
            args.append(argument.value)
        return classes[call.func.id](*args)

    def __str__(self):
        return ""


class SQLConstraint(Constraint):
    """Select visits using an SQL WHERE predicate."""

    def __post_init__(self):
        if not (self._expression is None or isinstance(self._expression, str)):
            raise ValueError("For SQLConstraint, expression must be None or a string")

    @property
    def expression(self):
        return "" if self._expression is None else self._expression

    @property
    def sql_where_predicate(self):
        return self.expression

    @property
    def constrained(self):
        return len(self.expression) > 0

    @property
    def default_info_label(self):
        if not self.constrained:
            return super().default_info_label
        info_label = self.expression.replace("=", "").replace("filter", "").replace("'", "")
        info_label = info_label.replace("band", "")
        return info_label.replace('"', "").replace("  ", " ").strip(" ")

    def apply(self, visits: pd.DataFrame) -> pd.DataFrame:
        """Filter through in-memory SQLite, or return visits unchanged."""
        if not self.constrained:
            return visits
        with closing(sqlite3.connect(":memory:")) as connection:
            visits.to_sql("observations", connection, index=False)
            return pd.read_sql(f"SELECT * FROM observations WHERE {self.sql_where_predicate}", connection)

    def __str__(self):
        return self.sql_where_predicate


class PandasConstraint(Constraint):
    """Select visits using a pandas query expression.

    Evaluation uses empty local/global dictionaries. Pandas query evaluation
    is not a sandbox and expressions must come from trusted sources.
    """

    def __post_init__(self):
        if not (self._expression is None or isinstance(self._expression, str)):
            raise ValueError("For PandasConstraint, expression must be None or a string")

    @property
    def expression(self):
        return "" if self._expression is None else self._expression

    @property
    def constrained(self):
        return len(self.expression) > 0

    @property
    def pandas_query(self):
        return self.expression

    def apply(self, visits: pd.DataFrame) -> pd.DataFrame:
        """Filter visits with pandas, or return visits unchanged."""
        return (
            visits if not self.constrained else visits.query(self.pandas_query, local_dict={}, global_dict={})
        )

    @property
    def default_info_label(self):
        return str(self) if self.constrained else super().default_info_label

    def __str__(self):
        return self.pandas_query


class BandConstraint(PandasConstraint):
    """Select visits in one band, using the ``band`` column."""

    def __post_init__(self):
        if not isinstance(self._expression, str) or len(self._expression) == 0:
            raise TypeError("expression must be a band name")
        if len(self._expression) != 1 or self._expression not in "urgizy":
            warnings.warn(f'Suspicious band name: "{self.expression}"')

    @property
    def pandas_query(self):
        return f'band == "{self.expression}"'

    @property
    def default_info_label(self):
        return self.expression
