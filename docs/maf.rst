.. py:currentmodule:: rubin_sim

.. _maf:

################################
Metrics Analysis Framework (MAF)
################################

The ``rubin_sim.maf`` Metrics Analysis Framework (MAF) module is
intended to make it easier to write code to analyze our simulated LSST
pointing histories (often called "opsim outputs").

As an example: suppose one wanted to evaluate the LSST's performance in
regards to
characterizing a particular kind of periodic variable in a given simulated
survey. As such, you might have particular requirements on the parameters
of the observations at each point in RA/Dec space -- MAF will handle getting
the pointing history from the OpSim output database, splitting them up into
the observations relevant for each RA/Dec point, feeding these observations
into your contributed piece of code, and then consolidating the results of
that evaluation from each RA/Dec location into a map over the entire sky and
presenting those results in a variety of formats (a sky map visualization,
an area-weighted histogram, a power spectrum, or -- with a small bit of additional
analysis -- statistical summaries over the observed sky, such as the mean,
median, RMS, minimum or maximum values). In this case, you would only have
to write a small piece of code (a *metric*) that makes the actual evaluation,
assuming you have the relevant observations for a single piece of sky.
A simple list of all :ref:`available metrics <maf-metric-list>` is available.

A concrete example of this can be found in the KNeMetric - which is illustrated
in depth in a notebook in the github repo at `lsst/rubin_sim_notebooks
<https://github.com/lsst/rubin_sim_notebooks/blob/main/maf/science/KNe%20Metric.ipynb>`_
(see the maf/science directory).

MAF also provides lots of ready to use :ref:`metrics <maf-metric-list>`, as well as
a variety of ways to subdivide the pointing histories using :py:obj:`rubin_sim.maf.slicers`
-- a typical use case is to evaluate a quantity at all points over the sky, which would use
the :py:class:`rubin_sim.maf.slicers.HealpixSlicer` slicer, but there are
other spatially based slicers, such as the
:py:class:`rubin_sim.maf.slicers.UserPointsSlicer` which lets a user define
specific points at which to evaluate a given metric. Some metrics should be
evaluated on a basis which depends on a single data value, rather than spatially
across the sky (such as evaluating the time between filter changes per night, or
counting the number of observations per airmass bin) -- these typically need a
:py:class:`rubin_sim.maf.slicers.OneDSlicer`. Finally, there are metrics should
be applied to all of the observations at once, rather than subdividing them on
any basis; these should use the :py:class:`rubin_sim.maf.slicers.UniSlicer`.
Each slicer pairs with different plotting functions automatically, although
this is user-adjustable. MAF provides the framework to combine metrics, slicers
these plotting functions, and methods to save and restore the results of
each metric calculation.

For more examples of using MAF, please see our `tutorials`_.

.. _tutorials: https://github.com/lsst/rubin_sim_notebooks/tree/main/maf

Selecting Visits
===============

``MetricBundle`` accepts a legacy SQL WHERE string or a typed constraint.
``None`` and an empty string select all visits. Nonempty strings remain SQL
predicates; pandas syntax must be supplied explicitly as a ``PandasConstraint``.
For example, these constraints select the same rows:

.. doctest::

    >>> import pandas as pd
    >>> from rubin_sim.maf import Constraint, SQLConstraint, PandasConstraint, BandConstraint
    >>> visits = pd.DataFrame({"band": ["r", "g", "r"], "night": [0, 1, 2]})
    >>> SQLConstraint("band = 'r' AND night < 2").apply(visits)["night"].tolist()
    [0]
    >>> PandasConstraint("band == 'r' and night in [0]").apply(visits)["night"].tolist()
    [0]
    >>> BandConstraint("r").apply(visits)["night"].tolist()
    [0, 2]
    >>> Constraint().apply(visits) is visits
    True

``BandConstraint`` uses the ``band`` column, not a legacy ``filter`` column.
Other pandas expressions may use any available source columns. Pass the
constraint to a bundle in the same position as the legacy SQL string:

.. doctest::

    >>> from rubin_sim.maf import MetricBundle, CountMetric, UniSlicer
    >>> selection = PandasConstraint("band == 'r' and night in [0, 2]")
    >>> bundle = MetricBundle(CountMetric(col="night"), UniSlicer(), selection)
    >>> bundle.constraint is selection
    True

``MetricBundleGroup`` groups bundles by their typed constraints. Use the same
constraint object or an equal constraint as a selector. Different constraint
types, including typed empty constraints, remain distinct even when they
select the same visits. Mixing SQL and pandas constraints in one group or
results database is not a supported requirement.

``get_sim_data`` and ``get_visit_data`` also accept constraint objects through
their existing ``sqlconstraint`` parameter. SQL filtering stays in the initial
query where supported. Pandas filtering loads all columns before evaluating
the expression, then drops unrequested columns before running stackers.
Include stacker input columns in ``dbcols``; generated stacker columns are
retained. Unavailable requested columns raise ``ValueError``. A selection
with no visits raises ``UserWarning`` before stackers run. A supplied
``full_sql_query`` takes precedence over constraints and ``dbcols``; supplied
``MetricBundleGroup`` simulation data bypasses loading and filtering.

Moving-object bundles retain their legacy convention: nonempty string
constraints are pandas expressions. Their slicer query namespace is unchanged;
ordinary ``PandasConstraint.apply`` uses empty local and global dictionaries.
Neither pandas query evaluation nor the pickle-enabled bundle file reader is
a sandbox. Use trusted expressions and bundle files.

Persisting Constraints
======================

The canonical setting is ``rubin_sim.maf.constraints.CONSTRAINT_FORMAT``.
It defaults to ``"sql"`` for legacy expression-text persistence. Set it to
``"repr1"`` before creating a results database or writing bundles whose
constraint types must be preserved:

.. code-block:: python

    import rubin_sim.maf.constraints as constraints
    from rubin_sim.maf import ResultsDb

    constraints.CONSTRAINT_FORMAT = "repr1"
    results_db = ResultsDb(out_dir="pandas_results")
    # Execute/write bundles with this results database while repr1 is selected.
    # Reopen it with repr1 selected, then decode stored constraint text:
    info = results_db.get_metric_info()
    selections = [results_db.to_constraint(text) for text in info["sql_constraint"]]

``ResultsDb`` captures the setting when instantiated; changing the module
setting does not change existing instances. New databases record their format
in a ``constraint_format`` table. Databases without that table are legacy SQL
databases and remain readable in SQL mode without acquiring a marker.
Opening a database with a different configured format raises an exception;
an invalid marker raises ``ValueError``. The setting does not migrate data.

Bundle reads and writes consult the module setting on every call, independently
of any results database. Bundle files do not have a format marker: select the
format used to write the file before reading it. SQL mode stores expression
text and restores the bundle's context-specific constraint type, with empty
text restored as ``Constraint()``. It cannot preserve pandas types in ordinary
bundles. ``repr1`` preserves the concrete type and backing value, including
``None`` versus an empty string:

.. doctest::

    >>> selection = PandasConstraint("band in ['r', 'g']")
    >>> Constraint.from_repr(repr(selection)) == selection
    True
    >>> PandasConstraint(None) == PandasConstraint("")
    False

Reconstruction accepts only restricted constructor calls for already-loaded
constraint classes. Custom subclasses must be loaded before decoding, must
have unique class names, and must accept zero or one positional string/None
argument. This does not sandbox custom constructors.

Results database readers retain string-valued constraint fields; use
``ResultsDb.to_constraint`` to decode them. In SQL mode, direct ``None``
arguments retain the legacy ``"NULL"`` sentinel, whereas ``Constraint()``
stores empty text. For long constraints, set
``rubin_sim.maf.db.results_db.STRING_LENGTH`` before creating a ``ResultsDb``
instance. Oversized writes warn without truncating stored text; oversized reads
raise ``ValueError`` with the required length rather than silently truncating
the returned NumPy fields.


.. toctree::

    List of Available Metrics <maf-metric-list>
