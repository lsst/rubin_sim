import tempfile
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd

import rubin_sim.maf.constraints as constraints
from rubin_sim.maf.constraints import BandConstraint, Constraint, PandasConstraint, SQLConstraint
from rubin_sim.maf.metric_bundles import MoMetricBundle, MoMetricBundleGroup, create_empty_mo_metric_bundle
from rubin_sim.maf.metrics import BaseMoMetric
from rubin_sim.maf.slicers import BaseSlicer, MoObjSlicer


class TestMoMetricBundle(unittest.TestCase):
    def setUp(self):
        self.slicer = MoObjSlicer()
        self.slicer.orbit_file = "orbits.txt"
        self.slicer.obs_file = "population_obs.txt"
        self.slicer.slice_points = {"H": np.array([20.0])}
        self.slicer.all_obs = pd.DataFrame({"band": ["r", "g", "r"], "night": [1, 2, 3]})

    def bundle(self, constraint=None, **kwargs):
        return MoMetricBundle(BaseMoMetric(), self.slicer, constraint, **kwargs)

    def test_constructor_and_shared_caption(self):
        self.assertIs(MoMetricBundle.constraint_class, PandasConstraint)
        for value in (None, "", Constraint(), PandasConstraint(), PandasConstraint(""), SQLConstraint("")):
            with self.subTest(value=repr(value)), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                bundle = self.bundle(value)
                if isinstance(value, Constraint):
                    self.assertIs(bundle.constraint, value)
                else:
                    self.assertEqual(bundle.constraint, Constraint())
                self.assertEqual(bundle.info_label, "noObs")
                self.assertNotIn("subset of data", bundle.display_dict["caption"])
                self.assertEqual(caught, [])
        for value in ("night >= 2", PandasConstraint("night >= 2"), BandConstraint("r")):
            with self.subTest(value=repr(value)):
                bundle = self.bundle(value)
                expected = PandasConstraint(value) if isinstance(value, str) else value
                self.assertEqual(bundle.constraint, expected)
                if isinstance(value, Constraint):
                    self.assertIs(bundle.constraint, value)
                self.assertIn("selected via " + str(expected), bundle.display_dict["caption"])

        class CustomBundle(MoMetricBundle):
            constraint_class = SQLConstraint

        bundle = CustomBundle(BaseMoMetric(), self.slicer, "night >= 2")
        self.assertEqual(bundle.constraint, SQLConstraint("night >= 2"))

    def test_metadata(self):
        # Retain the existing obsfile-derived prefix, not the obs_file name.
        self.slicer.obsfile = "population_allObs.dat"
        for value in (None, "", Constraint(), PandasConstraint(), PandasConstraint("")):
            with self.subTest(value=repr(value)):
                self.assertEqual(self.bundle(value).info_label, "population")
        for value in ("night >= 2", BandConstraint("r")):
            with self.subTest(value=repr(value)):
                self.assertEqual(self.bundle(value).info_label, "population " + str(value))
                self.assertEqual(self.bundle(value, info_label="explicit").info_label, "explicit")

    def test_child_constraint_and_reset(self):
        constraint = BandConstraint("r")
        bundle = self.bundle(constraint, child_metrics={"child": BaseMoMetric()})
        self.assertIs(bundle.child_bundles["child"].constraint, constraint)
        bundle._reset_metric_bundle()
        self.assertEqual(bundle.constraint, Constraint())
        self.assertIs(type(create_empty_mo_metric_bundle().constraint), Constraint)

    def test_shared_textual_headers(self):
        values = [
            Constraint(),
            PandasConstraint(),
            PandasConstraint(""),
            PandasConstraint("night >= 2"),
            BandConstraint("r"),
        ]
        with tempfile.NamedTemporaryFile(suffix=".npz") as saved:
            for mode in ("sql", "repr1"):
                with patch.object(constraints, "CONSTRAINT_FORMAT", mode):
                    for value in values:
                        with self.subTest(mode=mode, value=repr(value)):
                            bundle = self.bundle(value)
                            bundle.metric_values = np.ma.array([[1.0]], mask=[[False]])
                            with patch.object(self.slicer, "write_data") as write:
                                bundle.write()
                            text = write.call_args.kwargs["constraint"]
                            self.assertIsInstance(text, str)
                            self.assertEqual(text, value.expression if mode == "sql" else repr(value))
                            header = dict(write.call_args.kwargs)
                            restored = create_empty_mo_metric_bundle()
                            with patch.object(
                                BaseSlicer,
                                "read_data",
                                return_value=(bundle.metric_values, self.slicer, header),
                            ):
                                restored.read(saved.name)
                            expected = (
                                value
                                if mode == "repr1"
                                else (
                                    PandasConstraint(value.expression) if value.constrained else Constraint()
                                )
                            )
                            self.assertEqual(restored.constraint, expected)
            with patch.object(constraints, "CONSTRAINT_FORMAT", "sql"):
                for text in (None, "", "night >= 2"):
                    with self.subTest(legacy=text):
                        header = {"metric_name": "Count", "sim_data_name": "run", "sqlconstraint": text}
                        restored = create_empty_mo_metric_bundle()
                        with patch.object(
                            BaseSlicer, "read_data", return_value=(bundle.metric_values, self.slicer, header)
                        ):
                            restored.read(saved.name)
                        self.assertEqual(
                            restored.constraint, PandasConstraint(text) if text else Constraint()
                        )

    def test_group_selectors_and_typed_empty_identity(self):
        constraints = [Constraint(), PandasConstraint(), PandasConstraint(""), SQLConstraint("")]
        bundles = {index: self.bundle(value) for index, value in enumerate(constraints)}
        with tempfile.TemporaryDirectory() as out_dir:
            group = MoMetricBundleGroup(bundles, out_dir=out_dir, verbose=False)
            self.assertEqual(set(group.constraints), set(constraints))
            with (
                patch.object(group, "_run_compatible") as run,
                patch.object(self.slicer, "subset_obs", wraps=self.slicer.subset_obs) as subset,
            ):
                for selector, key in [(None, 0), ("", 0)] + list(zip(constraints, range(4))):
                    with self.subTest(selector=repr(selector)):
                        run.reset_mock()
                        subset.reset_mock()
                        group.run_constraint(selector)
                        run.assert_called_once_with([key])
                        subset.assert_called_once_with(None)
                        self.assertIs(self.slicer.obs, self.slicer.all_obs)
                run.reset_mock()
                subset.reset_mock()
                group.run_constraint("night > 100")
                run.assert_not_called()
                subset.assert_not_called()

    def test_group_pandas_query_boundary(self):
        self.slicer.minimum_night = 2
        constraints = [
            PandasConstraint("night >= 2"),
            BandConstraint("r"),
            PandasConstraint("night >= @self.minimum_night"),
        ]
        bundles = {index: self.bundle(value) for index, value in enumerate(constraints)}
        with tempfile.TemporaryDirectory() as out_dir:
            group = MoMetricBundleGroup(bundles, out_dir=out_dir, verbose=False)
            with (
                patch.object(group, "_run_compatible") as run,
                patch.object(self.slicer, "subset_obs", wraps=self.slicer.subset_obs) as subset,
            ):
                for selector, key, nights in [
                    ("night >= 2", 0, [2, 3]),
                    (constraints[0], 0, [2, 3]),
                    (constraints[1], 1, [1, 3]),
                    (constraints[2], 2, [2, 3]),
                ]:
                    with self.subTest(selector=repr(selector)):
                        run.reset_mock()
                        subset.reset_mock()
                        group.run_constraint(selector)
                        run.assert_called_once_with([key])
                        subset.assert_called_once_with(constraints[key].pandas_query)
                        self.assertEqual(self.slicer.obs["night"].tolist(), nights)


if __name__ == "__main__":
    unittest.main()
