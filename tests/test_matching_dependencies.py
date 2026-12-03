"""Geometry matching must work without the optional camera/data SDK."""

import builtins
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from driveone.data.refav_repair import match_candidates_compatible
from driveone.data.refav_tracker import match_candidates


class MatchingDependencyTests(unittest.TestCase):
    def test_matching_works_when_argoverse_imports_are_unavailable(self):
        original_import = builtins.__import__

        def without_av2(name, *args, **kwargs):
            if name == "av2" or name.startswith("av2."):
                raise ModuleNotFoundError("Argoverse SDK intentionally unavailable")
            return original_import(name, *args, **kwargs)

        positions = np.asarray([[0.0, 0.0], [10.0, 0.0]])
        annotations = [{"track_uuid": "target", "category": "PEDESTRIAN", "tx_m": 0.1, "ty_m": 0.0}]
        with patch("builtins.__import__", side_effect=without_av2):
            exact = match_candidates(positions, np.asarray(["PEDESTRIAN"] * 2), pd.DataFrame(annotations))
            compatible = match_candidates_compatible(positions, ["PEDESTRIAN"] * 2, annotations)
        self.assertEqual(set(exact), {0})
        self.assertEqual(set(compatible), {0})
        self.assertEqual(exact[0].gt_track_uuid, compatible[0]["gt_track_uuid"])


if __name__ == "__main__":
    unittest.main()
