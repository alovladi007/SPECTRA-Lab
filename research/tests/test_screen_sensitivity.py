"""One-at-a-time screening changes, including composition and bound traps."""

from copy import deepcopy
import unittest

from research.replay_screen import replay
from research.screen_sensitivity import bundled, variants
from research.tests.test_replay_screen import example

DEFAULT = dict(
    gap_min=0.5, gap_max=3, direct_margin=0.05, max_hull=0.05, element=None, space_group=None
)


def pair(key, **changes):
    return (
        dict(
            id=key, composition="A", jid="j", gap=1, opt=1, mbj=1, direct=1, hull=0, reconstructed=0
        )
        | changes
    )


class SliderSensitivity(unittest.TestCase):
    def test_different_rows_for_same_composition(self):
        rows = [
            pair("min", opt=0.5),
            pair("max", mbj=3),
            pair("additional", reconstructed=0.055, composition="B"),
            pair("two_steps", opt=0.45, reconstructed=0.055, composition="C"),
        ]
        result = bundled(rows, DEFAULT, False)
        self.assertEqual(result["baseline"], dict(calculations=2, compositions=1))
        self.assertEqual(result["always"], dict(calculations=0, compositions=0))
        self.assertEqual(result["any"], dict(calculations=3, compositions=2))
        self.assertEqual(result["changes"][-1]["gained"], 1)
        self.assertEqual(result["commonIds"], [])
        self.assertTrue(all(row["compositions"] >= 1 for row in result["changes"]))

    def test_direct_uses_pbe_and_skip_invalid_moves(self):
        rows = [pair("boundary", opt=0.6, direct=1.045), pair("fails", direct=1.045001)]
        result = bundled(rows, DEFAULT, False)
        self.assertEqual(result["commonIds"], ["boundary"])
        low = DEFAULT | dict(gap_min=0, gap_max=0, direct_margin=0, max_hull=0)
        self.assertEqual(
            [(k, v) for k, v, _ in variants(low, True)],
            [("gap_max", 0.05), ("direct_margin", 0.005)],
        )
        with self.assertRaisesRegex(ValueError, "Off-grid"):
            list(variants(DEFAULT | dict(direct_margin=0.053), False))

    def test_reject_changed_calculations(self):
        data = example()
        data["sensitivity"] = bundled(data["rows"], data["filters"], False)
        self.assertEqual(replay(data), 1)
        for field in ("commonIds", "changes"):
            invalid = deepcopy(data)
            invalid["sensitivity"][field] = ["unexpected"]
            with self.assertRaisesRegex(ValueError, "sensitivity"):
                replay(invalid)
        with self.assertRaisesRegex(ValueError, "complete bundled screen"):
            replay(data | dict(scope="page", page=0, limit=30))
