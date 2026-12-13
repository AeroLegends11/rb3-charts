import json
from pathlib import Path
import tempfile
import unittest
from bridge import stage_chart, validate_events


class BridgeTests(unittest.TestCase):
    def test_autochart_preserves_chords_independent_sustains_and_techniques(self):
        events = [{"start": 1.25, "end": 3.5, "lanes": [0, 4],
                   "ends_by_lane": {"0": 2.0, "4": 3.5}, "tap": True,
                   "source_id": "fixture:1", "open": False, "force": False},
                  {"start": 4.0, "end": 4.0, "lanes": [], "open": True,
                   "ends_by_lane": {"7": 4.0}}]
        timing = {"resolution": 192, "offset_seconds": 0.125,
                  "tempos": [{"tick": 0, "bpm1000": 120000}, {"tick": 768, "bpm1000": 90000}]}
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "expert-events.json").write_text(json.dumps({"events": events, "timing": timing}))
            result = stage_chart(folder)
        self.assertEqual(events, result["events"])
        self.assertEqual(timing, result["timing"])
        self.assertFalse(result["stage_tour_playable"])
        self.assertEqual(2, len(result["unresolved_features"]))
        self.assertEqual(1, result["counts"]["chords"])

    def test_draft_uses_source_seconds_without_midi_padding(self):
        with tempfile.TemporaryDirectory() as folder:
            analysis = Path(folder, "analysis"); analysis.mkdir()
            notes = [{"start": 0.25, "end": 0.5, "lanes": [2], "source_id": "source:1"}]
            (analysis / "charts.json").write_text(json.dumps({"guitar": {"hard": notes}}))
            (analysis / "tempo.json").write_text(json.dumps({"beats": [0, 0.5, 1.1], "numerator": 4}))
            result = stage_chart(folder, "hard")
            self.assertEqual(notes, result["events"])
            self.assertEqual([0, 0.5, 1.1], result["timing"]["beats"])

    def test_rejects_invalid_data(self):
        for note in [{"start": float("nan"), "end": 1, "lanes": [0]},
                     {"start": 2, "end": 1, "lanes": [0]},
                     {"start": 0, "end": 1, "lanes": [5]},
                     {"start": 0, "end": 1, "lanes": [0, 0]},
                     {"start": 0, "end": 1, "lanes": []},
                     {"start": 0, "end": 1, "lanes": [0], "ends_by_lane": {"1": 1}}]:
            with self.subTest(note=note), self.assertRaises(ValueError):
                validate_events([note])

    def test_does_not_invent_lower_difficulties(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "expert-events.json").write_text("{}")
            with self.assertRaises(ValueError):
                stage_chart(folder, "hard")


if __name__ == "__main__":
    unittest.main()
