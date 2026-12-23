"""End-to-end check on a synthetic apartment with two identical sinks. Takes several minutes. Needs gcc.

Run: python -m unittest tests.test_keyframe_lab -v
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

SINK_K, SINK_B = np.array([3.0, 0.0, 1.0]), np.array([6.7, 6.0, 1.0])


@unittest.skipUnless(shutil.which("gcc"), "gcc is needed to render the synthetic apartment")
class KeyframeLabTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from make_synthetic_home import Home, _rot, record, wander

        from keyframe_lab.__main__ import run

        d = Path(tempfile.mkdtemp())
        cls.day = record(Home(), d / "map.zip", "Map", 1)
        record(Home(), d / "a.zip", "Night", 2, night=True)
        record(Home(), d / "b.zip", "Reverse", 5, reverse=True)
        cls.test = record(Home(), d / "c.zip", "Test", 31, route=wander(31), pace=0.8, turn=70)
        cls.rot = staticmethod(_rot)
        cls.zip = d / "map.zip"
        cls.r = run([d / n for n in ("map.zip", "a.zip", "b.zip", "c.zip")], d / "report", log=lambda *_: None)

    def sees(self, walk, i, sink):
        R, p = self.rot(walk["yaw"][i], walk["pitch"][i]), walk["P"][i]
        c = (sink - p) @ R
        same_room = (p[1] < 3.6) == (sink[1] < 3.6)
        return c[2] > 0.3 and abs(c[0] / c[2]) < 0.65 and abs(c[1] / c[2]) < 0.37 and np.linalg.norm(c) < 4 and same_room

    def test_bathroom_sink_is_never_even_compared_from_the_kitchen(self):
        frames, checked = self.day["frames"], 0
        for out in self.r["rows"]["simple"] + self.r["rows"]["timer"]:
            for t, ks in out.compared_ids:
                i = min(int(round((t - self.r["walk"].t[0]) * 30)), len(self.test["P"]) - 1)
                if not self.sees(self.test, i, SINK_K):
                    continue
                checked += 1
                for k in ks:
                    self.assertFalse(self.sees(self.day, frames[k], SINK_B), "compared a photo of the other sink")
        self.assertGreater(checked, 10, "the test walk never looked at the kitchen sink")

    def test_never_in_the_wrong_room(self):
        # Slow drift between looks is allowed to reach a few tens of cm. A wrong room would be metres off.
        for out in self.r["rows"]["simple"]:
            self.assertLess(out.errors.max(), 1.0)

    def test_fewer_photos_than_a_timer(self):
        b = self.r["best"]
        self.assertIsNotNone(b["simple"])
        if b["timer"]:
            self.assertLess(b["simple"].looks_per_min, b["timer"].looks_per_min)

    def test_old_pipeline_still_opens_the_zip(self):
        from reconstruct.bundle import load_capture_bundle

        self.assertGreater(len(load_capture_bundle(self.zip).keyframes), 100)


if __name__ == "__main__":
    unittest.main()
