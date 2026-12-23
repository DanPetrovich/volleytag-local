"""Verify the clock on the image itself, independently of any AI response."""

from pathlib import Path
import shutil
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from night_reader import sheet_filter


class SheetClock(unittest.TestCase):
    def test_all_sampling_rates_label_before_retiming(self):
        for rate in (2, 3, 4, 5):
            with self.subTest(rate=rate):
                text = sheet_filter(12.5, rate, 800, 450, 23, "2x6", rally="r3")
                self.assertIn(r"r3 %{pts\:flt\:12.5}", text)
                self.assertLess(text.index("drawtext="), text.index("fps="))
                self.assertTrue(text.endswith(f"fps={rate},scale=800:450,tile=2x6"))

    @unittest.skipUnless(shutil.which("ffmpeg"), "optional media test")
    def test_sampled_clock_matches_exact_source_frame(self):
        filters = subprocess.check_output(["ffmpeg", "-hide_banner", "-filters"], text=True)
        if "drawtext" not in filters:
            self.skipTest("ffmpeg has no drawtext")

        def first_frame(graph):
            return subprocess.check_output([
                "ffmpeg", "-v", "error", "-filter_threads", "1", "-f", "lavfi",
                "-i", "testsrc2=s=640x360:r=25:d=1", "-vf", graph, "-frames:v", "1",
                "-threads", "1", "-pix_fmt", "gray", "-f", "rawvideo", "-"
            ], stderr=subprocess.PIPE)

        # First selected frame numbers at 25 fps. The output grid calls all of them t=0.
        for rate, frame in ((2, 6), (3, 4), (4, 3), (5, 2)):
            with self.subTest(rate=rate):
                graph = sheet_filter(12.5, rate, 320, 180, 16, "1x1")
                stamp = f"{12.5+frame/25:.6f}"
                expected = (f"select='eq(n,{frame})',drawtext=text='{stamp}':"
                            "fontsize=32:x=6:y=6:fontcolor=white:box=1:boxcolor=black,"
                            "scale=320:180,tile=1x1")
                actual = first_frame(graph)
                self.assertEqual(len(actual), 320*180)
                self.assertTrue(actual == first_frame(expected), f"expected {stamp}")


if __name__ == "__main__":
    unittest.main()
