import unittest

import numpy as np
from scipy.signal import medfilt

from lib.models.preproc.detector import DetectionModel


class TrackBoxFilterTest(unittest.TestCase):
    def test_filter_fits_each_track(self):
        detector = DetectionModel.__new__(DetectionModel)
        detector.initialize_tracking()
        tracks = detector.tracking_results
        for track_id, length in enumerate([29, 30, 37, 70]):
            for frame in range(length):
                x = 40 + frame + np.arange(17)
                y = 10 + 3 * np.arange(17)
                tracks['id'].append(track_id)
                tracks['frame_id'].append(frame)
                tracks['keypoints'].append(np.column_stack((x, y, np.ones(17))))

        # At 120 fps the normal 61-sample window would zero a 30-frame track.
        results = detector.process(fps=120)
        self.assertEqual(set(results), {1, 2, 3})
        for track_id, length, kernel in [(1, 30, 29), (2, 37, 37), (3, 70, 61)]:
            with self.subTest(length=length):
                boxes = results[track_id]['bbox']
                np.testing.assert_array_equal(results[track_id]['frame_id'], np.arange(length))
                np.testing.assert_array_equal(boxes[:, 0], medfilt(48. + np.arange(length), kernel))
                np.testing.assert_allclose(boxes[:, 2], 48 * 1.2 / 200)
