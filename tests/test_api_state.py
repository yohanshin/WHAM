import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

import wham_api
from lib.models.preproc.detector import DetectionModel


class TestVideoState(unittest.TestCase):
    @patch.object(wham_api, "_run_global", True)
    @patch.object(wham_api, "SLAMModel", create=True)
    @patch.object(wham_api, "load_video")
    def test_global_then_local(self, load_video, slam_model):
        api = wham_api.WHAM_API.__new__(wham_api.WHAM_API)
        api.detector = DetectionModel.__new__(DetectionModel)
        api.detector.initialize_tracking()
        api.slam = None
        api.wham_inference = Mock(return_value={})
        api.extractor = Mock()
        api.extractor.run.return_value = {}
        api.detector.process = Mock(return_value={})
        seen = []

        def track(*args):
            seen.append(api.detector.frame_id)
            api.detector.frame_id += 1

        api.detector.track = track
        cap = Mock()
        cap.read.side_effect = [(True, None), (False, None)] * 2
        load_video.return_value = cap, 30, 1, 640, 480
        slam_model.return_value.process.return_value = np.ones((1, 7))
        with TemporaryDirectory() as first, TemporaryDirectory() as second:
            api("first.mp4", output_dir=first, run_global=True)
            _, _, local = api("second.mp4", output_dir=second, run_global=False)

        self.assertEqual(seen, [0, 0])
        slam_model.return_value.track.assert_called_once()
        np.testing.assert_array_equal(local, [[0., 0., 0., 1., 0., 0., 0.]])
