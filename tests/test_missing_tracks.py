import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from lib.models.preproc.detector import DetectionModel
from lib.vis import run_vis


class MissingTracksTest(unittest.TestCase):
    def test_no_detections(self):
        detector = DetectionModel.__new__(DetectionModel)
        detector.initialize_tracking()
        with self.assertWarnsRegex(UserWarning, 'visible joints'):
            self.assertEqual(detector.process(30), {})

    def test_only_short_tracks(self):
        detector = DetectionModel.__new__(DetectionModel)
        detector.initialize_tracking()
        detector.tracking_results.update(
            id=[1, 2], frame_id=[0, 0], keypoints=np.ones((2, 17, 3)))
        with self.assertWarnsRegex(UserWarning, 'checked 2'):
            self.assertEqual(detector.process(30), {})

    def test_global_panel_only_shows_observed_frames(self):
        track = dict(frame_ids=np.array([1, 3]), verts=np.zeros((2, 3, 3)),
                     pose_world=np.zeros((2, 72)), betas=np.zeros((2, 10)),
                     trans_world=np.zeros((2, 3)))
        for results in ({}, {7: track}):
            with self.subTest(subjects=len(results)), \
                    patch.object(run_vis.cv2, 'VideoCapture') as capture, \
                    patch.object(run_vis.imageio, 'get_writer') as writer, \
                    patch.object(run_vis, 'Renderer') as renderer, \
                    patch.object(run_vis, 'get_global_cameras') as cameras:
                image = np.full((4, 6, 3), 10, dtype=np.uint8)
                capture.return_value.read.side_effect = [(True, image)] * 5 + [(False, None)]
                capture.return_value.get.return_value = 5
                smpl = MagicMock()
                smpl.get_output.return_value.vertices = torch.zeros(2, 3, 3)
                cameras.return_value = torch.zeros(2, 3, 3), torch.zeros(2, 3), None
                renderer.return_value.render_mesh.return_value = image
                renderer.return_value.render_with_ground.return_value = np.zeros_like(image)

                run_vis.run_vis_on_demo(SimpleNamespace(DEVICE='cpu'), 'clip', results, '.', smpl)

                calls = writer.return_value.append_data.call_args_list
                self.assertEqual(len(calls), 5)
                for i, call in enumerate(calls):
                    frame = call[0][0]
                    self.assertEqual(frame.shape, (4, 12, 3))
                    np.testing.assert_array_equal(frame[:, :6], image)
                    expected = 0 if results and i in (1, 3) else 255
                    np.testing.assert_array_equal(frame[:, 6:], expected)
