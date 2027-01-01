import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from lib.data.datasets.dataset_custom import CustomDataset, convert_dpvo_to_cam_angvel


def make_track(frame_ids):
    n = len(frame_ids)
    track = {'frame_id': np.array(frame_ids)}
    for prefix in ('', 'flipped_'):
        track[prefix + 'keypoints'] = np.ones((n, 17, 3), dtype=np.float32)
        track[prefix + 'bbox'] = np.tile([160., 120., 1.], (n, 1))
        track[prefix + 'features'] = torch.zeros(n, 4)
        for key in ('init_global_orient', 'init_body_pose', 'init_betas'):
            track[prefix + key] = None
    return track


class TrackCameraMotionTest(unittest.TestCase):
    @patch('lib.data.datasets.dataset_custom.build_body_model')
    def test_camera_motion_uses_source_frames_for_each_track(self, build_model):
        build_model.return_value.get_output.return_value = SimpleNamespace(
            joints=torch.zeros(1, 17, 3),
            full_pose=torch.eye(3).repeat(1, 24, 1, 1),
            global_orient=torch.eye(3).view(1, 1, 3, 3),
        )
        # Vary the rotation rate so a shifted track cannot match the clip prefix.
        half_angle = np.arange(8) ** 2 * 0.01
        slam = np.zeros((8, 7))
        slam[:, 5] = np.sin(half_angle)
        slam[:, 6] = np.cos(half_angle)
        tracks = {1: make_track(range(8)), 4: make_track([2, 3, 5, 7])}
        dataset = CustomDataset(SimpleNamespace(DEVICE='cpu'), tracks, slam, 320, 240, 30)
        motion = convert_dpvo_to_cam_angvel(slam, 30)

        for index in range(len(dataset)):
            for flip in (False, True):
                with self.subTest(index=index, flip=flip):
                    batch = dataset.load_data(index, flip)
                    cam_angvel, frame_ids = batch[6:8]
                    np.testing.assert_array_equal(frame_ids, tracks[batch[0]]['frame_id'])
                    expected = motion[frame_ids].unsqueeze(0)
                    torch.testing.assert_close(cam_angvel, expected)
