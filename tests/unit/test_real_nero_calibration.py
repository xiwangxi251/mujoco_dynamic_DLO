import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from panda_cable_grasp.real_nero.calibration import (
    BoardSpec, detect_charuco_pose, load_archived_session,
    render_verification_montage, solve_handeye,
)

ROOT = Path(r'C:\Users\27642\Desktop\mujoco')
SESSION = ROOT / '真机/NERO_D436顶视标定_20261202/NERO_D436顶视标定_20261202/questarm_deploy/calib/top_20260922_184510'
REFERENCE = ROOT / '真机/calib_check/top_D436_extrinsics.json'
OUTPUT = ROOT / 'outputs/tmp/real_nero_stage3/offline_test'


def transform(r, t):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_rotvec(r).as_matrix()
    result[:3, 3] = t
    return result


def difference(a, b):
    return (np.linalg.norm(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).as_rotvec()) * 180 / np.pi,
            np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000)


@pytest.mark.parametrize('mode', ['eye_to_hand', 'eye_in_hand'])
@pytest.mark.parametrize('noise', [0, 0.0001])
def test_synthetic(mode, noise):
    rng = np.random.default_rng(241)
    X = transform([0.3, -0.4, 0.2], [0.3, -0.1, 0.5])
    Q = transform([-0.1, 0.3, 0.25], [0.05, 0.04, 0.3])
    samples = []
    for _ in range(16):
        bg = transform(rng.normal(0, .65, 3), rng.uniform(-.4, .4, 3))
        ct = np.linalg.inv(X) @ bg @ Q if mode == 'eye_to_hand' else np.linalg.inv(bg @ X) @ Q
        if noise:
            ct = ct @ transform(rng.normal(0, noise, 3), rng.normal(0, noise, 3))
        samples.append({'T_bg': bg, 'T_ct': ct})
    result = solve_handeye(samples, mode)
    rot, trans = difference(result['T'], X)
    assert rot < (0.03 if noise else 1e-6)
    assert trans < (0.3 if noise else 1e-5)
    assert result['leave_one_out']['translation_max_mm'] < (1 if noise else 1e-5)


def test_validation_and_detection():
    assert BoardSpec().squares == (9, 6)
    assert detect_charuco_pose(np.zeros((200, 300, 3), np.uint8), np.eye(3), BoardSpec()) == (0, None, None)
    with pytest.raises(ValueError):
        solve_handeye([{'T_bg': np.eye(4), 'T_ct': np.eye(4)}] * 5)
    with pytest.raises(ValueError):
        solve_handeye([], 'bad')


def test_archive_regression():
    samples = load_archived_session(SESSION)
    assert len(samples) == 18
    result = solve_handeye(samples)
    reference = np.asarray(json.loads(REFERENCE.read_text(encoding='utf-8'))['T_base_cam'])
    rot, trans = difference(result['T'], reference)
    path = render_verification_montage(samples, result['T'], 'eye_to_hand', OUTPUT / 'montage.jpg')
    print('\narchive comparison: rotation %.6f deg, translation %.6f mm' % (rot, trans))
    print('consistency:', result['consistency'])
    print('leave-one-out:', result['leave_one_out'])
    print('montage:', path)
    assert path.is_file()
    assert rot < .2
    assert trans < 1.0

