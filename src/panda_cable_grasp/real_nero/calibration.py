"""Offline hand-eye calibration. Transforms use T_destination_source conventions.

Samples are mappings containing T_bg (base <- TCP) and T_ct (camera <- board).
The loader also supplies images and intrinsics for verification.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class BoardSpec:
    squares: tuple = (9, 6)
    dictionary: str = 'DICT_4X4_50'
    square_length_m: float = 0.030988
    marker_length_m: float = 0.023241

    @classmethod
    def from_json(cls, path):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        return cls(tuple(data.get('squares', (9, 6))),
                   data.get('dict', data.get('dictionary', 'DICT_4X4_50')),
                   data.get('square_length_m', 0.030988),
                   data.get('marker_length_m', 0.023241))

    def board(self):
        if len(self.squares) != 2 or min(self.squares) < 2 or not (0 < self.marker_length_m < self.square_length_m):
            raise ValueError('Invalid ChArUco board dimensions')
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        return cv2.aruco.CharucoBoard(tuple(self.squares), self.square_length_m, self.marker_length_m, dictionary)


def _intrinsics(intrinsics):
    if isinstance(intrinsics, dict):
        if 'K' in intrinsics:
            K = np.asarray(intrinsics['K'], dtype=float).reshape(3, 3)
        else:
            K = np.array([[intrinsics['fx'], 0, intrinsics['cx']],
                          [0, intrinsics['fy'], intrinsics['cy']], [0, 0, 1]], dtype=float)
        dist = np.asarray(intrinsics.get('coeffs') or intrinsics.get('dist') or [0]*5, dtype=float)
    else:
        K, dist = np.asarray(intrinsics, dtype=float).reshape(3, 3), np.zeros(5)
    return K, dist


def detect_charuco_pose(bgr, intrinsics, board_spec, min_corners=12):
    """Return (number of corners, T_cam_board or None, RMS reprojection px or None)."""
    board = board_spec.board()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    n = 0 if ids is None else len(ids)
    if n < max(4, min_corners):
        return n, None, None
    points = np.asarray(board.getChessboardCorners(), dtype=float)[np.asarray(ids).ravel()]
    image_points = np.asarray(corners, dtype=float).reshape(-1, 2)
    K, dist = _intrinsics(intrinsics)
    ok, r, t = cv2.solvePnP(points, image_points, K, dist)
    if not ok:
        return n, None, None
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(r)[0]
    T[:3, 3] = t.ravel()
    projected = cv2.projectPoints(points, r, t, K, dist)[0].reshape(-1, 2)
    return n, T, float(np.sqrt(np.mean(np.sum((projected - image_points)**2, axis=1))))


def _transform(value):
    T = np.asarray(value, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]) or not np.allclose(T[:3,:3].T @ T[:3,:3], np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(T[:3,:3]), 1, atol=1e-5):
        raise ValueError('Expected a finite rigid 4x4 transform')
    return T


def _pack(T):
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def _unpack(x):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()
    T[:3, 3] = x[3:]
    return T


def _mean(Ts):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_matrix(np.array([t[:3, :3] for t in Ts])).mean().as_matrix()
    T[:3, 3] = np.mean([t[:3, 3] for t in Ts], axis=0)
    return T


def _products(bg, ct, X, mode):
    return [(np.linalg.inv(a) if mode == 'eye_to_hand' else a) @ X @ b for a, b in zip(bg, ct)]


def _fit(bg, ct, mode):
    # Park solves A X = X B for the relative motions.
    A = [np.linalg.inv(a) for a in bg] if mode == 'eye_to_hand' else bg
    B = [np.linalg.inv(b) for b in ct] if mode == 'eye_to_hand' else ct
    pairs = []
    M = np.zeros((3, 3))
    for i in range(len(A)):
        for j in range(i + 1, len(A)):
            if mode == 'eye_to_hand':
                da, db = np.linalg.inv(A[i]) @ A[j], np.linalg.inv(B[i]) @ B[j]
            else:
                da, db = np.linalg.inv(A[j]) @ A[i], B[j] @ np.linalg.inv(B[i])
            pairs.append((da, db))
            M += np.outer(Rotation.from_matrix(da[:3, :3]).as_rotvec(), Rotation.from_matrix(db[:3, :3]).as_rotvec())
    if np.linalg.matrix_rank(M, tol=1e-9) < 2:
        raise ValueError('Insufficient rotational diversity for hand-eye calibration')
    U, _, Vt = np.linalg.svd(M)
    R = Vt.T @ np.diag([1, 1, np.linalg.det(Vt.T @ U.T)]) @ U.T
    C = np.vstack([a[:3, :3] - np.eye(3) for a, b in pairs])
    if np.linalg.matrix_rank(C, tol=1e-9) < 3:
        raise ValueError('Insufficient motion diversity for translation')
    t = np.linalg.lstsq(C, np.hstack([R @ b[:3, 3] - a[:3, 3] for a, b in pairs]), rcond=None)[0]
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = R, t
    if mode == 'eye_to_hand':
        X = np.linalg.inv(X)
    Q = _mean(_products(bg, ct, X, mode))
    def residual(x):
        X1, Q1 = _unpack(x[:6]), _unpack(x[6:])
        values = []
        for q in _products(bg, ct, X1, mode):
            values.extend(q[:3, 3] - Q1[:3, 3])
            values.extend(Rotation.from_matrix(Q1[:3, :3].T @ q[:3, :3]).as_rotvec())
        return values
    result = least_squares(residual, np.r_[_pack(X), _pack(Q)], method='lm', xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=1000)
    if not result.success:
        raise RuntimeError('Hand-eye refinement failed: ' + result.message)
    return _unpack(result.x[:6]), _unpack(result.x[6:])


def _errors(Qs, Q):
    trans = np.array([np.linalg.norm(q[:3, 3] - Q[:3, 3]) * 1000 for q in Qs])
    rot = np.array([np.linalg.norm(Rotation.from_matrix(Q[:3, :3].T @ q[:3, :3]).as_rotvec()) * 180 / np.pi for q in Qs])
    return {'translation_mean_mm': float(trans.mean()), 'translation_max_mm': float(trans.max()),
            'rotation_mean_deg': float(rot.mean()), 'rotation_max_deg': float(rot.max())}


def solve_handeye(samples, mode='eye_to_hand'):
    """Return transform, consistency metrics and leave-one-out prediction errors.

    Leave-one-out predicts the omitted constant board pose using transforms fitted
    on the remaining samples; errors are against that fit's constant pose.
    """
    if mode not in ('eye_to_hand', 'eye_in_hand'):
        raise ValueError('Unknown hand-eye mode')
    if len(samples) < 4:
        raise ValueError('At least four poses are required for leave-one-out')
    bg = [_transform(p['T_bg']) for p in samples]
    ct = [_transform(p['T_ct']) for p in samples]
    X, Q = _fit(bg, ct, mode)
    held, refs = [], []
    for i in range(len(bg)):
        train_bg = bg[:i] + bg[i+1:]
        train_ct = ct[:i] + ct[i+1:]
        xi, qi = _fit(train_bg, train_ct, mode)
        held.append(_products([bg[i]], [ct[i]], xi, mode)[0])
        refs.append(qi)
    individual = [_errors([a], b) for a, b in zip(held, refs)]
    loo = {}
    for axis in ('translation', 'rotation'):
        unit = 'mm' if axis == 'translation' else 'deg'
        values = [v[f'{axis}_mean_{unit}'] for v in individual]
        loo[f'{axis}_mean_{unit}'] = float(np.mean(values))
        loo[f'{axis}_max_{unit}'] = float(np.max(values))
    return {'T': X, 'consistency': _errors(_products(bg, ct, X, mode), Q), 'leave_one_out': loo}


def load_archived_session(session_dir, board_spec=None, min_corners=12):
    """Load P*/frame.npz + pose.json; also accepts T_bg and intrinsics in JSON.

    A session-level board_spec_used.json or board_spec.json overrides defaults.
    An undetected image raises ValueError rather than silently dropping a sample.
    """
    root = Path(session_dir)
    spec_path = next((root / n for n in ('board_spec_used.json', 'board_spec.json') if (root / n).exists()), None)
    spec = board_spec if board_spec is not None else (BoardSpec.from_json(spec_path) if spec_path else BoardSpec())
    samples = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and (p / 'pose.json').exists()):
        meta = json.loads((folder / 'pose.json').read_text(encoding='utf-8'))
        with np.load(folder / 'frame.npz', allow_pickle=False) as z:
            image = z['bgr'].copy()
            frame_meta = json.loads(str(z['meta'])) if 'meta' in z else {}
        intr = frame_meta.get('intrinsics', meta.get('intrinsics', meta.get('frame_meta', {}).get('intrinsics')))
        if intr is None:
            raise ValueError(f'{folder.name}: missing intrinsics')
        if 'T_bg' in meta:
            bg = _transform(meta['T_bg'])
        else:
            pose = meta['tcp_pose']
            bg = np.eye(4)
            bg[:3, :3] = Rotation.from_quat(pose['orientation']).as_matrix()
            bg[:3, 3] = pose['position']
        n, ct, error = detect_charuco_pose(image, intr, spec, min_corners=min_corners)
        if ct is None:
            raise ValueError(f'{folder.name}: only {n} corners or PnP failed')
        samples.append({'label': meta.get('label', folder.name), 'T_bg': bg, 'T_ct': ct,
                        'bgr': image, 'intrinsics': intr, 'corners': n, 'reprojection_rms_px': error})
    if not samples:
        raise ValueError(f'No calibration samples in {root}')
    return samples


def render_verification_montage(samples, T_solved, mode, out_path):
    """Project fitted board origin (red) and detected board origin (green)."""
    if mode not in ('eye_to_hand', 'eye_in_hand') or not samples:
        raise ValueError('Invalid mode or empty samples')
    X = _transform(T_solved)
    bg = [_transform(p['T_bg']) for p in samples]
    ct = [_transform(p['T_ct']) for p in samples]
    Q = _mean(_products(bg, ct, X, mode))
    tiles = []
    for p, a, b in zip(samples, bg, ct):
        predicted = np.linalg.inv(X) @ a @ Q if mode == 'eye_to_hand' else np.linalg.inv(a @ X) @ Q
        img = p['bgr'].copy()
        K, dist = _intrinsics(p['intrinsics'])
        for pose, color in ((predicted, (0, 0, 255)), (b, (0, 255, 0))):
            if pose[2, 3] > 0:
                uv = cv2.projectPoints(np.zeros((1, 3)), np.zeros(3), pose[:3, 3], K, dist)[0].reshape(2)
                cv2.drawMarker(img, tuple(np.round(uv).astype(int)), color, cv2.MARKER_CROSS, 18, 2)
        cv2.putText(img, str(p.get('label', '')), (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
        tiles.append(cv2.resize(img, (480, 360)))
    rows = []
    for i in range(0, len(tiles), 4):
        chunk = tiles[i:i+4]
        chunk += [np.full((360, 480, 3), 255, np.uint8) for _ in range(4-len(chunk))]
        rows.append(np.hstack(chunk))
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), np.vstack(rows)):
        raise OSError(f'Could not write {path}')
    return path
