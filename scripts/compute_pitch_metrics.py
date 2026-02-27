import json
import math
from pathlib import Path
import numpy as np

# MediaPipe Pose landmark indices
RIGHT_WRIST = 16
RIGHT_ELBOW = 14
RIGHT_ANKLE = 28
LEFT_WRIST  = 15
LEFT_ELBOW  = 13
LEFT_ANKLE  = 27

def _get_lm(frame, idx):
    lms = frame.get("landmarks")
    if lms is None:
        return None
    if idx < 0 or idx >= len(lms):
        return None
    lm = lms[idx]
    return np.array([lm["x"], lm["y"], lm["z"]], dtype=np.float32), float(lm.get("vis", 0.0))

def _pick_side(pose_frames):
    rv, lv = [], []
    for fr in pose_frames:
        r = _get_lm(fr, RIGHT_WRIST)
        l = _get_lm(fr, LEFT_WRIST)
        if r is not None:
            rv.append(r[1])
        if l is not None:
            lv.append(l[1])
    r_mean = float(np.mean(rv)) if rv else 0.0
    l_mean = float(np.mean(lv)) if lv else 0.0
    return ("right" if r_mean >= l_mean else "left")

def _smooth(x, win=5):
    if len(x) < win:
        return x
    k = win // 2
    y = []
    for i in range(len(x)):
        lo = max(0, i-k)
        hi = min(len(x), i+k+1)
        y.append(float(np.mean(x[lo:hi])))
    return y

def compute(pose_json: str, out_json: str, window=8):
    data = json.loads(Path(pose_json).read_text(encoding="utf-8"))
    fps = float(data.get("fps", 30.0))
    frames = data["frames"]

    side = _pick_side(frames)
    if side == "right":
        WRIST, ELBOW, ANKLE = RIGHT_WRIST, RIGHT_ELBOW, RIGHT_ANKLE
    else:
        WRIST, ELBOW, ANKLE = LEFT_WRIST, LEFT_ELBOW, LEFT_ANKLE

    wrist_xyz = []
    valid_idx = []
    for i, fr in enumerate(frames):
        w = _get_lm(fr, WRIST)
        if w is not None:
            wrist_xyz.append(w[0])
            valid_idx.append(i)

    if len(wrist_xyz) < 3:
        raise RuntimeError("Too few valid pose frames.")

    wrist_xyz = np.stack(wrist_xyz, axis=0)

    wx = wrist_xyz[:, 0]
    wy = wrist_xyz[:, 1]

    bx = int(np.argmax(wx))
    theta = np.arctan2(wy, wx)
    dtheta = np.diff(theta) * fps
    dtheta = np.concatenate([[0.0], dtheta], axis=0)
    dtheta_s = np.array(_smooth(dtheta.tolist(), win=5), dtype=np.float32)

    lo = max(0, bx - window)
    hi = min(len(dtheta_s), bx + window + 1)
    rel_local = int(np.argmax(np.abs(dtheta_s[lo:hi])) + lo)

    release_frame_idx = valid_idx[rel_local]

    w_rel, _ = _get_lm(frames[release_frame_idx], WRIST)
    e_rel, _ = _get_lm(frames[release_frame_idx], ELBOW)
    a_rel, _ = _get_lm(frames[release_frame_idx], ANKLE)

    lever = float(np.linalg.norm(w_rel - e_rel))
    omega = float(dtheta_s[rel_local])
    v_proxy = omega * lever
    extension = float(np.linalg.norm(w_rel - a_rel))

    out = {
        "pose_json": pose_json,
        "fps": fps,
        "handedness_guess": side,
        "release_frame_idx": int(release_frame_idx),
        "wrist_x_extreme_local_index": int(bx),
        "omega_proxy_rad_per_s": omega,
        "lever_arm_norm": lever,
        "velocity_proxy": v_proxy,
        "extension_norm": extension
    }

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote metrics to {out_json}")

# 🎯 在这里写入路径，不再用参数
POSE_JSON_PATH = "data/poses/pitch_pose.json"
OUTPUT_JSON_PATH = "data/metrics/pitch_metrics.json"
compute(POSE_JSON_PATH, OUTPUT_JSON_PATH)