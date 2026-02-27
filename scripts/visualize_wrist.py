import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

RIGHT_WRIST = 16
LEFT_WRIST = 15

def get_wrist_xy(frames, idx):
    out = []
    for fr in frames:
        lms = fr.get("landmarks")
        if lms is None:
            out.append((np.nan, np.nan))
        else:
            out.append((lms[idx]["x"], lms[idx]["y"]))
    return np.array(out, dtype=np.float32)

def main(pose_json, metrics_json):
    pose = json.loads(Path(pose_json).read_text(encoding="utf-8"))
    metrics = json.loads(Path(metrics_json).read_text(encoding="utf-8"))

    side = metrics["handedness_guess"]
    wrist_idx = RIGHT_WRIST if side == "right" else LEFT_WRIST

    xy = get_wrist_xy(pose["frames"], wrist_idx)
    rel = metrics["release_frame_idx"]

    plt.figure(figsize=(10, 4))
    plt.plot(xy[:, 0], label="wrist x")
    plt.axvline(rel, linestyle="--", label="release frame")
    plt.legend()
    plt.title("Wrist X trajectory + release frame")
    plt.xlabel("Frame")
    plt.ylabel("Normalized X")
    plt.tight_layout()
    plt.show()

# ✅ 在这里写死路径
POSE_JSON_PATH = "data/poses/pitch_pose.json"
METRICS_JSON_PATH = "data/metrics/pitch_metrics.json"

# 直接执行
main(POSE_JSON_PATH, METRICS_JSON_PATH)