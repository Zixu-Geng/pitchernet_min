import json
from pathlib import Path
import cv2
import mediapipe as mp
from tqdm import tqdm

mp_pose = mp.solutions.pose

def infer(video_path: str, out_json: str, min_det_conf=0.5, min_track_conf=0.5):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    results = {
        "video_path": video_path,
        "fps": float(fps),
        "frames": []
    }

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        enable_segmentation=False,
        min_detection_confidence=min_det_conf,
        min_tracking_confidence=min_track_conf
    ) as pose:
        pbar = tqdm(total=frames if frames > 0 else None, desc="Infer pose")
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            out = pose.process(rgb)

            if out.pose_landmarks is None:
                results["frames"].append({"frame_idx": i, "landmarks": None})
            else:
                lms = []
                for lm in out.pose_landmarks.landmark:
                    lms.append({"x": lm.x, "y": lm.y, "z": lm.z, "vis": lm.visibility})
                results["frames"].append({"frame_idx": i, "landmarks": lms})

            i += 1
            pbar.update(1)
        pbar.close()

    cap.release()

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Wrote pose to {out_json}")

# 👉 直接在这里指定路径
VIDEO_PATH = "data/videos/pitch.mp4"
OUTPUT_JSON_PATH = "data/poses/pitch_pose.json"

# 运行推理
infer(VIDEO_PATH, OUTPUT_JSON_PATH)