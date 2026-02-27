import cv2
from pathlib import Path
from tqdm import tqdm

def extract(video_path: str, out_dir: str, every_n: int = 1):
    vp = Path(video_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idx = 0
    saved = 0

    pbar = tqdm(total=total if total > 0 else None, desc="Extract frames")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % every_n == 0:
            cv2.imwrite(str(out / f"{idx:06d}.jpg"), frame)
            saved += 1
        idx += 1
        pbar.update(1)
    pbar.close()
    cap.release()
    print(f"Saved {saved} frames to {out}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--every_n", type=int, default=1)
    args = ap.parse_args()
    extract(args.video, args.out_dir, args.every_n)