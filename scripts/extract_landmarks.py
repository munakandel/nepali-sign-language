"""Extract MediaPipe hand landmarks from every video in data/manifest.json.

For each video, samples up to MAX_FRAMES frames evenly from the middle part
(the start and end usually show the hand moving into and out of the sign),
runs MediaPipe Hands, and saves the 21 (x, y, z) points per detected hand.

Output: data/landmarks.npz with arrays X (n, 21, 3), video (n,), handed (n,).
"""
import json
import sys
from multiprocessing import Pool

import cv2
import mediapipe as mp
import numpy as np

MAX_FRAMES = 20
KEEP = (0.15, 0.85)  # middle 70% of each clip
WIDTH = 480

_hands = None


def _init():
    global _hands
    _hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
                                      model_complexity=1, min_detection_confidence=0.5)


def process(args):
    vid, path = args
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        return vid, [], []
    lo, hi = int(n * KEEP[0]), max(int(n * KEEP[1]), int(n * KEEP[0]) + 1)
    idxs = np.unique(np.linspace(lo, hi - 1, min(MAX_FRAMES, hi - lo)).astype(int))
    pts, hand = [], []
    wanted, i = set(int(x) for x in idxs), -1
    last = max(wanted)
    while i < last:
        ok = cap.grab()          # decode in order: much faster than seeking
        i += 1
        if not ok:
            break
        if i not in wanted:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        h, w = frame.shape[:2]
        if w > WIDTH:
            frame = cv2.resize(frame, (WIDTH, int(h * WIDTH / w)))
        res = _hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0].landmark
            pts.append([[p.x, p.y, p.z] for p in lm])
            hand.append(res.multi_handedness[0].classification[0].label)
    cap.release()
    return vid, pts, hand


if __name__ == "__main__":
    items = json.load(open("data/manifest.json"))
    jobs = list(enumerate(i["path"] for i in items))
    X, V, H, done = [], [], [], 0
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4, initializer=_init) as pool:
        for vid, pts, hand in pool.imap_unordered(process, jobs, chunksize=2):
            X += pts; V += [vid] * len(pts); H += hand
            done += 1
            if done % 50 == 0:
                print(f"{done}/{len(jobs)} videos, {len(X)} hands", flush=True)
    np.savez_compressed("data/landmarks.npz", X=np.array(X, np.float32), video=np.array(V), handed=np.array(H))
    print(f"done: {len(X)} hand detections from {len(set(V))}/{len(jobs)} videos")
