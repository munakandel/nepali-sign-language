"""Label the NSL23 videos that show a whole alphabet in one take.

Signers S3-S6 and S14 were recorded signing every letter in order in a single
video, with no per-letter labels. This script:

1. samples frames along the whole video and runs MediaPipe Hands on them;
2. scores every frame with the current model (web/model.json);
3. finds the best in-order alignment of the frames to the known letter
   sequence (dynamic programming, like aligning speech to a transcript);
4. keeps the middle 60% of each letter's segment as training frames.

Only the ORDER of letters comes from the model; the frames kept are the new
signer's own hand shapes, so the model learns from them. Videos whose
alignment looks unreliable are reported and skipped.

Usage: python scripts/align_long_videos.py <video> <consonant|vowel> <signer> [more videos...]
Writes data/aligned/<video name>.npz and prints a quality summary.
"""
import json
import os
import sys

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from labels import CONSONANTS, VOWELS, INDEX  # noqa: E402
from train import normalize_many, to_pixels  # noqa: E402
from extract_landmarks import open_video  # noqa: E402

STEP_S = 0.1          # sample a frame every 0.1 s
WIDTH = 480
FLOOR = 0.25          # mix with uniform so one bad frame can't break the alignment
KEEP = (0.2, 0.8)     # middle part of each letter segment


def load_model(path=os.environ.get("ALIGN_MODEL", "web/model.json")):
    m = json.load(open(path))
    layers = [(np.array(L["W"], np.float32), np.array(L["b"], np.float32)) for L in m["layers"]]
    ids = [c["id"] for c in m["classes"]]
    def predict(F):
        a = F
        for k, (W, b) in enumerate(layers):
            a = a @ W + b
            if k < len(layers) - 1:
                a = np.maximum(a, 0)
        e = np.exp(a - a.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
    return predict, ids


def extract(path, hands):
    cap, rot = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(round(fps * STEP_S)))
    pts, hand, t, i = [], [], [], -1
    aspect = None
    while True:
        ok = cap.grab(); i += 1
        if not ok:
            break
        if i % step:
            continue
        ok, fr = cap.retrieve()
        if not ok:
            continue
        if rot is not None:
            fr = cv2.rotate(fr, rot)
        h, w = fr.shape[:2]
        aspect = w / h
        if w > WIDTH:
            fr = cv2.resize(fr, (WIDTH, int(h * WIDTH / w)))
        r = hands.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        if r.multi_hand_landmarks:
            pts.append([[p.x, p.y, p.z] for p in r.multi_hand_landmarks[0].landmark])
            hand.append(r.multi_handedness[0].classification[0].label)
        else:
            pts.append(None); hand.append(None)
        t.append(i / fps)
    return pts, hand, np.array(t), aspect or 16 / 9


def align(logp, K, min_len=3):
    """Monotonic alignment of T frames to K letters in order (each letter at least
    min_len frames), with optional transition frames before, between and after.
    Standard HMM trick: each letter is a chain of min_len states, the last of
    which can repeat. logp: (T, K) log-score of frame t for the k-th letter.
    Returns (letter index per frame or -1 for transition, mean log-score)."""
    T = len(logp)
    gap = np.log((1 - FLOOR) * 0.2 + FLOOR / 49)  # a frame needs >20% for a letter to beat "transition"
    m = min_len
    # state layout: for k in 0..K-1: [gap_k, L_k_1 .. L_k_m], then gap_K
    S = K * (m + 1) + 1
    letter_of = np.full(S, -1)
    for k in range(K):
        letter_of[k * (m + 1) + 1: k * (m + 1) + 1 + m] = k
    preds = [[] for _ in range(S)]
    for k in range(K):
        g = k * (m + 1); first = g + 1; last = g + m
        preds[g].append(g)                       # gap stays
        preds[first].append(g)                   # gap -> letter
        if k > 0:
            preds[first].append(g - 1)           # previous letter's last state -> letter
        for j in range(first + 1, last + 1):
            preds[j].append(j - 1)               # walk the chain
        preds[last].append(last)                 # last state repeats
        nxt = g + m + 1                          # next gap (or final gap)
        preds[nxt].append(last)
    preds[S - 1].append(S - 1)
    NEG = -1e18
    E = np.where(letter_of[None, :] >= 0, logp[:, np.clip(letter_of, 0, None)], gap)   # (T, S)
    dp = np.full(S, NEG); dp[0] = E[0, 0]; dp[1] = E[0, 1]
    back = np.zeros((T, S), np.int32)
    for t in range(1, T):
        new = np.full(S, NEG)
        for s in range(S):
            ps = preds[s]
            j = int(np.argmax(dp[ps])); v = dp[ps[j]]
            if v > NEG / 2:
                new[s] = v + E[t, s]; back[t, s] = ps[j]
        dp = new
    end = max([S - 1, S - 2], key=lambda s: dp[s])
    if dp[end] <= NEG / 2:
        return np.full(T, -1), float("-inf")
    path = np.zeros(T, np.int32); s = end
    for t in range(T - 1, -1, -1):
        path[t] = s; s = back[t, s]
    return letter_of[path], float(dp[end] / T)


def main():
    args = sys.argv[1:]
    kind, signer, videos = args[1], args[2], [args[0]] + args[3:]
    seq = [l for l, _ in (CONSONANTS if kind == "consonant" else VOWELS)]
    predict, ids = load_model()
    col = [ids.index(INDEX[l]) for l in seq]
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
    os.makedirs("data/aligned", exist_ok=True)
    for path in videos:
        name = os.path.splitext(os.path.basename(path))[0]
        if os.path.exists(f"data/aligned/{name}.npz"):
            continue                                   # done in an earlier run
        pts, hand, t, aspect = extract(path, hands)
        have = [i for i, p in enumerate(pts) if p is not None]
        if len(have) < 3 * len(seq):
            print(f"SKIP {os.path.basename(path)}: hand found in only {len(have)} frames"); continue
        P = np.array([to_pixels(pts[i], aspect) for i in have], np.float32)
        left = np.array([hand[i] == "Left" for i in have])
        probs = predict(normalize_many(P, left))[:, col]
        logp = np.log((1 - FLOOR) * probs + FLOOR / 49)
        state, score = align(logp, len(seq))
        keep_idx, keep_lab, seg_conf, seg_len = [], [], [], []
        for k, l in enumerate(seq):
            seg = np.where(state == k)[0]
            seg_len.append(len(seg))
            if len(seg) == 0:
                continue
            seg_conf.append(float(probs[seg, k].mean()))
            a, b = int(len(seg) * KEEP[0]), max(int(len(seg) * KEEP[1]), int(len(seg) * KEEP[0]) + 1)
            keep_idx += list(seg[a:b]); keep_lab += [l] * (b - a)
        np.savez_compressed(f"data/aligned/{name}.npz", X=np.array([pts[have[i]] for i in keep_idx], np.float32),
                            handed=np.array([hand[have[i]] for i in keep_idx]), letter=np.array(keep_lab),
                            signer=signer, aspect=aspect)
        print(f"{name}: {len(t)} frames sampled, hand in {len(have)}; kept {len(keep_idx)}; "
              f"median letter length {np.median(seg_len):.0f} frames, shortest {min(seg_len)}; "
              f"mean model agreement {np.mean(seg_conf):.2f}; alignment score {score:.2f}", flush=True)


if __name__ == "__main__":
    main()
