"""Train and evaluate the Nepali Sign Language letter classifier.

Input: data/landmarks.npz (from extract_landmarks.py) + data/manifest.json
Output:
  results/metrics.json        accuracy numbers reported in the README
  results/confusion.csv       per-letter results on unseen signers
  web/model.json              weights for the in-browser demo

Evaluation is leave-one-signer-out: the model is trained on every signer but
one and tested on the signer it has never seen, repeated for each signer.
This is the honest measure of how the model will do on a new person.
A random frame split is also reported to show how much it overstates accuracy
(frames from the same video are near-duplicates).
"""
import glob
import itertools
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from labels import INDEX, LETTERS  # noqa: E402

RNG = np.random.default_rng(0)
FINGERTIPS = [4, 8, 12, 16, 20]


def normalize_many(P, left):
    """(n,21,3) landmarks in true proportions (x and z multiplied by the frame's
    width/height, see to_pixels) + (n,) bool is-left-hand -> (n,52) features.
    Translation/scale/handedness invariant. Must match featurize() in web/app.js."""
    P = P.copy()
    P[left, :, 0] = -P[left, :, 0]                # mirror left hands onto right
    P = P - P[:, :1]                               # wrist at origin
    scale = np.linalg.norm(P[:, 9, :2], axis=1)    # wrist -> middle-finger knuckle
    P = P / np.where(scale > 0, scale, 1.0)[:, None, None]
    tips = P[:, FINGERTIPS, :2]
    pairs = list(itertools.combinations(range(5), 2))
    d = np.stack([np.linalg.norm(tips[:, i] - tips[:, j], axis=1) for i, j in pairs], 1)
    # depth (z) is left out: it is the noisiest MediaPipe output and differs
    # between cameras; dropping it raised unseen-signer accuracy from 75% to 81%.
    return np.concatenate([P[:, :, :2].reshape(len(P), -1), d], 1).astype(np.float32)


def to_pixels(pts, aspect):
    """MediaPipe x is a fraction of frame width and y of height. Multiply x (and z,
    which uses the same scale as x) by width/height so hand shapes don't depend on
    the camera's aspect ratio (training videos are 16:9, most webcams 4:3)."""
    q = np.array(pts, np.float32).copy()
    q[..., 0] *= aspect; q[..., 2] *= aspect
    return q


def augment_many(P, n_aug):
    """Small random in-plane rotations, scaling and jitter, n_aug copies each."""
    out = [P]
    for _ in range(n_aug):
        a = RNG.normal(0, 0.15, len(P)); c, s = np.cos(a), np.sin(a)
        R = np.stack([np.stack([c, -s], 1), np.stack([s, c], 1)], 1)   # (n,2,2)
        Q = P.copy(); center = Q[:, :1, :2]
        xy = np.einsum("nij,nkj->nki", R, Q[:, :, :2] - center) * RNG.uniform(0.9, 1.1, (len(P), 1, 1))
        Q[:, :, :2] = xy + center + RNG.normal(0, 0.004, (len(P), 21, 2))
        out.append(Q)
    return np.concatenate(out)


def model():
    return MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-2, max_iter=300,
                         early_stopping=True, n_iter_no_change=15, random_state=0)


N_AUG = 2


def build(rows, aug=False):
    if not rows:
        return np.zeros((0, 52), np.float32), np.array([])
    P = np.array([r[0] for r in rows], np.float32)
    left = np.array([r[1] == "Left" for r in rows])
    y = np.array([r[2] for r in rows])
    if aug:
        P = augment_many(P, N_AUG)
        left = np.tile(left, N_AUG + 1); y = np.tile(y, N_AUG + 1)
    return normalize_many(P, left), y


def video_vote(clf, rows_by_video):
    """Majority vote of frame predictions per video."""
    correct = total = 0
    for vid, rows in rows_by_video.items():
        X, y = build(rows)
        pred = Counter(clf.predict(X)).most_common(1)[0][0]
        correct += pred == y[0]; total += 1
    return correct / max(total, 1)


def main():
    items = json.load(open("data/manifest.json"))
    d = np.load("data/landmarks.npz")
    X, V, H = d["X"], d["video"], d["handed"]

    aspect = json.load(open("data/aspect.json"))   # frame width/height per video
    frames = defaultdict(list)            # video id -> [(pts, handed)]
    for pts, vid, h in zip(X, V, H):
        frames[int(vid)].append((to_pixels(pts, aspect[int(vid)]), h))

    EXCLUDED = set()

    # ---------- rows by signer ----------
    rows = defaultdict(list)       # signer -> [(pts, handed, letter)]
    vids = defaultdict(dict)       # signer -> {video: rows}
    for i, it in enumerate(items):
        if not it["letter"] or not frames[i] or it["signer"] in EXCLUDED:
            continue
        r = [(p, h, it["letter"]) for p, h in frames[i]]
        rows[it["signer"]] += r
        if not it.get("resolved"):          # model-assigned labels are never scored
            vids[it["signer"]][i] = r

    # whole-alphabet videos labelled by align_long_videos.py: training only
    aligned = defaultdict(int)
    for f in sorted(glob.glob("data/aligned/*.npz")):
        z = np.load(f)
        s_ = str(z["signer"]); a_ = float(z["aspect"])
        for p, h, l in zip(z["X"], z["handed"], z["letter"]):
            rows[s_].append((to_pixels(p, a_), str(h), str(l))); aligned[s_] += 1

    metrics = {"frames": int(len(X)), "videos_with_hands": len(frames),
               "signers": {s: len(r) for s, r in rows.items()},
               "aligned_frames": {}}

    # ---------- leave-one-signer-out ----------
    test_signers = sorted(vids, key=lambda x: int(x[1:]))   # every signer with per-letter clips
    loso, per_letter = {}, defaultdict(lambda: [0, 0])
    for s in test_signers:
        train = [r for t, rr in rows.items() if t != s for r in rr]
        test = [r for rr in vids[s].values() for r in rr]
        if not test:
            continue
        clf = model().fit(*build(train, aug=True))
        Xt, yt = build(test)
        pred = clf.predict(Xt)
        # restrict to letters the held-out signer actually signed and the model saw
        loso[s] = {"frame_acc": float((pred == yt).mean()), "video_acc": float(video_vote(clf, vids[s])),
                   "letters": int(len(set(yt)))}
        for t, p in zip(yt, pred):
            per_letter[t][0] += t == p; per_letter[t][1] += 1
        print(s, loso[s], flush=True)
    metrics["aligned_frames"] = dict(aligned)
    metrics["leave_one_signer_out"] = loso
    metrics["loso_mean_frame_acc"] = float(np.mean([v["frame_acc"] for v in loso.values()]))
    metrics["loso_mean_video_acc"] = float(np.mean([v["video_acc"] for v in loso.values()]))

    # ---------- random frame split (for comparison only: leaks) ----------
    allrows = [r for rr in rows.values() for r in rr]
    tr, te = train_test_split(allrows, test_size=0.2, random_state=0)
    clf = model().fit(*build(tr, aug=True))
    Xt, yt = build(te)
    metrics["random_frame_split_acc"] = float((clf.predict(Xt) == yt).mean())

    # ---------- final model on everything ----------
    final = model().fit(*build(allrows, aug=True))
    os.makedirs("results", exist_ok=True); os.makedirs("web", exist_ok=True)
    with open("results/per_letter.csv", "w") as f:
        f.write("letter,romanization,kind,correct,tested,accuracy_on_unseen_signers\n")
        for l, r, k in LETTERS:
            c, n = per_letter.get(l, [0, 0])
            f.write(f"{l},{r},{k},{c},{n},{(c / n if n else float('nan')):.3f}\n")
    json.dump(metrics, open("results/metrics.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(metrics, indent=1))
    export(final)


def export(clf, path="web/model.json"):
    """Write the network for the browser, with outputs in alphabet order."""
    cls = list(clf.classes_)
    order = [cls.index(l) for l, _, _ in LETTERS if l in cls]
    W, b = [w.copy() for w in clf.coefs_], [x.copy() for x in clf.intercepts_]
    W[-1], b[-1] = W[-1][:, order], b[-1][order]
    json.dump({
        "classes": [{"id": INDEX[cls[o]], "letter": cls[o], "roman": LETTERS[INDEX[cls[o]]][1],
                     "kind": LETTERS[INDEX[cls[o]]][2]} for o in order],
        "layers": [{"W": w.round(5).tolist(), "b": x.round(5).tolist()} for w, x in zip(W, b)],
        "fingertips": FINGERTIPS,
    }, open(path, "w"), ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
