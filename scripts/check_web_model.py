"""Save test frames with the Python model's answers, for check_web_model.mjs."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import json as _j
from train import normalize_many, to_pixels

m = json.load(open("web/model.json"))
d = np.load("data/landmarks.npz")
idx = np.random.default_rng(1).choice(len(d["X"]), 300, replace=False)
asp = _j.load(open("data/aspect.json"))
A = np.array([asp[int(v)] for v in d["video"][idx]], np.float32)
P, left = d["X"][idx], d["handed"][idx] == "Left"
a = normalize_many(np.stack([to_pixels(p, x) for p, x in zip(P, A)]), left)
for k, L in enumerate(m["layers"]):
    a = a @ np.array(L["W"]) + np.array(L["b"])
    if k < len(m["layers"]) - 1:
        a = np.maximum(a, 0)
e = np.exp(a - a.max(1, keepdims=True)); p = e / e.sum(1, keepdims=True)
cases = [{"points": P[i].tolist(), "left": bool(left[i]), "aspect": float(A[i]), "python_letter": m["classes"][int(p[i].argmax())]["letter"],
          "python_prob": float(p[i].max())} for i in range(len(P))]
os.makedirs("results", exist_ok=True)
json.dump(cases, open("results/web_check_cases.json", "w"))
print(len(cases), "cases written")
