"""Save test frames with the Python model's answers, for check_web_model.mjs."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from train import normalize_many

m = json.load(open("web/model.json"))
d = np.load("data/landmarks.npz")
idx = np.random.default_rng(1).choice(len(d["X"]), 300, replace=False)
P, left = d["X"][idx], d["handed"][idx] == "Left"
a = normalize_many(P, left)
for k, L in enumerate(m["layers"]):
    a = a @ np.array(L["W"]) + np.array(L["b"])
    if k < len(m["layers"]) - 1:
        a = np.maximum(a, 0)
e = np.exp(a - a.max(1, keepdims=True)); p = e / e.sum(1, keepdims=True)
cases = [{"points": P[i].tolist(), "left": bool(left[i]), "python_letter": m["classes"][int(p[i].argmax())]["letter"],
          "python_prob": float(p[i].max())} for i in range(len(P))]
os.makedirs("results", exist_ok=True)
json.dump(cases, open("results/web_check_cases.json", "w"))
print(len(cases), "cases written")
