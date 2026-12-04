"""Decide which letter each ambiguously named clip shows.

The close-up signers (S7, S8, S10, S11, S12) named some letter pairs with
spellings that don't say which is which (D/DA for ड/द, T/TA, N/NA, THA/THH,
DHA/DHHA, SHA/SHHA). For each signer and pair, the current model scores both
clips and the assignment with the higher total probability is kept. These clips
are used for training only, never for scoring accuracy.
Reads data/manifest.json + data/landmarks.npz + data/aspect.json + web/model.json;
writes the chosen letters back into data/manifest.json (field resolved=true)."""
import itertools, json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from labels import INDEX
from train import normalize_many, to_pixels

items = json.load(open("data/manifest.json"))
d = np.load("data/landmarks.npz"); aspect = json.load(open("data/aspect.json"))
m = json.load(open("web/model.json"))
layers = [(np.array(L["W"]), np.array(L["b"])) for L in m["layers"]]
col = {c["letter"]: i for i, c in enumerate(m["classes"])}

def probs(P, left):
    a = normalize_many(P, left)
    for k, (W, b) in enumerate(layers):
        a = a @ W + b
        if k < len(layers) - 1: a = np.maximum(a, 0)
    e = np.exp(a - a.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

frames = defaultdict(list)
for p, v, h in zip(d["X"], d["video"], d["handed"]):
    frames[int(v)].append((to_pixels(p, aspect[int(v)]), h == "Left"))
groups = defaultdict(list)
for i, it in enumerate(items):
    if it["amb"] and frames[i]:
        groups[(it["signer"], tuple(it["amb"]))].append(i)
report = []
for (signer, pair), vids in sorted(groups.items()):
    score = {}
    for v in vids:
        P = np.array([f[0] for f in frames[v]]); L = np.array([f[1] for f in frames[v]])
        pr = probs(P, L).mean(0)
        score[v] = {l: np.log(pr[col[l]] + 1e-9) for l in pair}
    best = max(itertools.permutations(pair, len(vids)) if len(vids) <= 2 else [],
               key=lambda perm: sum(score[v][l] for v, l in zip(vids, perm)), default=None)
    if best is None:
        continue
    for v, l in zip(vids, best):
        items[v]["letter"] = l; items[v]["resolved"] = True
        report.append(f"{signer} {os.path.basename(items[v]['path'])} -> {l}")
json.dump(items, open("data/manifest.json", "w"), ensure_ascii=False, indent=0)
print(len(report), "clips resolved"); print("\n".join(report))
