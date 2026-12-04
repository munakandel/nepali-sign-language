"""List every usable NSL23 video with its signer and letter -> data/manifest.json
Usage: python scripts/build_manifest.py /path/to/NSL23"""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from labels import INDEX, parse

# Whole-alphabet clips (one take with every letter) need segmenting first.
SKIP = {"S3_NSL_Consonant_Prepared", "S3_NSL_Vowel_Prepared", "S3_NSL_Vowel_Unprepared_RealWorld",
        "S4_Vowel_Prepared", "S5_NSL_Vowel_Prepared", "S6_Vowel_Unprepared", "S14_NSL_Vowel_Unprepared"}

root = sys.argv[1] if len(sys.argv) > 1 else "../NSL23"
items, unknown = [], []
for d in sorted(os.listdir(root)):
    p = os.path.join(root, d)
    if not os.path.isdir(p) or d.startswith(".") or d in SKIP:
        continue
    for f in sorted(os.listdir(p)):
        fp = os.path.join(p, f)
        if not f.lower().endswith((".mov", ".mp4")):
            continue
        if d in INDEX:  # folders named by vowel; signer not recorded -> training only
            items.append(dict(path=fp, signer="V?", letter=d, amb=None, folder=d)); continue
        if d == "S2_NSL_Consonent_Bright_cropped" and f.startswith("S1_"):
            continue  # misfiled clip
        s, l, a = parse(fp)
        if l or a:
            items.append(dict(path=fp, signer=s, letter=l, amb=a, folder=d))
        else:
            unknown.append(f)
os.makedirs("data", exist_ok=True)
json.dump(items, open("data/manifest.json", "w"), ensure_ascii=False, indent=0)
print(f"{len(items)} videos; skipped unrecognized names: {unknown}")
