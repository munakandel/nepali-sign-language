"""List every NSL23 clip that shows ONE letter -> data/manifest.json
Usage: python scripts/build_manifest.py <dir with NSL_Consonant_Part_1..3 and NSL_Vowel>
Whole-alphabet videos (one take with every letter) are handled by align_long_videos.py."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from labels import INDEX, parse

root = sys.argv[1] if len(sys.argv) > 1 else "../NSL23"
items, skipped = [], []
for part in sorted(os.listdir(root)):
    pp = os.path.join(root, part)
    if not (os.path.isdir(pp) and part.startswith("NSL_")):
        continue
    for d in sorted(os.listdir(pp)):
        p = os.path.join(pp, d)
        if not os.path.isdir(p):
            continue
        files = [f for f in sorted(os.listdir(p)) if f.lower().endswith((".mov", ".mp4"))]
        if len(files) < 5:            # whole-alphabet takes
            skipped += files; continue
        for f in files:
            fp = os.path.join(p, f)
            s, l, a = parse(fp)
            if (l or a) and f.split("_")[0] == d.split("_")[0]:
                items.append(dict(path=fp, signer=s, letter=l, amb=a, folder=d))
            else:
                skipped.append(f)
os.makedirs("data", exist_ok=True)
json.dump(items, open("data/manifest.json", "w"), ensure_ascii=False, indent=0)
from collections import Counter
print(f"{len(items)} single-letter clips:", dict(Counter(i['signer'] for i in items)))
print("ambiguous names to resolve:", sum(1 for i in items if i['amb']), "| skipped:", skipped)
