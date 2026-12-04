"""One reference picture per letter for Practice mode, cropped to the hand
(no faces), from signer S1's bright-light videos. Output: web/ref/<id>.jpg"""
import json, os, sys
import cv2, mediapipe as mp
sys.path.insert(0, os.path.dirname(__file__))
from labels import INDEX

items = json.load(open("data/manifest.json"))
pref = ["S1_NSL_Consonant_Bright_main", "S1_NSL_Vowel_Unprepared_Bright", "S2_NSL_Consonant_Bright", "S2_NSL_Vowel_Unprepared_Bright"]
hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1)
os.makedirs("web/ref", exist_ok=True)
done = set()
for folder in pref:
    for it in items:
        if it["folder"] != folder or not it["letter"] or it["letter"] in done:
            continue
        cap = cv2.VideoCapture(it["path"]); n = int(cap.get(7))
        for frac in (0.5, 0.4, 0.6):
            cap.set(1, int(n * frac)); ok, fr = cap.read()
            if not ok: continue
            r = hands.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            if not r.multi_hand_landmarks: continue
            h, w = fr.shape[:2]
            xs = [p.x * w for p in r.multi_hand_landmarks[0].landmark]; ys = [p.y * h for p in r.multi_hand_landmarks[0].landmark]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            side = max(max(xs) - min(xs), max(ys) - min(ys)) * 1.25
            x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
            crop = fr[y0:int(min(h, y0 + side)), x0:int(min(w, x0 + side))]
            crop = cv2.resize(crop, (320, int(320 * crop.shape[0] / crop.shape[1])))
            cv2.imwrite(f"web/ref/{INDEX[it['letter']]}.jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 82])
            done.add(it["letter"]); break
print(len(done), "reference images")
