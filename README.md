# Nepali Sign Language alphabet, live

Sign a Nepali letter to your webcam and see it recognized in real time: all **36 consonants and 13 vowels**, running entirely in the browser. Trained on all 14 signers of the NSL23 dataset.

**Try it:** https://munakandel.github.io/nepali-sign-language/

## Results

The model was tested the honest way: **trained on everyone except one signer, then tested on that signer**, repeated for each signer who has one labelled clip per letter (leave-one-signer-out). Clips whose letter names were ambiguous are never used for scoring (see Data).

| Held-out signer | Recording style | Letters scored | Signs recognized correctly | Frames correct |
| --- | --- | --- | --- | --- |
| S1 | facing the camera | 49 | **84.7%** | 82.5% |
| S2 | facing the camera | 49 | **96.4%** | 91.0% |
| S3 | facing the camera | 36 | **80.6%** | 67.5% |
| S7 | hand close-up | 24 | **87.5%** | 89.4% |
| S8 | hand close-up | 24 | **95.8%** | 94.2% |
| S10 | hand close-up | 24 | **95.8%** | 96.0% |
| S11 | hand close-up | 24 | **100%** | 98.3% |
| S12 | hand close-up | 24 | **95.8%** | 94.8% |
| **Mean** | | | **92.1%** | 89.2% |

"Signs recognized" takes the most common prediction over a clip's frames, which is what the live demo does by averaging over recent frames. Trained on 3 signers, the same test averaged 76%; using all 14 signers raised it to 92.1%.

A random split of frames (the usual shortcut) scores 98.5%, but that number is misleading: frames from the same video are near-copies, so the test set leaks into training.

Per-letter accuracy on unseen signers is in [`results/per_letter.csv`](results/per_letter.csv).

## How it works

1. **Hand tracking.** [MediaPipe Hands](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) finds 21 points on the hand in each frame.
2. **Normalization.** Points are converted to true proportions (MediaPipe measures x as a fraction of the frame's width and y of its height, so a 16:9 training video and a 4:3 webcam would otherwise see different shapes), shifted to the wrist, scaled by palm size, and left hands are mirrored onto right. Position, distance from the camera, camera shape and handedness then don't matter. Depth is left out because it is the noisiest reading; dropping it raised unseen-signer accuracy by about 6 points. With ten fingertip-to-fingertip distances this gives 52 features.
3. **Classifier.** A two-layer neural network (256 and 128 units), trained with small random rotations and scale changes for robustness.
4. **In the browser.** The same normalization and network run in plain JavaScript (`web/app.js`), so no video ever leaves the user's device and there's no server to keep running. `scripts/check_web_model.mjs` checks that the browser gives the same predictions as Python.

## Data

Trained on the full **NSL23 dataset**, the first public dataset of Nepali Sign Language consonants and vowels (14 signers):

> J. Sunuwar, S. Borah and A. Kharga, "NSL23 dataset for alphabets of Nepali sign language," *Data in Brief*, vol. 53, 110080, 2024. https://doi.org/10.1016/j.dib.2024.110080
> Dataset: https://doi.org/10.5281/zenodo.10478554 (CC BY 4.0)

How each part of the dataset is used:

- **One clip per letter** (S1, S2: consonants and vowels in bright and dark light; S3: consonants; S7, S8, S10, S11, S12: consonants filmed as hand close-ups): 606 clips, 11,885 frames with a detected hand. Phone clips stored sideways are rotated upright first.
- **Ambiguous file names.** The close-up signers named six letter pairs without saying which is which (D/DA, T/TA, N/NA, THA/THH, DHA/DHHA, SHA/SHHA). `scripts/resolve_ambiguous.py` lets a model trained on the clearly named clips decide; all five signers came out with the same convention (D = द, DA = ड, T = त, TA = ट, N = ण, NA = न, DHA = ढ, DHHA = ध, SHA = श, SHHA = ष, THA = थ, THH = ठ). These clips are used for training but never scored.
- **Whole-alphabet videos** (S3, S4, S5, S6, S9, S13, S14: every letter signed in order in one take): `scripts/align_long_videos.py` lines the frames up with the known letter order, the way speech is aligned to a transcript, and keeps the middle of each letter. On simulated videos, 97.5% of the frames it keeps get the right letter. 18 of 23 videos aligned cleanly and are used (5,590 frames, training only); 5 where the alignment was unreliable are left out.

The videos are not included here; download them from Zenodo. The extracted hand landmarks are included (`data/landmarks.npz`, `data/aligned/`), so you can retrain without the videos.

Weakest letters on unseen signers: अं (am) 42%, स (sa) 50%, द (da) 54%, क्ष (ksha) 57%; all others are above 60% (see `results/per_letter.csv`).

## Reproduce

```bash
pip install "mediapipe<0.10.22" "numpy<2" opencv-python-headless scikit-learn
# unzip the four NSL23 archives into ./NSL23 (NSL_Consonant_Part_1..3, NSL_Vowel), then:
python scripts/build_manifest.py NSL23
python scripts/extract_landmarks.py 4          # resumable; per-video cache in data/cache
python scripts/resolve_ambiguous.py            # needs a first model in web/model.json
python scripts/align_long_videos.py <video> <consonant|vowel> <signer>   # for each whole-alphabet video
python scripts/train.py                        # writes results/ and web/model.json
python scripts/check_web_model.py && node scripts/check_web_model.mjs   # browser math == Python
```

Serve `web/` with any static server (e.g. `python -m http.server -d web`) and open it in a browser.

## Limitations and next steps

- Most signers in NSL23 were recorded by the same team in similar rooms; very different lighting, skin tones or camera angles are less tested.
- Letters that differ mainly in movement (for example उ / ऊ) are hard for a single-frame classifier. A short sequence model over consecutive frames is the next step.
- If a letter isn't recognized for you, use **Save my sign** in Practice mode: the demo then also matches your own version of that sign (stored only in your browser).

## Author

Muna Kandel, M.S. Computer Science, Lamar University. [munakandel.com.np](https://munakandel.com.np)
