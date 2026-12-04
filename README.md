# Nepali Sign Language alphabet, live

Sign a Nepali letter to your webcam and see it recognized in real time: all **36 consonants and 13 vowels**, running entirely in the browser.

**Try it:** https://munakandel.github.io/nepali-sign-language/

## Results

The model was tested the honest way: **trained on some signers and tested on a signer it had never seen**, repeated for each signer (leave-one-signer-out).

| Held-out signer | Letters tested | Signs recognized correctly (per sign) | Frames correct |
| --- | --- | --- | --- |
| S1 | 49 | **77.9%** | 74.3% |
| S2 | 49 | **78.5%** | 74.6% |
| S3 | 36 | **77.8%** | 61.2% |
| **Mean** | | **78.1%** | 70.0% |

"Per sign" takes the most common prediction over a clip's frames, which is what the live demo does by averaging over recent frames.

A random split of frames (the usual shortcut) scores 97.7%, but that number is misleading: frames from the same video are near-copies, so the test set leaks into training. The signer-held-out number above is what a new user can expect.

Per-letter accuracy on unseen signers is in [`results/per_letter.csv`](results/per_letter.csv).

## How it works

1. **Hand tracking.** [MediaPipe Hands](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) finds 21 points on the hand in each frame.
2. **Normalization.** Points are shifted to the wrist, scaled by palm size, and left hands are mirrored onto right, so position, distance from the camera and handedness don't matter. Ten fingertip-to-fingertip distances are added, giving 73 features.
3. **Classifier.** A two-layer neural network (256 and 128 units), trained with small random rotations and scale changes for robustness.
4. **In the browser.** The same normalization and network run in plain JavaScript (`web/app.js`), so no video ever leaves the user's device and there's no server to keep running. `scripts/check_web_model.mjs` checks that the browser gives the same predictions as Python.

## Data

Trained on the **NSL23 dataset**, the first public dataset of Nepali Sign Language consonants and vowels:

> J. Sunuwar, S. Borah and A. Kharga, "NSL23 dataset for alphabets of Nepali sign language," *Data in Brief*, vol. 53, 110080, 2024. https://doi.org/10.1016/j.dib.2024.110080
> Dataset: https://doi.org/10.5281/zenodo.10478554 (CC BY 4.0)

Used here: signers S1 and S2 (consonants and vowels, bright and dark light), S3 (consonants), and a set of short vowel clips without a signer label (training only), giving 685 videos and 12,967 frames with a detected hand. Signer S7 is excluded because it was filmed from above and behind the hand, unlike a webcam view. Clips that contain the whole alphabet in one take (S3–S6, S14 vowels) are not used yet.

Weakest letters on unseen signers: अं (am), स (sa), ञ (yna) and ख (kha); see the per-letter table.

The videos are not included in this repo; download them from Zenodo. The extracted hand landmarks are included (`data/landmarks.npz`, 3 MB), so you can retrain without the videos.

## Reproduce

```bash
pip install "mediapipe<0.10.22" "numpy<2" opencv-python-headless scikit-learn
# put the NSL23 videos in ../NSL23, then:
python scripts/build_manifest.py ../NSL23
python scripts/extract_landmarks.py        # ~10 min on 2 CPU cores
python scripts/train.py                    # writes results/ and web/model.json
python scripts/make_reference_images.py    # hand-only reference pictures for Practice mode
python scripts/check_web_model.py && node scripts/check_web_model.mjs   # browser math == Python
```

Serve `web/` with any static server (e.g. `python -m http.server -d web`) and open it in a browser.

## Limitations and next steps

- Only three signers have per-letter labels in the part of the dataset used, so accuracy on very different hands, skin tones or camera angles is untested.
- Letters that differ mainly in motion, or only in finger depth toward the camera, are the most confused (see `results/per_letter.csv`).
- Next: segment the whole-alphabet clips from signers S3–S6 and S14 to add more signers, and try a short sequence model over consecutive frames.

## Author

Muna Kandel, M.S. Computer Science, Lamar University. [munakandel.com.np](https://munakandel.com.np)
