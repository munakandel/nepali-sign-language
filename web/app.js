// Live Nepali Sign Language letter recognition in the browser.
// MediaPipe finds 21 hand points per frame; a small neural network trained on
// the NSL23 dataset (see ../scripts/train.py) names the letter.

const $ = (s) => document.querySelector(s);
const MP_BUNDLE = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
const MP_WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MP_MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const PAIRS = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];
const SMOOTH = 0.35;        // weight of the newest frame in the running average
const SHOW_AT = 0.45;       // confidence needed before a letter is shown
const HOLD_FRAMES = 10;     // practice: frames the right letter must be held
const PRACTICE_OK = 0.30;   // practice: target letter's probability that counts as signed

let model, landmarker, running = false, probs = null, mode = "free";
let target = null, score = 0, hold = 0, lastVideoTime = -1, aspect = 4 / 3;
let lastFeat = null, recording = null;

// ---------- "Save my sign": the user's own examples, kept in this browser ----------
// Each saved sign is a list of feature vectors. A live frame close to one of them
// (distance well below the gap between different letters, see README) gets that
// letter's probability boosted, so the demo adapts to the user's hand and camera.
const STORE_KEY = "nsl-my-signs-v1";
const MATCH_SCALE = 0.6;    // feature distance at which a saved sign counts ~37%
const MATCH_WEIGHT = 4;     // how strongly a close match outweighs the base model
const RECORD_MS = 1500, MAX_PER_LETTER = 60;
let mySigns = {};
try { mySigns = JSON.parse(localStorage.getItem(STORE_KEY) || "{}"); } catch { mySigns = {}; }
const saveSigns = () => { try { localStorage.setItem(STORE_KEY, JSON.stringify(mySigns)); } catch {} };

function personalize(p, f) {
  const keys = Object.keys(mySigns);
  if (!keys.length) return p;
  const out = p.slice();
  for (const k of keys) {
    let best = Infinity;
    for (const g of mySigns[k]) {
      let d = 0;
      for (let i = 0; i < g.length; i++) { const t = g[i] - f[i]; d += t * t; }
      if (d < best) best = d;
    }
    out[+k] += MATCH_WEIGHT * Math.exp(-best / (MATCH_SCALE * MATCH_SCALE));
  }
  const z = out.reduce((a, b) => a + b, 0);
  return out.map((v) => v / z);
}
const video = $("#video"), canvas = $("#overlay"), ctx = canvas.getContext("2d");

// ---------- the classifier (must match normalize_many() in train.py) ----------
// aspect = frame width / height. MediaPipe gives x as a fraction of width and y of
// height, so x (and z, same scale as x) are multiplied by it to get true proportions.
function featurize(lm, isLeft, aspect) {
  const p = lm.map((q) => [(isLeft ? -q.x : q.x) * aspect, q.y, q.z * aspect]);
  const [wx, wy, wz] = p[0];   // copy: p[0] itself is shifted in the loop
  for (const q of p) { q[0] -= wx; q[1] -= wy; q[2] -= wz; }
  const s = Math.hypot(p[9][0], p[9][1]) || 1;
  const f = [];
  for (const q of p) f.push(q[0] / s, q[1] / s);   // x, y only: depth is too noisy
  const tips = model.fingertips.map((i) => [p[i][0] / s, p[i][1] / s]);
  for (let i = 0; i < 5; i++) for (let j = i + 1; j < 5; j++)
    f.push(Math.hypot(tips[i][0] - tips[j][0], tips[i][1] - tips[j][1]));
  return f;
}

function classify(f) {
  let a = f;
  model.layers.forEach((L, k) => {
    const out = L.b.slice();
    for (let i = 0; i < a.length; i++) {
      const ai = a[i], row = L.W[i];
      if (ai === 0) continue;
      for (let j = 0; j < out.length; j++) out[j] += ai * row[j];
    }
    a = k < model.layers.length - 1 ? out.map((v) => (v > 0 ? v : 0)) : out;
  });
  const m = Math.max(...a), e = a.map((v) => Math.exp(v - m)), z = e.reduce((x, y) => x + y, 0);
  return e.map((v) => v / z);
}

// ---------- UI ----------
function buildGrid() {
  const cell = (c, i) => `<button type="button" class="cell" data-i="${i}" aria-label="${c.letter} ${c.roman}"><span>${c.letter}</span><small>${c.roman}</small></button>`;
  $("#grid-c").innerHTML = model.classes.map((c, i) => (c.kind === "consonant" ? cell(c, i) : "")).join("");
  $("#grid-v").innerHTML = model.classes.map((c, i) => (c.kind === "vowel" ? cell(c, i) : "")).join("");
  document.querySelectorAll(".cell").forEach((b) => b.addEventListener("click", () => {
    if (mode !== "practice") setMode("practice");
    setTarget(+b.dataset.i);
  }));
}

function show(p) {
  const order = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
  const [conf, top] = order[0];
  const c = model.classes[top];
  document.querySelectorAll(".cell.on").forEach((e) => e.classList.remove("on"));
  if (conf >= SHOW_AT) {
    $("#big").textContent = c.letter;
    $("#roman").textContent = c.roman;
    document.querySelector(`.cell[data-i="${top}"]`)?.classList.add("on");
  } else {
    $("#big").textContent = "…";
    $("#roman").textContent = "not sure yet: hold the sign still";
  }
  $("#conf-bar").style.width = `${Math.round(conf * 100)}%`;
  $("#conf").textContent = `${Math.round(conf * 100)}% confident`;
  $("#alts").innerHTML = order.slice(1, 4).map(([v, i]) =>
    `<li><span class="alt-l">${model.classes[i].letter}</span><span class="alt-r">${model.classes[i].roman}</span><span class="alt-bar"><i style="width:${Math.round(v * 100)}%"></i></span><span class="alt-v">${Math.round(v * 100)}%</span></li>`).join("");

  if (mode === "practice" && target !== null) {
    hold = p[target] >= PRACTICE_OK ? hold + 1 : Math.max(0, hold - 2);
    $("#practice-box").style.setProperty("--hold", Math.min(1, hold / HOLD_FRAMES));
    if (hold >= HOLD_FRAMES) {
      score++; $("#score").textContent = score;
      $("#practice-box").classList.add("win");
      setTimeout(() => $("#practice-box").classList.remove("win"), 600);
      setTarget();
    }
  }
}

function noHand() {
  probs = null;
  $("#big").textContent = "";
  $("#roman").textContent = "no hand in view";
  $("#conf-bar").style.width = "0%";
  $("#conf").textContent = "";
  $("#alts").innerHTML = "";
  document.querySelectorAll(".cell.on").forEach((e) => e.classList.remove("on"));
  hold = 0;
}

function setTarget(i) {
  target = i ?? Math.floor(Math.random() * model.classes.length);
  hold = 0;
  if ($("#record-msg")) $("#record-msg").textContent = "";
  const c = model.classes[target];
  $("#target-letter").textContent = c.letter;
  $("#target-roman").textContent = c.roman;
  const img = $("#target-img");
  img.src = `ref/${c.id}.jpg`;
  img.alt = `Reference: how ${c.letter} (${c.roman}) is signed`;
  img.onerror = () => { img.hidden = true; };
  img.onload = () => { img.hidden = false; };
}

function updateMySigns() {
  const n = Object.keys(mySigns).length;
  $("#my-count").textContent = n ? `Your saved signs: ${n} letter${n === 1 ? "" : "s"}` : "No saved signs yet";
  $("#clear-signs").hidden = !n;
  document.querySelectorAll(".cell").forEach((b) => b.classList.toggle("mine", !!mySigns[b.dataset.i]));
}

function recordSign() {
  if (!running || target === null || recording) return;
  const btn = $("#record"), msg = $("#record-msg");
  recording = [];
  btn.disabled = true; btn.textContent = "Hold the sign still…";
  msg.textContent = "";
  setTimeout(() => {
    const got = recording; recording = null;
    btn.disabled = false; btn.textContent = "Save my sign";
    const c = model.classes[target];
    if (got.length < 5) { msg.textContent = "No hand was seen. Keep your hand in view and try again."; return; }
    mySigns[target] = (mySigns[target] || []).concat(got).slice(-MAX_PER_LETTER);
    saveSigns(); updateMySigns();
    msg.textContent = `Saved. ${c.letter} (${c.roman}) now recognizes your version of the sign.`;
  }, RECORD_MS);
}

function setMode(m) {
  mode = m;
  document.querySelectorAll("[data-mode]").forEach((b) => b.setAttribute("aria-selected", b.dataset.mode === m));
  $("#practice-box").hidden = m !== "practice";
  if (m === "practice" && target === null) setTarget();
}

function draw(lm) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!lm) return;
  const W = canvas.width, H = canvas.height;
  ctx.lineWidth = Math.max(2, W / 320);
  ctx.strokeStyle = "rgba(255,255,255,.9)";
  for (const [a, b] of PAIRS) {
    ctx.beginPath(); ctx.moveTo(lm[a].x * W, lm[a].y * H); ctx.lineTo(lm[b].x * W, lm[b].y * H); ctx.stroke();
  }
  ctx.fillStyle = "#DC143C";
  for (const q of lm) { ctx.beginPath(); ctx.arc(q.x * W, q.y * H, Math.max(3, W / 200), 0, 7); ctx.fill(); }
}

function handle(result) {
  const lm = result.landmarks?.[0];
  draw(lm);
  if (!lm) return noHand();
  const isLeft = result.handednesses?.[0]?.[0]?.categoryName === "Left";
  const f = featurize(lm, isLeft, aspect);
  lastFeat = f;
  if (recording) recording.push(f);
  const p = personalize(classify(f), f);
  probs = probs ? probs.map((v, i) => v * (1 - SMOOTH) + p[i] * SMOOTH) : p;
  show(probs);
}

function loop() {
  if (!running) return;
  if (video.currentTime !== lastVideoTime && video.readyState >= 2) {
    lastVideoTime = video.currentTime;
    handle(landmarker.detectForVideo(video, performance.now()));
  }
  requestAnimationFrame(loop);
}

async function startCamera() {
  const btn = $("#start");
  btn.disabled = true; btn.textContent = "Starting camera…";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 960 }, height: { ideal: 720 }, facingMode: "user" }, audio: false });
    video.srcObject = stream;
    await video.play();
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    aspect = video.videoWidth / video.videoHeight;
    await landmarker.setOptions({ runningMode: "VIDEO" });
    $("#cam-msg").hidden = true;
    $("#cam-msg").style.display = "none";
    $("#video-wrap").classList.add("live");
    running = true; loop();
    $("#record").disabled = false;
  } catch (e) {
    btn.disabled = false; btn.textContent = "Try again";
    $("#cam-text").textContent = e.name === "NotAllowedError"
      ? "Camera access was blocked. Allow the camera in your browser's address bar, then try again, or use a photo instead."
      : "No camera was found. You can still try a photo of a hand sign.";
  }
}

async function fromPhoto(file) {
  const img = new Image();
  img.src = URL.createObjectURL(file);
  await img.decode();
  running = false;
  await landmarker.setOptions({ runningMode: "IMAGE" });
  const r = landmarker.detect(img);
  const wrap = $("#video-wrap");
  wrap.style.backgroundImage = `url(${img.src})`;
  wrap.classList.add("photo");
  canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
  aspect = img.naturalWidth / img.naturalHeight;
  probs = null;
  handle(r);
  if (!r.landmarks?.length) $("#roman").textContent = "no hand found in that photo";
}

async function init() {
  [model] = await Promise.all([fetch("model.json?v=4").then((r) => r.json())]);
  buildGrid();
  updateMySigns();
  fetch("metrics.json?v=4").then((r) => (r.ok ? r.json() : null)).then((m) => {
    if (m) $("#acc-line").textContent = `Tested on people it never saw during training, it names the right letter for ${Math.round(m.loso_mean_video_acc * 100)}% of signs (averaged over each sign's frames).`;
  }).catch(() => {});
  document.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  $("#skip").addEventListener("click", () => setTarget());
  $("#record").addEventListener("click", recordSign);
  $("#clear-signs").addEventListener("click", () => {
    mySigns = {}; saveSigns(); updateMySigns();
    $("#record-msg").textContent = "Your saved signs were removed from this browser.";
  });
  $("#start").addEventListener("click", startCamera);
  $("#photo").addEventListener("change", (e) => e.target.files[0] && fromPhoto(e.target.files[0]));
  try {
    // loaded here, not with a static import, so the page still works if the CDN is down
    const { FilesetResolver, HandLandmarker } = await import(MP_BUNDLE);
    const fileset = await FilesetResolver.forVisionTasks(MP_WASM);
    landmarker = await HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: MP_MODEL, delegate: "GPU" },
      runningMode: "VIDEO", numHands: 1,
    });
    $("#start").disabled = false; $("#start").textContent = "Turn on camera";
  } catch (e) {
    $("#start").textContent = "Hand tracker didn't load";
    $("#cam-text").textContent = "The hand tracker couldn't load. Check your connection and refresh the page.";
  }
}
init();
