import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import { buildMesh } from "./mesh.js";
import { interval, loadModel, measure } from "./physics.js";
import { lens } from "./exif.js";
import { createWarp } from "./warp.js";

const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

const $ = (id) => document.getElementById(id);
const params = await (await fetch("params.json")).json();
const model = loadModel(params);
const warp = createWarp($("view"));
const vision = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
const createLandmarker = (delegate) => FaceLandmarker.createFromOptions(vision, {
  baseOptions: { modelAssetPath: MODEL_URL, delegate },
  runningMode: "IMAGE",
  numFaces: 1,
});
const landmarker = await createLandmarker("GPU").catch(() => createLandmarker("CPU"));

let state = null;
let stream = null;
let smooth = null;
let showOriginal = false;

function pixels(result, width, height) {
  if (!result.faceLandmarks.length) return null;
  const points = new Float64Array(956);
  result.faceLandmarks[0].forEach((p, k) => {
    points[2 * k] = p.x * width;
    points[2 * k + 1] = p.y * height;
  });
  return points;
}

function render() {
  if (!state) return;
  const target = 1000 / (Number($("distance").value) * 10);
  const { from, to, depth } = buildMesh(params, model, state.points, state.w, showOriginal ? state.w : target);
  warp.draw(state.image, state.width, state.height, from, to, depth);
}

function report(d) {
  const [lo, hi] = interval(d.w, d.u);
  const cm = 100 / d.w;
  $("taken").textContent = `Taken from about ${Math.round(cm)} cm (95%: ${Math.round(lo / 10)} to ${Math.round(hi / 10)} cm)`;
  $("note").textContent = d.focalKnown ? "" : "No lens data in this picture, so the camera is assumed to be a typical phone or laptop one.";
  if (d.chi2 > 3.84) $("note").textContent += " The face shape and the eye size disagree about the distance; treat it with care.";
}

async function openPhoto(file) {
  stopCamera();
  const buffer = await file.arrayBuffer();
  const focal = lens(buffer);
  const image = new Image();
  image.src = URL.createObjectURL(new Blob([buffer]));
  await image.decode();
  await landmarker.setOptions({ runningMode: "IMAGE" });
  const points = pixels(landmarker.detect(image), image.naturalWidth, image.naturalHeight);
  if (!points) {
    $("taken").textContent = "No face found in this picture.";
    return;
  }
  const d = measure(model, params, points, image.naturalWidth, image.naturalHeight, focal);
  state = { image, width: image.naturalWidth, height: image.naturalHeight, points, w: d.w };
  report(d);
  render();
}

function stopCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
}

async function startCamera() {
  stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
  const video = $("camera");
  video.srcObject = stream;
  await video.play();
  await landmarker.setOptions({ runningMode: "VIDEO" });
  smooth = null;
  let frames = 0, since = performance.now(), reported = 0;
  let fresh = true;
  const mark = () => {
    fresh = true;
    if (stream) video.requestVideoFrameCallback(mark);
  };
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(mark);
  const loop = () => {
    if (!stream) return;
    if (!fresh) {
      requestAnimationFrame(loop);
      return;
    }
    fresh = !video.requestVideoFrameCallback;
    frames++;
    if (performance.now() - since > 1000) {
      document.body.dataset.fps = (1000 * frames / (performance.now() - since)).toFixed(1);
      frames = 0;
      since = performance.now();
    }
    const points = pixels(landmarker.detectForVideo(video, performance.now()), video.videoWidth, video.videoHeight);
    if (points) {
      const d = measure(model, params, points, video.videoWidth, video.videoHeight, null);
      smooth = smooth ? { ...d, w: 0.9 * smooth.w + 0.1 * d.w } : d;
      state = { image: video, width: video.videoWidth, height: video.videoHeight, points, w: smooth.w };
      if (performance.now() - reported > 250) {
        report(smooth);
        reported = performance.now();
      }
      render();
    }
    requestAnimationFrame(loop);
  };
  loop();
}

$("photo").addEventListener("change", (e) => e.target.files[0] && openPhoto(e.target.files[0]));
$("live").addEventListener("click", () => (stream ? stopCamera() : startCamera()));
$("distance").addEventListener("input", () => {
  $("distanceValue").textContent = `${$("distance").value} cm`;
  render();
});
for (const [event, value] of [["pointerdown", true], ["pointerup", false], ["pointerleave", false]]) {
  $("compare").addEventListener(event, () => { showOriginal = value; render(); });
}
$("save").addEventListener("click", () => {
  $("view").toBlob((blob) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "step-back.png";
    a.click();
  });
});
$("status").textContent = "";
const query = new URLSearchParams(location.search);
if (query.get("photo")) {
  if (query.get("to")) {
    $("distance").value = query.get("to");
    $("distanceValue").textContent = `${query.get("to")} cm`;
  }
  const response = await fetch(query.get("photo"));
  await openPhoto(new File([await response.blob()], "photo.jpg"));
  if (query.get("original")) { showOriginal = true; render(); }
  document.body.dataset.ready = "yes";
}
if (query.get("camera")) startCamera().then(() => { document.body.dataset.ready = "yes"; });