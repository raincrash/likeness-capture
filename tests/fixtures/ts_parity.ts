// Parity fixture: runs likeness's FaceDriver (src/driver.ts) and likeness-splat's PnP and expression fit
// (reference/pnp.ts, reference/expressionFit.ts) on a fixed synthetic input and writes inputs and outputs to
// ts_parity.json, which tests/test_fit.py and tests/test_pnp.py compare the Python port against.
//
// Needs the likeness and likeness-splat checkouts next to this repo (../likeness, ../likeness-splat).
// Regenerate from the repo root:
//
//   ../likeness/node_modules/.bin/esbuild tests/fixtures/ts_parity.ts --bundle --platform=node --format=esm \
//     --alias:@mediapipe/tasks-vision=./tests/fixtures/ts_parity_stub.ts --outfile=/tmp/ts_parity.mjs
//   node /tmp/ts_parity.mjs src/likeness_capture/assets/ict tests/fixtures/ts_parity.json
//
// The synthetic faces follow likeness_capture.ict.synthetic.render_detection (no pixel noise in the driver
// sequence, so Python can rebuild the same frames from the stored cameras and weights).
import { readFileSync, writeFileSync } from "node:fs";
import { LandmarkModel, type LandmarkModelMeta } from "../../../likeness/src/landmarkModel.ts";
import { FaceDriver, defaultDriveOptions, type DriveOptions } from "../../../likeness/src/driver.ts";
import { MEDIAPIPE_BLENDSHAPES, type TrackFrame } from "../../../likeness/src/mpConstants.ts";
import { headPose } from "../../../likeness/src/frameBuilder.ts";
import { cameraFromHead, refinePose, posedLandmarks } from "../../../likeness-splat/reference/pnp.ts";
import { fitExpressions, refineFrame } from "../../../likeness-splat/reference/expressionFit.ts";
import { FAITHFUL_DRIVE } from "../../../likeness-splat/src/tracking.ts";

const [assetDir, outFile] = process.argv.slice(2);
const meta = JSON.parse(readFileSync(`${assetDir}/ict-landmarks.json`, "utf8")) as LandmarkModelMeta;
const bin = readFileSync(`${assetDir}/ict-landmarks.bin`);
const load = () => LandmarkModel.parse(meta, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
/** The driver's model (it fits its own identity) and the model that renders the synthetic faces. */
const lm = load(), truth = load();
const names = lm.expressionNames;
const W = 1280, H = 720;
const focal = W / 2 / Math.tan((60 * Math.PI) / 360);

// --- seeded randomness ---------------------------------------------------------------------------
let seed = 12345;
const rand = () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const normal = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());

// --- synthetic faces (mirrors likeness_capture.ict.synthetic) -------------------------------------
type Cam = { R_wc: number[]; t_wc: number[]; fx: number; fy: number; cx: number; cy: number };
const matmul = (A: number[], B: number[]) =>
  Array.from({ length: 9 }, (_, i) => A[(i / 3 | 0) * 3] * B[i % 3] + A[(i / 3 | 0) * 3 + 1] * B[3 + i % 3] + A[(i / 3 | 0) * 3 + 2] * B[6 + i % 3]);
function euler(yaw: number, pitch: number, roll: number): number[] {
  const [y, p, r] = [yaw, pitch, roll].map((d) => (d * Math.PI) / 180);
  const Ry = [Math.cos(y), 0, Math.sin(y), 0, 1, 0, -Math.sin(y), 0, Math.cos(y)];
  const Rx = [1, 0, 0, 0, Math.cos(p), -Math.sin(p), 0, Math.sin(p), Math.cos(p)];
  const Rz = [Math.cos(r), -Math.sin(r), 0, Math.sin(r), Math.cos(r), 0, 0, 0, 1];
  return matmul(Ry, matmul(Rx, Rz));
}
const headCamera = (yaw: number, pitch: number, roll: number, t: number[]): Cam =>
  ({ R_wc: matmul([1, 0, 0, 0, -1, 0, 0, 0, -1], euler(yaw, pitch, roll)), t_wc: t, fx: focal, fy: focal, cx: W / 2, cy: H / 2 });

function project(cam: Cam, P: ArrayLike<number>): { uv: number[]; Z: number[] } {
  const uv: number[] = [], Z: number[] = [];
  const R = cam.R_wc, t = cam.t_wc;
  for (let i = 0; i < P.length / 3; i++) {
    const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
    const X = R[0] * x + R[1] * y + R[2] * z + t[0], Y = R[3] * x + R[4] * y + R[5] * z + t[1], Zc = R[6] * x + R[7] * y + R[8] * z + t[2];
    uv.push((cam.fx * X) / Zc + cam.cx, (cam.fy * Y) / Zc + cam.cy);
    Z.push(Zc);
  }
  return { uv, Z };
}

/** ICT weights -> MediaPipe scores: split ICT shapes average into one score. */
function blendshapes(driver: FaceDriver, w: ArrayLike<number>): Record<string, number> {
  const acc: Record<string, number[]> = {};
  driver.sources.forEach((s, e) => s && (acc[s] ??= []).push(w[e]));
  const out: Record<string, number> = {};
  for (const n of MEDIAPIPE_BLENDSHAPES) out[n] = acc[n] ? acc[n].reduce((a, b) => a + b, 0) / acc[n].length : 0;
  return out;
}

/** The TrackFrame MediaPipe would report (FaceTracker.detect conventions). */
function trackFrame(cam: Cam, w: ArrayLike<number>, driver: FaceDriver): { frame: TrackFrame; pixels: Float32Array } {
  const { uv, Z } = project(cam, posedLandmarks(truth, names, w));
  const zmean = Z.reduce((a, b) => a + b, 0) / Z.length;
  const points = new Float32Array(478 * 3), normalized = new Float32Array(478 * 2), pixels = new Float32Array(lm.count * 2);
  lm.mpIndex.forEach((mp, l) => {
    const nx = uv[l * 2] / W, ny = uv[l * 2 + 1] / H, nz = ((Z[l] - zmean) / zmean) * (focal / W);
    points[mp * 3] = (nx - 0.5) * W;
    points[mp * 3 + 1] = -(ny - 0.5) * H;
    points[mp * 3 + 2] = -nz * W;
    normalized[mp * 2] = nx;
    normalized[mp * 2 + 1] = ny;
    pixels[l * 2] = nx * W;
    pixels[l * 2 + 1] = ny * H;
  });
  return { frame: { points, normalized, blendshapes: blendshapes(driver, w) }, pixels };
}

const round = (a: ArrayLike<number>, d = 10) => Array.from(a, (v) => +v.toFixed(d));
const identity = Array.from({ length: lm.nI }, () => normal());
truth.setIdentity(identity);

// --- 1. PnP: perturbed start, noisy observations ----------------------------------------------------
const weightsPnp = new Float32Array(names.length);
weightsPnp[names.indexOf("jawOpen")] = 0.35;
weightsPnp[names.indexOf("mouthSmile_L")] = 0.2;
const camTrue = headCamera(18, -7, 4, [0.015, -0.01, 0.55]);
const P = posedLandmarks(truth, names, weightsPnp);
const observedPnp = project(camTrue, P).uv.map((v) => v + 0.4 * normal());
const camStart = { ...headCamera(12, -2, 1, [0.03, 0.01, 0.6]) };
const camPnp = refinePose(camStart, P, observedPnp);

// --- 2. Expression fit through the true camera, from a perturbed prior ------------------------------
const weightsTrue = new Float32Array(names.length);
for (const [n, v] of [["jawOpen", 0.45], ["mouthSmile_L", 0.3], ["mouthSmile_R", 0.25], ["mouthFunnel", 0.2], ["mouthLowerDown_L", 0.15]] as const) {
  weightsTrue[names.indexOf(n)] = v;
}
const observedFit = project(camTrue, posedLandmarks(truth, names, weightsTrue)).uv.map((v) => v + 0.3 * normal());
const weightsPrior = Float32Array.from(weightsTrue, (v, e) => (/^(jaw|mouth)/.test(names[e]) ? Math.max(0, v + 0.15 * normal()) : v));
const weightsFit = fitExpressions(camTrue, truth, names, weightsPrior, observedFit);

// --- 3. FaceDriver sequence with likeness-splat's capture options, then refineFrame ------------------
const driver = new FaceDriver(lm, MEDIAPIPE_BLENDSHAPES);
const opts: DriveOptions = { ...defaultDriveOptions, ...FAITHFUL_DRIVE, smoothing: 0.1 };
driver.calibrate();
const frames: unknown[] = [];
let fitted: number[] | null = null;
for (let k = 0; k < 60; k++) {
  const w = new Float32Array(names.length);
  if (k >= 45) {
    const ph = (k - 45) / 10;
    w[names.indexOf("jawOpen")] = 0.4 * (0.5 - 0.5 * Math.cos(ph * Math.PI));
    w[names.indexOf("mouthSmile_L")] = w[names.indexOf("mouthSmile_R")] = 0.25 * ph;
    w[names.indexOf("eyeBlink_L")] = w[names.indexOf("eyeBlink_R")] = k % 5 === 0 ? 0.7 : 0;
    w[names.indexOf("browInnerUp_L")] = w[names.indexOf("browInnerUp_R")] = 0.3;
  }
  const cam = headCamera(15 * Math.sin(k / 9), 6 * Math.sin(k / 7), 3 * Math.sin(k / 11), [0.01 * Math.sin(k / 13), 0.005, 0.5]);
  const { frame, pixels } = trackFrame(cam, w, driver);
  const t = k / 30;
  driver.update(frame, opts, true, t);
  if (driver.calibrated && !fitted) fitted = Array.from(driver.fitIdentity()!);
  const sim = driver.lastSim!;
  const head = headPose(sim, focal);
  const cam0 = cameraFromHead(head, focal, W, H, { x: 0, y: 0, size: 1, out: 1 });
  const tracker = { landmarks: lm, ictNames: names, ictWeights: driver.weights, focalPx: focal };
  const refined = refineFrame(head, tracker as never, pixels, W, H, undefined, true);
  frames.push({
    t, R_wc_true: cam.R_wc, t_wc_true: cam.t_wc, weights_true: round(w), blendshapes: frame.blendshapes,
    weights: round(driver.weights), sim: { s: sim.s, R: round(sim.R), t: round(sim.t) },
    cam_head: { R_wc: round(cam0.R_wc), t_wc: round(cam0.t_wc) },
    cam_refined: { R_wc: round(refined.cam.R_wc), t_wc: round(refined.cam.t_wc) }, weights_refined: round(refined.weights),
  });
}

writeFileSync(outFile, JSON.stringify({
  width: W, height: H, focal, identity_true: identity,
  pnp: { weights: round(weightsPnp), start: camStart, observed: round(observedPnp, 6), result: { R_wc: round(camPnp.R_wc), t_wc: round(camPnp.t_wc) } },
  fit: { camera: camTrue, prior: round(weightsPrior), observed: round(observedFit, 6), result: round(weightsFit) },
  driver: { options: opts, identity_fit: round(fitted ?? []), frames },
}));
console.log(`wrote ${outFile}`);
