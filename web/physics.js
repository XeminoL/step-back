export function similarity(source, target, weights) {
  let total = 0, msx = 0, msy = 0, mtx = 0, mty = 0;
  for (let k = 0; k < weights.length; k++) {
    const w = weights[k];
    total += w;
    msx += w * source[2 * k]; msy += w * source[2 * k + 1];
    mtx += w * target[2 * k]; mty += w * target[2 * k + 1];
  }
  msx /= total; msy /= total; mtx /= total; mty /= total;
  let norm = 0, dot = 0, cross = 0;
  for (let k = 0; k < weights.length; k++) {
    const w = weights[k] / total;
    const ax = source[2 * k] - msx, ay = source[2 * k + 1] - msy;
    const bx = target[2 * k] - mtx, by = target[2 * k + 1] - mty;
    norm += w * (ax * ax + ay * ay);
    dot += w * (ax * bx + ay * by);
    cross += w * (ax * by - ay * bx);
  }
  const scale = Math.hypot(dot, cross) / norm;
  const angle = Math.atan2(cross, dot);
  const c = Math.cos(angle), s = Math.sin(angle);
  const ox = mtx - scale * (c * msx - s * msy);
  const oy = mty - scale * (s * msx + c * msy);
  return { scale, c, s, ox, oy };
}

export function project(shape, depth, w, tx = 0, ty = 0) {
  const out = new Float64Array(shape.length);
  for (let k = 0; k < depth.length; k++) {
    const d = 1 + depth[k] * w;
    out[2 * k] = (shape[2 * k] + depth[k] * tx) / d;
    out[2 * k + 1] = (shape[2 * k + 1] + depth[k] * ty) / d;
  }
  return out;
}

function toLocal(points, t) {
  const out = new Float64Array(points.length);
  for (let k = 0; k < points.length / 2; k++) {
    const x = points[2 * k] - t.ox, y = points[2 * k + 1] - t.oy;
    out[2 * k] = (t.c * x + t.s * y) / t.scale;
    out[2 * k + 1] = (-t.s * x + t.c * y) / t.scale;
  }
  return out;
}

export function align(model, points, w, rounds = 3) {
  const { shape, depth, weights } = model;
  const n = depth.length;
  let tx = 0, ty = 0, t, local;
  let norm = 0;
  for (let k = 0; k < n; k++) {
    const a = depth[k] / (1 + depth[k] * w);
    norm += weights[k] * a * a;
  }
  for (let r = 0; r < rounds; r++) {
    t = similarity(project(shape, depth, w, tx, ty), points, weights);
    local = toLocal(points, t);
    if (norm <= 1e-12) { tx = 0; ty = 0; continue; }
    let sx = 0, sy = 0;
    for (let k = 0; k < n; k++) {
      const d = 1 + depth[k] * w;
      const a = depth[k] / d;
      sx += weights[k] * a * (local[2 * k] - shape[2 * k] / d);
      sy += weights[k] * a * (local[2 * k + 1] - shape[2 * k + 1] / d);
    }
    tx = sx / norm; ty = sy / norm;
  }
  const fitted = project(shape, depth, w, tx, ty);
  t = similarity(fitted, points, weights);
  local = toLocal(points, t);
  let chi2 = 0;
  for (let k = 0; k < n; k++) {
    const dx = local[2 * k] - fitted[2 * k], dy = local[2 * k + 1] - fitted[2 * k + 1];
    chi2 += weights[k] * (dx * dx + dy * dy);
  }
  return { ...t, tx, ty, local, chi2 };
}

export function estimate(model, points, lo = 0, hi = 4, steps = 401) {
  const step = (hi - lo) / (steps - 1);
  const chi = new Float64Array(steps);
  let best = 0;
  for (let i = 0; i < steps; i++) {
    chi[i] = align(model, points, lo + i * step).chi2;
    if (chi[i] < chi[best]) best = i;
  }
  const dof = points.length - 7;
  if (best > 0 && best < steps - 1) {
    const y0 = chi[best - 1], y1 = chi[best], y2 = chi[best + 1];
    const curvature = (y0 - 2 * y1 + y2) / (step * step);
    const w = lo + best * step + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * step;
    return { w, sigma: curvature > 0 ? Math.sqrt(2 / curvature) : Infinity, chi2nu: chi[best] / dof };
  }
  return { w: lo + best * step, sigma: Infinity, chi2nu: chi[best] / dof };
}

export function correct(model, points, w, target, tilt = null) {
  const f = align(model, points, w);
  const tx = tilt ? tilt[0] : f.tx, ty = tilt ? tilt[1] : f.ty;
  const { depth } = model;
  const out = new Float64Array(points.length);
  for (let k = 0; k < depth.length; k++) {
    const a = 1 + depth[k] * w, b = 1 + depth[k] * target;
    const x = (f.local[2 * k] * a - depth[k] * f.tx + depth[k] * tx) / b;
    const y = (f.local[2 * k + 1] * a - depth[k] * f.ty + depth[k] * ty) / b;
    out[2 * k] = f.scale * (f.c * x - f.s * y) + f.ox;
    out[2 * k + 1] = f.scale * (f.s * x + f.c * y) + f.oy;
  }
  return out;
}

export function mover(model, points, w, target) {
  const f = align(model, points, w);
  return (x, y, depth) => {
    const px = x - f.ox, py = y - f.oy;
    const lx = (f.c * px + f.s * py) / f.scale, ly = (-f.s * px + f.c * py) / f.scale;
    const r = (1 + depth * w) / (1 + depth * target);
    const mx = lx * r, my = ly * r;
    return [f.scale * (f.c * mx - f.s * my) + f.ox, f.scale * (f.s * mx + f.c * my) + f.oy];
  };
}

export function loadModel(params) {
  const shape = Float64Array.from(params.shape.flat());
  const depth = Float64Array.from(params.depth);
  const weights = depth.map((_, k) => 1 / (params.noise[k] ** 2 + params.spread[k] ** 2));
  return { shape, depth, weights };
}

const LEFT = [469, 471], RIGHT = [474, 476];

export function irisPixels(points) {
  const d = (a, b) => Math.hypot(points[2 * a] - points[2 * b], points[2 * a + 1] - points[2 * b + 1]);
  return [d(...LEFT), d(...RIGHT)];
}

export function scaleDistance(params, focalPx, focalPxSd, left, right, focalMm = 0, offset = { mm: 0, sd: 10 }) {
  const { mm, sdMm, pixelNoise, inflate } = params.iris;
  const iris = (left + right) / 2;
  const s = focalPx * mm / iris + focalMm;
  const z = s + offset.mm;
  const rel = Math.hypot(sdMm / mm, pixelNoise) * inflate;
  const u = Math.hypot(s * rel, s * focalPxSd / focalPx, offset.sd);
  return { z, u };
}

export function shapeDistance(params, raw) {
  const [intercept, slope, common] = params.shapeCalibration;
  return { w: intercept + slope * raw.w, u: Math.hypot(common, slope * (isFinite(raw.sigma) ? raw.sigma : 0)) };
}

export function combine(w1, u1, w2, u2) {
  const a = 1 / (u1 * u1), b = 1 / (u2 * u2);
  const chi2 = (w1 - w2) ** 2 / (u1 * u1 + u2 * u2);
  return { w: (a * w1 + b * w2) / (a + b), u: Math.sqrt(Math.max(1, chi2) / (a + b)), chi2 };
}

export function interval(w, u, draws = 20000, level = 0.95, random = Math.random) {
  const z = [];
  for (let i = 0; i < draws; i += 2) {
    const r = Math.sqrt(-2 * Math.log(1 - random())), t = 2 * Math.PI * random();
    for (const g of [r * Math.cos(t), r * Math.sin(t)]) {
      const s = w + u * g;
      if (s > 0) z.push(1000 / s);
    }
  }
  z.sort((a, b) => a - b);
  const k = Math.ceil(level * z.length);
  let best = 0;
  for (let i = 0; i + k - 1 < z.length; i++) if (z[i + k - 1] - z[i] < z[best + k - 1] - z[best]) best = i;
  return [z[best], z[best + k - 1]];
}

const UNKNOWN_FOCAL_35 = [28, 4];
const FULL_FRAME_DIAGONAL = 43.267;

export function fastEstimate(model, points) {
  const coarse = estimate(model, points, 0, 4, 41);
  const lo = Math.max(0, coarse.w - 0.15);
  return estimate(model, points, lo, lo + 0.3, 31);
}

export function distanceFrom(params, raw, focal, iris, diagonal, lens = null) {
  const shape = shapeDistance(params, raw);
  const real = Boolean(focal && focal.px);
  const [fMm, fSd] = real ? [focal.mm, 0] : focal ? [focal.mm, 0.5] : UNKNOWN_FOCAL_35;
  const focalPx = real ? focal.px : fMm / FULL_FRAME_DIAGONAL * diagonal;
  const offset = real && lens
    ? { mm: lens.a + lens.b * fMm, sd: Math.sqrt(lens.cov[0][0] + 2 * fMm * lens.cov[0][1] + fMm * fMm * lens.cov[1][1]) }
    : { mm: -1000 * (params.depth[468] + params.depth[473]) / 2, sd: 10 };
  const scale = scaleDistance(params, focalPx, focalPx * fSd / fMm, iris[0], iris[1], real ? fMm : 0, offset);
  const both = combine(shape.w, shape.u, 1000 / scale.z, 1000 * scale.u / (scale.z * scale.z));
  return { ...both, shape, focalKnown: Boolean(focal) };
}

export function measure(model, params, points, width, height, focal, lens = null) {
  return distanceFrom(params, fastEstimate(model, points), focal, irisPixels(points), Math.hypot(width, height), lens);
}