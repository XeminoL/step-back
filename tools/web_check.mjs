import { readFileSync } from "node:fs";
import { interval, loadModel, measure } from "../web/physics.js";

const params = JSON.parse(readFileSync(new URL("../web/params.json", import.meta.url)));
const model = loadModel(params);
const { lens, cases } = JSON.parse(readFileSync(new URL("../data/cmdp/web_cases.json", import.meta.url)));
const rows = new Map();
for (const c of cases) {
  const m = measure(model, params, Float64Array.from(c.points), c.width, c.height, c.focal, lens);
  const d = c.focal ? m : { ...m.shape, chi2: 0 };
  const [lo, hi] = interval(d.w, d.u, 4000);
  const key = `${c.focal ? "both paths" : "shape only"} ${Math.round(c.trueMm / 10)}`;
  const r = rows.get(key) ?? { n: 0, hit: 0, err: [], wide: [], flagged: 0 };
  r.n++;
  r.hit += lo <= c.trueMm && c.trueMm <= hi ? 1 : 0;
  r.err.push((1000 / d.w - c.trueMm) / c.trueMm);
  r.wide.push((hi - lo) / c.trueMm);
  r.flagged += d.chi2 > 3.84 ? 1 : 0;
  rows.set(key, r);
}
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
const median = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
for (const [key, r] of [...rows].sort((a, b) => a[0].localeCompare(b[0], "en", { numeric: true })))
  console.log(`${key} cm n=${r.n}  cover=${(100 * r.hit / r.n).toFixed(0)}%  median err=${(100 * median(r.err)).toFixed(1)}%  median width=${(100 * median(r.wide)).toFixed(0)}%  chi2>3.84: ${r.flagged}`);
