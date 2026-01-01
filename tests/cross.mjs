import { readFileSync } from "node:fs";
import { correct, distanceFrom, estimate, irisPixels, loadModel } from "../web/physics.js";

const params = JSON.parse(readFileSync(new URL("../web/params.json", import.meta.url)));
const { lens, cases } = JSON.parse(readFileSync(new URL("./fixture.json", import.meta.url)));
const model = loadModel(params);
let worst = 0;
for (const c of cases) {
  const points = Float64Array.from(c.points);
  const e = estimate(model, points);
  const out = correct(model, points, e.w, 0.3);
  worst = Math.max(worst, Math.abs(e.w - c.w), Math.abs(e.sigma - c.sigma), Math.abs(e.chi2nu - c.chi2nu));
  for (let k = 0; k < out.length; k++) worst = Math.max(worst, Math.abs(out[k] - c.corrected[k]));
  const d = distanceFrom(params, e, c.focal, irisPixels(points), 0, lens);
  worst = Math.max(worst, Math.abs(d.w - c.combined[0]), Math.abs(d.u - c.combined[1]), Math.abs(d.chi2 - c.combined[2]));
}
console.log(`cases ${cases.length}, largest difference ${worst.toExponential(2)}`);
process.exit(worst < 1e-9 ? 0 : 1);
