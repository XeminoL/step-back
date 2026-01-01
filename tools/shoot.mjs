import { spawn } from "node:child_process";
import { writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [url, out, width = "900", height = "1500"] = process.argv.slice(2);
const EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const port = 9300 + Math.floor(Math.random() * 500);
const profile = mkdtempSync(join(tmpdir(), "shoot-"));
const browser = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, ...(process.env.SHOOT_GL ?? "--use-angle=swiftshader --enable-unsafe-swiftshader").split(" "), `--window-size=${width},${height}`, ...(process.env.SHOOT_FLAGS ?? "").split(" ").filter(Boolean), "about:blank"]);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let target;
for (let i = 0; i < 50 && !target; i++) {
  await sleep(200);
  try { target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page"); } catch {}
}
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r));
let id = 0;
const pending = new Map();
ws.addEventListener("message", (e) => {
  const m = JSON.parse(e.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m.result); pending.delete(m.id); }
  if (m.method === "Runtime.consoleAPICalled") console.log("console:", m.params.args.map((a) => a.value ?? a.description).join(" "));
  if (m.method === "Runtime.exceptionThrown") console.log("error:", m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
});
const send = (method, params = {}) => new Promise((r) => { const k = ++id; pending.set(k, r); ws.send(JSON.stringify({ id: k, method, params })); });
await send("Runtime.enable");
await send("Page.enable");
await send("Page.navigate", { url });
let ready = false;
for (let i = 0; i < 120 && !ready; i++) {
  await sleep(500);
  const r = await send("Runtime.evaluate", { expression: "document.body && document.body.dataset.ready" });
  ready = r?.result?.value === "yes";
}
await sleep(Number(process.env.SHOOT_WAIT ?? 300));
const fps = await send("Runtime.evaluate", { expression: "document.body.dataset.fps || ''" });
if (fps?.result?.value) console.log("fps", fps.result.value);
const shot = await send("Page.captureScreenshot", { format: "png" });
writeFileSync(out, Buffer.from(shot.data, "base64"));
console.log(ready ? "ready" : "timed out", out);
ws.close();
browser.kill();
