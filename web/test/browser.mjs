// Run from web/ after npm run build. Only the CI server serves this harness.
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdtempSync, readdirSync, readFileSync } from "node:fs";
import { rm } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { extname, join } from "node:path";

async function smoke() {
  const frame = document.querySelector("iframe");
  const doc = frame.contentDocument;
  const find = (selector) => doc.querySelector(selector);
  const check = (ok, message) => {
    if (!ok) throw Error(message);
  };
  async function waitFor(checkReady, name, timeout = 40000) {
    const until = Date.now() + timeout;
    while (!checkReady()) {
      if (find('[role="alert"]'))
        throw Error(name + " failed: " + find('[role="alert"]').textContent);
      if (Date.now() > until) throw Error(name + " timed out. " + doc.body.innerText.slice(-450));
      await new Promise((resolve) => setTimeout(resolve, 60));
    }
  }
  async function readRun(sample) {
    const link = () => find('a[download="edgevision.json"]');
    await waitFor(
      () => find('[data-complete="' + sample + '"]') && link()?.href.startsWith("blob:"),
      sample,
    );
    const buttons = [...doc.querySelectorAll("button[data-variant]")];
    const ids = new Set(buttons.map((button) => button.dataset.variant));
    check(buttons.length === 8 && ids.size === 8 && !ids.has("original"), "Expected eight changes");
    const data = await (await fetch(link().href)).json();
    const { reference, changes, summary } = data;
    check(
      data.schema === 1 && data.sample === sample && reference.label.trim(),
      "Unexpected export",
    );
    check(changes.length === 8 && summary.trials === 8, "Incorrect denominator");
    for (const row of changes) {
      check(ids.delete(row.id) && row.label.trim(), "Unknown or duplicate change");
      check(
        Number.isInteger(row.referenceRank) && row.referenceRank >= 1 && row.referenceRank <= 1000,
        "Invalid rank",
      );
      check(row.retained === (row.referenceRank === 1), "Inconsistent winner");
      check(
        Number.isFinite(row.divergence) && row.divergence >= 0 && row.divergence <= 1,
        "Invalid divergence",
      );
    }
    check(summary.retained === changes.filter((r) => r.retained).length, "Wrong retained count");
    check(
      summary.top5Survived === changes.filter((r) => r.referenceRank <= 5).length,
      "Wrong top-five count",
    );
    const mean = changes.reduce((s, r) => s + r.divergence, 0) / 8;
    check(
      Math.abs(summary.meanDivergence - mean) < 1e-6 && mean > 0,
      "Wrong or empty distribution shift",
    );
    const meters = [...doc.querySelectorAll("button[data-shift]")];
    check(meters.length === changes.length, "Missing shift bars");
    for (const row of changes) {
      const meter = meters.find((m) => m.dataset.shift === row.id);
      check(meter?.lastElementChild.textContent === row.divergence.toFixed(3), "Wrong shift");
      const width = parseFloat(meter.querySelector("i").style.width);
      check(Math.abs(width - row.divergence * 100) < 0.001, "Wrong shift scale");
    }
    for (const width of [1180, 360]) {
      frame.width = String(width);
      await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      const root = doc.documentElement;
      check(
        frame.contentWindow.innerWidth === width && root.scrollWidth <= root.clientWidth,
        sample + " layout at " + width + "px: " + root.scrollWidth + "/" + root.clientWidth,
      );
    }
    return {
      sample,
      label: reference.label,
      trials: summary.trials,
      retained: summary.retained,
      top5Survived: summary.top5Survived,
      meanDivergence: mean,
      predictions: Object.fromEntries(changes.map((row) => [row.id, row.label])),
    };
  }
  const cat = await readRun("chelsea");
  const selectChange = async (id) => {
    const button = find('[data-variant="' + id + '"]');
    button.click();
    await waitFor(
      () =>
        button.getAttribute("aria-pressed") === "true" &&
        find('[data-selected="' + id + '"]') &&
        find("[data-prediction]")?.textContent.trim() === cat.predictions[id],
      "Frame and prediction for " + id,
      3500,
    );
    await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    const pixels = (selector) => find(selector).getContext("2d").getImageData(0, 0, 224, 224).data;
    const thumb = pixels('[data-variant="' + id + '"] canvas');
    const input = pixels('[data-selected="' + id + '"] > canvas');
    check(
      thumb.every((value, i) => value === input[i]),
      "Preview and thumbnail differ",
    );
  };
  find('[data-shift="flip"]').click();
  await waitFor(
    () => find('[data-selected="flip"]') && find('[data-variant="flip"][aria-pressed="true"]'),
    "Shift bar selects the matching frame",
  );
  await selectChange("flip");
  await selectChange("block16");
  check(find('[data-shift="block16"][aria-pressed="true"]'), "Film selection updates chart");
  const slider = find('input[type="range"]');
  const setter = Object.getOwnPropertyDescriptor(
    frame.contentWindow.HTMLInputElement.prototype,
    "value",
  ).set;
  setter.call(slider, "72");
  slider.dispatchEvent(new frame.contentWindow.Event("input", { bubbles: true }));
  await waitFor(
    () =>
      slider.getAttribute("aria-valuetext") === "72% original" &&
      find(".line").style.left === "72%",
    "Wipe position",
    3000,
  );
  find('[aria-label="Next change"]').click();
  await waitFor(() => find('[data-selected="grayscale"]'), "Advance frame", 3000);
  find('[data-sample="coffee"]').click();
  const cup = await readRun("coffee");
  check(cat.label !== cup.label, "Both samples produced the same prediction");
  return [cat, cup];
}

const harness = `<!doctype html><meta charset="utf-8">
<iframe src="/index.html" width="1180" height="1100" style="border:0"></iframe>
<script>
const report = body => fetch("/result", {method: "POST", body: JSON.stringify(body)});
window.onload = () => (${smoke})().then(report, e => report({error: String(e).slice(0, 800)}));
</script>`;

// Serve only built files. Request paths are never passed to filesystem APIs.
const files = new Map();
function collect(dir) {
  for (const item of readdirSync(dir, { withFileTypes: true })) {
    const path = dir + "/" + item.name;
    if (item.isDirectory()) collect(path);
    if (item.isFile()) files.set(path.slice(4), readFileSync(path));
  }
}
collect("dist");
const mime = {
  ".html": "text/html",
  ".css": "text/css",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".wasm": "application/wasm",
  ".json": "application/json",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".svg": "image/svg+xml",
};
const profile = mkdtempSync(join(tmpdir(), "edgevision-"));
const server = createServer();
let chrome;
let timer;
let tail = "";
try {
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const origin = "http://127.0.0.1:" + server.address().port;
  const runs = await new Promise((resolve, reject) => {
    server.on("request", async (req, res) => {
      const path = req.url.split("?")[0];
      if (req.method === "POST" && path === "/result" && req.headers.origin === origin) {
        try {
          let body = "";
          req.setEncoding("utf8");
          for await (const part of req) {
            body += part;
            if (body.length > 8192) throw Error("Oversized smoke test result");
          }
          const result = JSON.parse(body);
          res.writeHead(204).end();
          if (!Array.isArray(result) || result.length !== 2)
            throw Error(result.error || "Invalid result");
          resolve(result);
        } catch (error) {
          res.destroy();
          reject(error);
        }
        return;
      }
      const payload = path === "/test.html" ? harness : files.get(path);
      if (!payload || req.method !== "GET") return res.writeHead(404).end();
      res
        .writeHead(200, { "Content-Type": mime[extname(path)] || "application/octet-stream" })
        .end(payload);
    });
    timer = setTimeout(() => reject(Error("Browser timed out")), 95000);
    chrome = spawn(
      "google-chrome",
      [
        "--headless",
        "--enable-logging=stderr",
        "--disable-background-networking",
        "--no-first-run",
        "--window-size=1320,1200",
        "--user-data-dir=" + profile,
        origin + "/test.html",
      ],
      { stdio: ["ignore", "ignore", "pipe"] },
    );
    chrome.stderr.on("data", (chunk) => {
      tail = (tail + chunk).slice(-3000);
    });
    chrome.once("error", reject);
    chrome.once("exit", (code) => reject(Error("Chrome stopped (" + code + "): " + tail)));
  });
  console.log("EdgeVision 1180px and 360px", JSON.stringify(runs));
} catch (error) {
  console.error("Browser check failed", error.message, tail);
  throw error;
} finally {
  clearTimeout(timer);
  server.close();
  server.closeAllConnections();
  if (chrome?.pid && chrome.exitCode === null && chrome.signalCode === null) {
    const stopped = once(chrome, "exit");
    chrome.kill();
    const force = setTimeout(() => chrome.kill("SIGKILL"), 3000);
    await stopped.finally(() => clearTimeout(force));
  }
  // Some Chrome child processes flush their preferences after the parent exits.
  await rm(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 150 }).catch(
    (error) => console.warn("Chrome profile cleanup:", error.code),
  );
}
