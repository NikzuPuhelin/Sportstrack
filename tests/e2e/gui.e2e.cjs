/* Browser end-to-end test of the ReplayMaster GUI (Playwright + Chromium).
   usage: node gui.e2e.cjs <base-url> <json: {session2d: "<id>"}>  [screenshot-dir]  */
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");

const BASE = process.argv[2];
const FIX = JSON.parse(process.argv[3] || "{}");
const SHOTS = process.argv[4] || "";
const results = [];
const problems = [];
const badResponses = [];  // every HTTP error the page triggered

async function step(name, fn) {
  const t0 = Date.now();
  try {
    await fn();
    results.push({ name, ok: true, ms: Date.now() - t0 });
    console.log(`PASS ${name} (${Date.now() - t0} ms)`);
  } catch (e) {
    results.push({ name, ok: false, error: String(e && e.message || e) });
    console.log(`FAIL ${name}: ${e && e.message || e}`);
  }
}

const canvasInk = (page, sel) => page.evaluate((s) => {
  const c = document.querySelector(s);
  if (!c || !c.width) return 0;
  const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
  let n = 0;
  for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n++;
  return n;
}, sel);

(async () => {
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: "light" });
  const page = await ctx.newPage();
  page.on("pageerror", (e) => problems.push(`pageerror: ${e.message}`));
  page.on("console", (m) => { if (m.type() === "error" && !/Failed to load resource/.test(m.text())) problems.push(`console.error: ${m.text()}`); });
  page.on("response", (r) => { if (r.status() >= 400) badResponses.push(`${r.status()} ${r.request().method()} ${new URL(r.url()).pathname}`); });
  const shot = async (name) => { if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}.png`, fullPage: true }); };

  await step("shell loads with navigation and a calm empty state", async () => {
    await page.goto(`${BASE}/#/live`);
    await page.waitForSelector(".stage-empty");
    assert.equal(await page.locator(".rail-link").count(), 4);
    assert.equal(await page.title(), "Live · ReplayMaster");
    assert.equal(await page.locator(".rail-link[aria-current=page]").innerText(), "Live");
    assert.match(await page.locator(".pill").first().innerText(), /Idle/);
    await shot("live-idle");
  });

  await step("settings: theme, accent and unit are personal and persist", async () => {
    await page.click(".rail-link[data-nav=settings]");
    await page.waitForSelector(".settings .segmented");
    await page.click("button:has-text('Polar night')");
    assert.equal(await page.evaluate(() => document.documentElement.dataset.theme), "dark");
    await page.click(".swatch[aria-label=Pine]");
    assert.equal(await page.evaluate(() => getComputedStyle(document.documentElement).getPropertyValue("--accent").trim()), "#79b8a2");
    await page.click("button:has-text('km/h')");
    await shot("settings-dark");
    await page.reload();
    await page.waitForSelector(".settings");
    assert.equal(await page.evaluate(() => document.documentElement.dataset.theme), "dark");
    assert.equal(await page.evaluate(() => JSON.parse(localStorage.getItem("rm.ui")).units), "kmh");
    await page.click("button:has-text('Snow')");
    await page.click(".swatch[aria-label=Fjord]");
    assert.equal(await page.evaluate(() => document.documentElement.dataset.theme), "light");
  });

  await step("settings: tracking parameters save to the server and can be reset", async () => {
    const row = page.locator(".setting", { hasText: "Association gate" });
    await page.locator("details.group", { hasText: "Fusion and filtering" }).locator("summary").click();
    const input = row.locator("input[type=number]");
    await input.fill("0.4");
    await input.press("Tab");  // leaving the field commits it, as for a user
    await page.waitForSelector(".pill:has-text('Saved')");
    await page.waitForTimeout(700);
    let t = (await (await page.request.get(`${BASE}/api/tunables`)).json()).tunables.find((x) => x.key === "fusion.epipolar_max_dist_m");
    assert.equal(t.value, 0.4); assert.equal(t.modified, true);
    await row.locator(".reset-btn").click();
    await page.waitForTimeout(900);
    t = (await (await page.request.get(`${BASE}/api/tunables`)).json()).tunables.find((x) => x.key === "fusion.epipolar_max_dist_m");
    assert.equal(t.modified, false);
    const bad = row.locator("input[type=number]");
    await bad.fill("9");
    await bad.press("Tab");
    await page.waitForSelector(".toast.error");  // out of range: the server's message is shown
  });

  await step("cameras: devices can be checked and previewed", async () => {
    await page.click(".rail-link[data-nav=cameras]");
    await page.waitForSelector(".device");
    assert.match(await page.locator(".device").first().innerText(), /Fake Cam/);
    assert.match(await page.locator(".device").nth(1).innerText(), /permission denied/);
    await page.locator(".device").first().locator("button:has-text('Check')").click();
    await page.waitForSelector(".device .pill-ok");
    assert.match(await page.locator(".device .pill-ok").first().innerText(), /1280×720/);
    await page.locator(".device").first().locator("button:has-text('Preview')").click();
    await page.waitForFunction(() => { const i = document.querySelector(".device-preview img"); return i && i.naturalWidth > 0; });
    await shot("cameras");
  });

  await step("live: start the demo from the dialog, watch, record, stop", async () => {
    await page.click(".rail-link[data-nav=live]");
    await page.getByRole("button", { name: "Start tracking" }).first().click();
    await page.waitForSelector("dialog .dialog");
    // the demo comes in two scenes; the football play wants more cameras and has no player count
    await page.click("dialog button:has-text('Football play')");
    assert.equal(await page.locator("dialog .stepper output").first().innerText(), "6");
    assert.match(await page.locator("dialog").innerText(), /22 players and 2 officials/);
    assert.equal(await page.locator("dialog .stepper").count(), 1);
    await page.click("dialog button:has-text('Walking players')");
    assert.equal(await page.locator("dialog .stepper output").first().innerText(), "4");
    await page.click("button[aria-label='Fewer cameras']"); await page.click("button[aria-label='Fewer cameras']");
    await page.click("button[aria-label='Fewer players']");
    assert.equal(await page.locator("dialog .stepper output").first().innerText(), "2");
    await shot("start-dialog");
    await page.click("dialog .btn-primary");
    await page.waitForSelector(".stage img", { timeout: 30000 });
    await page.waitForFunction(() => { const i = document.querySelector(".stage img"); return i && i.naturalWidth > 0; }, null, { timeout: 30000 });
    await page.waitForFunction(() => /Live · 3D/.test(document.querySelector(".pill").innerText), null, { timeout: 20000 });
    await page.waitForFunction(() => document.querySelectorAll(".cam-row").length === 2);
    await page.waitForFunction(() => document.querySelectorAll(".player-row").length === 1, null, { timeout: 20000 });
    // the field map: a card with a canvas that actually draws the players, and a legend
    await page.waitForSelector(".fieldmap canvas", { timeout: 20000 });
    await page.waitForFunction(() => {
      const c = document.querySelector(".fieldmap canvas"); if (!c || !c.width) return false;
      const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
      let n = 0; for (let i = 4; i < d.length; i += 4) if (Math.abs(d[i] - d[0]) + Math.abs(d[i + 1] - d[1]) + Math.abs(d[i + 2] - d[2]) > 120) n++;
      return n > 150;
    }, null, { timeout: 20000 });
    assert.match(await page.locator(".legend").innerText(), /Players|Team/);
    assert.match(await page.locator(".player-row .name").first().innerText(), /Player \d+/);
    // pick one camera: it is shown on its own at full size (every ID tag readable), then back to the mosaic
    await page.waitForSelector(".cam-bar button");
    assert.equal(await page.locator(".cam-bar button").count(), 3);  // "All cameras" + the two cameras
    await page.locator(".cam-bar button", { hasText: "cam1" }).click();
    await page.waitForFunction(() => { const i = document.querySelector(".stage img"); return i && /focus/.test(i.src) && i.naturalWidth === 640; }, null, { timeout: 20000 });
    assert.equal(await page.locator(".cam-bar button[aria-pressed=true]").innerText(), "cam1");
    await page.locator(".cam-bar button", { hasText: "All cameras" }).click();
    await page.waitForFunction(() => { const i = document.querySelector(".stage img"); return i && !/focus/.test(i.src) && i.naturalWidth > 640; }, null, { timeout: 20000 });
    const fps = parseFloat(await page.locator(".kpi .k-value").first().innerText());
    assert.ok(fps > 3, `tracking rate ${fps}`);
    const rec = page.locator(".btn-rec");
    assert.equal(await rec.getAttribute("aria-pressed"), "true");  // "record annotated video" was on
    await page.waitForTimeout(1500);
    await rec.click(); await page.waitForFunction(() => document.querySelector(".btn-rec").getAttribute("aria-pressed") === "false");
    await rec.click(); await page.waitForFunction(() => document.querySelector(".btn-rec").getAttribute("aria-pressed") === "true");
    await page.waitForTimeout(3000);
    await shot("live-running");
    await page.locator(".page-actions .btn-danger").click();
    await page.waitForSelector(".stage-empty", { timeout: 30000 });
    await page.waitForSelector(".banner-info:has-text('Last session saved')");
    assert.equal((await (await page.request.get(`${BASE}/api/sessions`)).json()).sessions.length, 2);
  });

  await step("sessions: list, filter and search", async () => {
    await page.click(".rail-link[data-nav=sessions]");
    await page.waitForSelector(".session-row");
    assert.equal(await page.locator(".session-row").count(), 2);
    await page.click(".toolbar .segmented button:has-text('2D')");
    assert.equal(await page.locator(".session-row").count(), 1);
    await page.click(".toolbar .segmented button:has-text('3D')");
    assert.equal(await page.locator(".session-row").count(), 1);
    assert.ok(await page.locator(".session-row .thumb img").count() >= 1);
    await page.fill("input[type=search]", "zzz-nothing");
    await page.waitForSelector("text=No sessions match.");
    await page.fill("input[type=search]", "");
    await page.click(".toolbar .segmented button:has-text('All')");
    assert.equal(await page.locator(".session-row").count(), 2);
    await shot("sessions");
  });

  await step("replay: video, transport, charts, map and inspector work together", async () => {
    await page.click(".toolbar .segmented button:has-text('3D')");
    await page.click(".session-row");
    await page.waitForSelector(".replay-grid", { timeout: 30000 });
    assert.match(page.url(), /#\/sessions\/\d{8}_\d{6}/);
    await page.waitForFunction(() => { const i = document.querySelector(".replay-stage img"); return i && i.naturalWidth > 0; }, null, { timeout: 20000 });
    assert.ok(await canvasInk(page, ".chart-box canvas") > 500, "speed chart is drawn");
    assert.equal(await page.locator(".stat-table tbody tr").count(), 1);
    await page.waitForSelector(".card:has-text('At this moment')");  // a new track needs a second sighting, so frame 0 may be empty
    // play, then pause with the space bar
    const label = () => page.locator(".transport .time b").innerText();
    assert.equal(await label(), "0:00.0");
    await page.click("button[aria-label=Play]");
    await page.waitForTimeout(900);
    await page.keyboard.press(" ");
    const paused = await label();
    assert.notEqual(paused, "0:00.0");
    await page.waitForTimeout(400);
    assert.equal(await label(), paused);  // stays put once paused
    // scrub, step, and use the arrow keys
    await page.evaluate(() => { const s = document.querySelector(".scrub input"); s.value = "1.5"; s.dispatchEvent(new Event("input", { bubbles: true })); });
    assert.equal(await label(), "0:01.5");
    await page.waitForSelector(".card:has-text('At this moment') .kv");  // the inspector shows the selected player
    await page.keyboard.press("Shift+ArrowRight");  // ten frames forward
    assert.equal(await label(), "0:01.8");
    await page.keyboard.press("ArrowLeft");  // one frame back
    await page.click("button[aria-label='Next frame']");
    await page.waitForFunction(() => document.querySelector(".replay-stage img").naturalWidth > 0);
    // charts: joint angles, then the track map
    await page.click("button[role=tab]:has-text('Joint angles')");
    await page.selectOption("select[aria-label=Joint]", "right_knee");
    assert.ok(await canvasInk(page, ".chart-box canvas") > 500);
    await page.click("button[role=tab]:has-text('Track map')");
    assert.ok(await canvasInk(page, ".chart-box canvas") > 500);
    await page.click("button[role=tab]:has-text('Speed')");
    // unchecking the only player hides its series and greys the row
    await page.locator(".stat-table tbody input[type=checkbox]").uncheck();
    assert.ok(await page.locator(".stat-table tbody tr.off").count() === 1);
    await page.locator(".stat-table tbody input[type=checkbox]").check();
    await shot("replay");
    // download menu
    await page.click("button:has-text('Download')");
    const items = await page.locator(".menu a").allInnerTexts();
    assert.ok(items.some((t) => /Tracking log/.test(t)) && items.some((t) => /CSV/.test(t)) && items.some((t) => /Annotated video/.test(t)), items.join("|"));
    const href = await page.locator(".menu a", { hasText: "Tracking log" }).getAttribute("href");
    const body = await (await page.request.get(`${BASE}${href}`)).text();
    assert.match(body.split("\n")[0], /sportstrack-tracking-log/);
    await page.keyboard.press("Escape");
  });

  await step("replay: a 2D session without video still shows its data", async () => {
    await page.goto(`${BASE}/#/sessions/${FIX.session2d}`);
    await page.waitForSelector(".replay-grid", { timeout: 30000 });
    assert.match(await page.locator(".replay-stage").innerText(), /No video was recorded/);
    assert.ok(await canvasInk(page, ".chart-box canvas") > 100);
    assert.match(await page.locator("button[role=tab]").first().innerText(), /People detected/);
    assert.ok(await page.locator(".stat-table tbody tr").count() >= 1);
    await shot("replay-2d");
  });

  await step("unknown sessions fail politely", async () => {
    await page.goto(`${BASE}/#/sessions/does_not_exist`);
    await page.waitForSelector(".banner-danger");
    assert.match(await page.locator(".banner-danger").innerText(), /Cannot open this session/);
  });

  await step("small screens: bottom navigation and no sideways scrolling", async () => {
    await page.setViewportSize({ width: 390, height: 844 });
    for (const hash of ["#/live", "#/sessions", "#/cameras", "#/settings"]) {
      await page.goto(`${BASE}/${hash}`);
      await page.waitForTimeout(700);
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
      assert.ok(overflow <= 1, `${hash} overflows by ${overflow}px`);
      const box = await page.locator(".rail").boundingBox();
      assert.ok(box.y > 700 && box.width >= 380, `${hash}: navigation sits at the bottom`);
    }
    await page.goto(`${BASE}/#/sessions`);
    await page.waitForSelector(".session-row");
    await page.click(".session-row");
    await page.waitForSelector(".replay-grid", { timeout: 30000 });
    await page.waitForTimeout(800);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth) <= 1, "replay overflows sideways");
    await page.setViewportSize({ width: 1440, height: 900 });
  });

  await step("accessibility basics: every control has a name", async () => {
    for (const hash of ["#/live", "#/sessions", "#/cameras", "#/settings"]) {
      await page.goto(`${BASE}/${hash}`);
      await page.waitForTimeout(600);
      const unnamed = await page.evaluate(() => [...document.querySelectorAll("button, a[href], input, select")].filter((el) => {
        if (el.type === "hidden") return false;
        const name = (el.getAttribute("aria-label") || el.title || el.innerText || el.textContent || "").trim();
        const labelled = el.labels && el.labels.length && el.labels[0].innerText.trim();
        return !name && !labelled && !el.getAttribute("placeholder");
      }).map((el) => el.outerHTML.slice(0, 80)));
      assert.deepEqual(unnamed, [], `${hash}: unnamed controls`);
    }
  });

  await step("no script errors, and no HTTP errors except the ones provoked on purpose", async () => {
    assert.deepEqual(problems, []);
    assert.deepEqual(badResponses, ["400 PUT /api/tunables", "404 GET /api/sessions/does_not_exist"]);
  });

  await browser.close();
  const failed = results.filter((r) => !r.ok);
  console.log(`\n${results.length - failed.length}/${results.length} steps passed`);
  process.exit(failed.length ? 1 : 0);
})().catch((e) => { console.error("E2E crashed:", e); process.exit(2); });
