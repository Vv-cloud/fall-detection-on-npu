const fs = require("fs");
const path = require("path");
const { chromium } = require("playwright");

const baseUrl = process.env.FALL_TEST_URL || "http://127.0.0.1:8000";
const videoPath = process.env.FALL_TEST_VIDEO;
const outputDir = path.resolve(process.env.FALL_TEST_OUTPUT || "runtime/visual-qa");
const browserPath = process.env.FALL_TEST_BROWSER;

if (!videoPath || !fs.existsSync(videoPath)) {
  throw new Error("FALL_TEST_VIDEO must point to a readable test video");
}

async function assertNoHorizontalOverflow(page) {
  const dimensions = await page.evaluate(() => ({
    viewport: window.innerWidth,
    document: document.documentElement.scrollWidth,
  }));
  if (dimensions.document > dimensions.viewport + 1) {
    throw new Error(`Horizontal overflow: ${dimensions.document}px > ${dimensions.viewport}px`);
  }
}

(async () => {
  fs.mkdirSync(outputDir, { recursive: true });
  const browser = await chromium.launch({
    headless: true,
    ...(browserPath ? { executablePath: browserPath } : {}),
  });
  try {
    const desktop = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    await desktop.goto(baseUrl, { waitUntil: "networkidle" });
    await assertNoHorizontalOverflow(desktop);
    await desktop.screenshot({ path: path.join(outputDir, "desktop-empty.png"), fullPage: true });

    await desktop.setInputFiles("#fileInput", videoPath);
    await desktop.waitForFunction(() => !document.querySelector("#startButton").disabled);
    await desktop.screenshot({ path: path.join(outputDir, "desktop-ready.png"), fullPage: true });
    await desktop.click("#startButton");
    await desktop.waitForFunction(
      () => document.querySelector("#progressPercent").textContent === "100%",
      { timeout: 90000 }
    );
    await desktop.waitForFunction(() => !document.querySelector("#resultTab").disabled);
    await assertNoHorizontalOverflow(desktop);
    await desktop.screenshot({ path: path.join(outputDir, "desktop-result.png"), fullPage: true });

    const confirmed = await desktop.textContent("#eventsMetric");
    if (Number(confirmed) < 1) throw new Error("Expected at least one confirmed event in the UI");

    const mobile = await browser.newPage({ viewport: { width: 390, height: 844 } });
    await mobile.goto(baseUrl, { waitUntil: "networkidle" });
    await assertNoHorizontalOverflow(mobile);
    await mobile.screenshot({ path: path.join(outputDir, "mobile-empty.png"), fullPage: true });
    console.log("VISUAL TEST PASS");
    console.log(`screenshots=${outputDir}`);
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
