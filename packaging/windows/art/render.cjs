// Render an SVG at the standard Windows icon sizes (transparent PNGs), for packing into an .ico.
const fs = require('fs');
const { chromium } = require('playwright');
(async () => {
  const svg = fs.readFileSync(process.argv[2], 'utf8');
  const sizes = [16, 20, 24, 32, 40, 48, 64, 96, 128, 256];
  const browser = await chromium.launch();
  const page = await browser.newPage({ deviceScaleFactor: 1 });
  for (const s of sizes) {
    await page.setViewportSize({ width: s, height: s });
    const sized = svg.replace('<svg ', `<svg width="${s}" height="${s}" `);
    await page.setContent(`<html><body style="margin:0;background:transparent">${sized}</body></html>`);
    await page.screenshot({ path: `icon-${s}.png`, omitBackground: true, clip: { x: 0, y: 0, width: s, height: s } });
  }
  await browser.close();
  console.log('rendered', sizes.join(','));
})();
