// Drives the web chat (/chat) in headless Chromium for tests/app/test_web_chat.py, against a real
// Asble server with a stand-in model, and prints what it saw as one line of JSON.
//   node web_chat_browser.cjs URL KEY
"use strict";

const { chromium } = require("playwright");

const WAIT = { timeout: 20000 };
let current = null; // the page in use, for the report when a step fails

async function lastAnswer(page) {
  // The newest answer, once it is finished: its facts (tokens and seconds), its notes or an error show.
  await page.waitForFunction(() => {
    const last = [...document.querySelectorAll(".message.assistant")].pop();
    return last && (last.querySelector(".facts").textContent || last.querySelector(".error") ||
      [...last.querySelectorAll(".notes li")].some((li) => li.textContent.startsWith("stopped")));
  }, null, WAIT);
  return page.evaluate(() => {
    const last = [...document.querySelectorAll(".message.assistant")].pop();
    const content = last.querySelector(".content");
    return {
      route: last.querySelector(".route").textContent,
      content: content.textContent,
      elementsInContent: content.querySelectorAll("*").length,
      notes: [...last.querySelectorAll(".notes li")].map((li) => li.textContent),
      facts: last.querySelector(".facts").textContent,
      error: (last.querySelector(".error") || {}).textContent || "",
      stopHidden: document.getElementById("stop").hidden,
    };
  });
}

async function ask(page, text) {
  await page.fill("#message", text);
  await page.press("#message", "Enter");
  return lastAnswer(page);
}

async function signIn(page, key, keep) {
  await page.fill("#key", key);
  if (keep) await page.check("#remember");
  await page.click("#signin-button");
}

async function watch(context, problems) {
  await context.addInitScript(() => {
    window.__violations = [];
    document.addEventListener("securitypolicyviolation", (event) => {
      window.__violations.push(`${event.violatedDirective} ${event.blockedURI}`);
    });
  });
  const page = await context.newPage();
  current = page;
  page.on("console", (message) => {
    if (message.type() === "error") problems.push(`console: ${message.text()}`);
  });
  page.on("pageerror", (error) => problems.push(`page error: ${error.message}`));
  return page;
}

async function main() {
  const [url, key] = process.argv.slice(2);
  const result = { problems: [] };
  const browser = await chromium.launch();
  try {
    const context = await browser.newContext();
    const page = await watch(context, result.problems);
    await page.goto(`${url}/chat`);
    result.title = await page.title();
    result.insecureBannerHidden = await page.locator("#insecure").isHidden();

    await signIn(page, "asb_" + "x".repeat(40), false);
    await page.locator("#signin-error").waitFor({ state: "visible", ...WAIT });
    result.wrongKey = await page.locator("#signin-error").textContent();
    result.wrongKeyStored = await page.evaluate(() => sessionStorage.length);

    await signIn(page, key, true);
    await page.locator("#chat").waitFor({ state: "visible", ...WAIT });
    result.keyLeftInField = await page.inputValue("#key");
    result.models = await page.$$eval("#model option", (options) => options.map((o) => [o.value, o.textContent]));
    result.selected = await page.inputValue("#model");

    result.first = await ask(page, "Hello there");
    result.second = await ask(page, "And once more");
    result.html = await ask(page, "Please show html");

    await page.fill("#message", "Tell me a long story");
    await page.press("#message", "Enter");
    await page.waitForFunction(() => {
      const last = [...document.querySelectorAll(".message.assistant")].pop();
      return last && last.querySelector(".content").textContent.length > 0;
    }, null, WAIT);
    result.stopVisibleWhileWriting = await page.locator("#stop").isVisible();
    await page.click("#stop");
    result.stopped = await lastAnswer(page);

    await page.check("#do-not-store");
    result.quiet = await ask(page, "A quiet question");
    result.bubbles = await page.locator(".message").count();
    result.violations = await page.evaluate(() => window.__violations);

    await page.reload();
    await page.locator("#chat").waitFor({ state: "visible", ...WAIT });
    result.restoredAfterReload = await page.locator(".message").count() === 0;
    await page.click("#sign-out");
    await page.locator("#signin").waitFor({ state: "visible", ...WAIT });
    result.storedAfterSignOut = await page.evaluate(() => sessionStorage.length);
    await context.close();

    const phone = await browser.newContext({ viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true });
    const small = await watch(phone, result.problems);
    await small.goto(`${url}/chat`);
    await signIn(small, key, false);
    await small.locator("#chat").waitFor({ state: "visible", ...WAIT });
    result.phone = await ask(small, "Hello from a phone");
    result.phoneLayout = await small.evaluate(() => {
      const send = document.getElementById("send").getBoundingClientRect();
      return { overflow: document.documentElement.scrollWidth - window.innerWidth,
               sendInside: send.left >= 0 && send.right <= window.innerWidth && send.bottom <= window.innerHeight };
    });
    result.phoneViolations = await small.evaluate(() => window.__violations);
    await phone.close();
  } catch (error) {
    if (current) error.pageText = await current.evaluate(() => document.body.innerText).catch(() => "(no page)");
    throw error;
  } finally {
    await browser.close();
  }
  process.stdout.write(`${JSON.stringify(result)}\n`);
}

main().catch((error) => {
  process.stderr.write(`${error.stack || error}\n`);
  if (error.pageText) process.stderr.write(`--- the page at that moment ---\n${error.pageText}\n`);
  process.exit(1);
});
