import { test, expect } from "@playwright/test";

for (const width of [390, 1400]) {
  test("replay and exports at " + width, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto("/");
    await expect(page.getByRole("heading", { name: "Match analysis" })).toBeVisible();
    await page.getByRole("button", { name: /Jump to shot 3/ }).click();
    await expect.poll(() => page.locator("video").evaluate(v => (v as HTMLVideoElement).currentTime)).toBeCloseTo(3.133, 1);
    await page.getByRole("button", { name: "Paths", exact: true }).click();
    await expect(page.getByRole("img", { name: "Full rally player paths" })).toBeVisible();
    await page.getByRole("button", { name: "Speed", exact: true }).click();
    await expect(page.locator(".recharts-line-curve").first()).toBeVisible();
    await page.getByText("Export", { exact: true }).click();
    const download = page.waitForEvent("download");
    await page.getByRole("button", { name: "Shot list CSV" }).click();
    expect((await download).suggestedFilename()).toBe("shots.csv");
    await page.getByRole("button", { name: "Upload video", exact: true }).click();
    await expect(page.getByRole("dialog")).toBeVisible();
    await page.getByRole("button", { name: "Try demo" }).click();
    await expect(page.getByRole("dialog")).not.toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  });
}
