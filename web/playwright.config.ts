import { defineConfig } from "@playwright/test";
const baseURL = "http://127.0.0.1:3127";
export default defineConfig({
  testDir: "./tests",
  use: { baseURL, launchOptions: { executablePath: process.env.CHROME_PATH } },
  webServer: { command: "npm run start -- --hostname 127.0.0.1 --port 3127", url: baseURL, reuseExistingServer: true },
});
