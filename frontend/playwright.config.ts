import { defineConfig, devices } from "@playwright/test";

const packageManager = process.env.npm_execpath
  ? `"${process.execPath}" "${process.env.npm_execpath}"`
  : "pnpm";

export default defineConfig({
  testDir: "./tests/e2e",
  timeout: 60_000,
  expect: {
    timeout: 20_000,
  },
  fullyParallel: true,
  // Cap browser workers so cgroup-constrained boxes do not fan out across
  // host CPU counts (os.cpus().length) and spike memory.
  workers: 2,
  use: {
    baseURL: "http://127.0.0.1:5173",
    trace: "on-first-retry",
  },
  webServer: {
    command: `${packageManager} preview`,
    url: "http://127.0.0.1:5173/",
    reuseExistingServer: !process.env.CI,
  },
  projects: [
    {
      name: "desktop-chromium",
      use: {
        ...devices["Desktop Chrome"],
        viewport: { width: 1440, height: 900 },
      },
    },
    {
      name: "mobile-chromium",
      use: {
        ...devices["Pixel 5"],
        viewport: { width: 390, height: 844 },
      },
    },
  ],
});
