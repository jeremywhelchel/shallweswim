import { act, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import {
  type BeforeInstallPromptEvent,
  initInstallPromptCapture,
  recordOrganicVisitIfEligible,
  resetInstallPromptStoreForTests,
} from "../lib/installPrompt";
import {
  PREFERENCES_STORAGE_KEY,
  readAppPreferences,
  resetPreferenceRuntimeForTests,
  writeAppPreferences,
} from "../lib/preferences";
import { AppShell } from "./AppShell";

const IOS_SAFARI_UA =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1";
const IOS_SAFARI_26_UA =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Mobile/15E148 Safari/604.1";
const ANDROID_CHROME_UA =
  "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Mobile Safari/537.36";

function stubEnv({
  userAgent,
  maxTouchPoints = 5,
  standalone = false,
  standaloneMedia = false,
  userAgentDataMobile,
}: {
  userAgent: string;
  maxTouchPoints?: number;
  standalone?: boolean;
  standaloneMedia?: boolean;
  userAgentDataMobile?: boolean;
}) {
  window.history.replaceState({}, "", "/nyc");
  Object.defineProperty(window.navigator, "userAgent", {
    configurable: true,
    value: userAgent,
  });
  Object.defineProperty(window.navigator, "maxTouchPoints", {
    configurable: true,
    value: maxTouchPoints,
  });
  Object.defineProperty(window.navigator, "standalone", {
    configurable: true,
    value: standalone,
  });
  Object.defineProperty(window.navigator, "userAgentData", {
    configurable: true,
    value:
      userAgentDataMobile === undefined
        ? undefined
        : { mobile: userAgentDataMobile },
  });
  vi.stubGlobal(
    "matchMedia",
    vi.fn().mockImplementation((query: string) => ({
      matches: query === "(display-mode: standalone)" && standaloneMedia,
      media: query,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    })),
  );
}

function renderShell() {
  return render(
    <MemoryRouter initialEntries={["/nyc"]}>
      <Routes>
        <Route element={<AppShell />}>
          <Route path="/nyc" element={<div>Conditions content</div>} />
        </Route>
      </Routes>
    </MemoryRouter>,
  );
}

beforeEach(() => {
  window.localStorage.clear();
  resetPreferenceRuntimeForTests();
  resetInstallPromptStoreForTests();
});

afterEach(() => {
  vi.unstubAllGlobals();
});

test("shows iOS manual offer on the 5th visit recorded before render and dismisses cleanly", () => {
  stubEnv({ userAgent: IOS_SAFARI_UA });
  writeAppPreferences({
    version: 1,
    installPrompt: { organicVisitCount: 4 },
  });

  // Matches main.tsx: record visit synchronously before first render.
  recordOrganicVisitIfEligible();
  renderShell();

  const offer = screen.getByRole("complementary", {
    name: "Add to home screen",
  });
  expect(offer).toBeInTheDocument();
  expect(offer).toHaveTextContent(/Tap\s+Share, then Add to Home Screen/);
  expect(screen.queryByRole("button", { name: "Install" })).toBeNull();
  expect(screen.getByRole("main")).toHaveClass(
    "pb-[calc(7rem+env(safe-area-inset-bottom))]",
  );
  expect(readAppPreferences().installPrompt?.lastSeenAt).toBeTruthy();

  fireEvent.click(
    screen.getByRole("button", { name: "Dismiss install offer" }),
  );
  expect(
    screen.queryByRole("complementary", { name: "Add to home screen" }),
  ).toBeNull();
  expect(screen.getByRole("main")).not.toHaveClass(
    "pb-[calc(7rem+env(safe-area-inset-bottom))]",
  );
  expect(readAppPreferences().installPrompt?.dismissCount).toBe(1);
  expect(readAppPreferences().installPrompt?.dismissedAt).toBeTruthy();
});

test("shows three-dot menu step on iOS Safari 26+", () => {
  stubEnv({ userAgent: IOS_SAFARI_26_UA });
  writeAppPreferences({
    version: 1,
    installPrompt: { organicVisitCount: 5 },
  });

  renderShell();

  const offer = screen.getByRole("complementary", {
    name: "Add to home screen",
  });
  expect(offer).toHaveTextContent(
    /Tap\s+•••\s+→then\s+Share, then Add to Home Screen/,
  );
});

test("captures beforeinstallprompt fired before React mounts and installs on click", async () => {
  stubEnv({ userAgent: ANDROID_CHROME_UA, userAgentDataMobile: true });
  writeAppPreferences({
    version: 1,
    installPrompt: { organicVisitCount: 5 },
  });
  initInstallPromptCapture();

  const prompt = vi.fn().mockResolvedValue(undefined);
  const event = new Event("beforeinstallprompt", {
    cancelable: true,
  }) as BeforeInstallPromptEvent;
  Object.defineProperty(event, "prompt", { value: prompt });
  Object.defineProperty(event, "userChoice", {
    value: Promise.resolve({ outcome: "accepted" as const, platform: "web" }),
  });

  // Event fires before React mounts.
  window.dispatchEvent(event);
  renderShell();

  expect(
    screen.getByRole("complementary", { name: "Add to home screen" }),
  ).toBeInTheDocument();
  expect(screen.getByText("Check conditions in one tap.")).toBeInTheDocument();

  await act(async () => {
    fireEvent.click(screen.getByRole("button", { name: "Install" }));
  });

  expect(prompt).toHaveBeenCalledTimes(1);
  expect(
    screen.queryByRole("complementary", { name: "Add to home screen" }),
  ).toBeNull();
  expect(readAppPreferences().installPrompt?.installedAt).toBeTruthy();
});

test("disables both buttons while native install dialog is pending and counts decline as one dismissal", async () => {
  stubEnv({ userAgent: ANDROID_CHROME_UA, userAgentDataMobile: true });
  writeAppPreferences({
    version: 1,
    installPrompt: { organicVisitCount: 5 },
  });
  initInstallPromptCapture();
  renderShell();

  let resolveChoice!: (choice: {
    outcome: "accepted" | "dismissed";
    platform: string;
  }) => void;
  const event = new Event("beforeinstallprompt", {
    cancelable: true,
  }) as BeforeInstallPromptEvent;
  Object.defineProperty(event, "prompt", {
    value: vi.fn().mockResolvedValue(undefined),
  });
  Object.defineProperty(event, "userChoice", {
    value: new Promise((resolve) => {
      resolveChoice = resolve;
    }),
  });

  act(() => {
    window.dispatchEvent(event);
  });

  const installButton = screen.getByRole("button", { name: "Install" });
  const dismissButton = screen.getByRole("button", {
    name: "Dismiss install offer",
  });

  fireEvent.click(installButton);
  expect(installButton).toBeDisabled();
  expect(dismissButton).toBeDisabled();

  await act(async () => {
    resolveChoice({ outcome: "dismissed", platform: "web" });
  });

  expect(
    screen.queryByRole("complementary", { name: "Add to home screen" }),
  ).toBeNull();
  expect(readAppPreferences().installPrompt?.dismissCount).toBe(1);
});

test("hides without recording dismissal when native prompt() rejects", async () => {
  stubEnv({ userAgent: ANDROID_CHROME_UA, userAgentDataMobile: true });
  writeAppPreferences({
    version: 1,
    installPrompt: { organicVisitCount: 5 },
  });
  initInstallPromptCapture();
  renderShell();

  const event = new Event("beforeinstallprompt", {
    cancelable: true,
  }) as BeforeInstallPromptEvent;
  Object.defineProperty(event, "prompt", {
    value: vi.fn().mockRejectedValue(new Error("user gesture required")),
  });
  Object.defineProperty(event, "userChoice", {
    value: new Promise(() => {}),
  });

  act(() => {
    window.dispatchEvent(event);
  });

  await act(async () => {
    fireEvent.click(screen.getByRole("button", { name: "Install" }));
  });

  expect(
    screen.queryByRole("complementary", { name: "Add to home screen" }),
  ).toBeNull();
  expect(readAppPreferences().installPrompt?.dismissCount).toBeUndefined();
});

test("hides the offer inside an installed standalone app", () => {
  stubEnv({ userAgent: IOS_SAFARI_UA, standalone: true });
  writeAppPreferences({
    version: 1,
    installPrompt: { organicVisitCount: 10 },
  });

  renderShell();

  expect(
    screen.queryByRole("complementary", { name: "Add to home screen" }),
  ).toBeNull();
});

test("keeps the offer hidden after dismiss when localStorage writes fail, even if another tab writes unrelated preferences", () => {
  stubEnv({ userAgent: IOS_SAFARI_UA });
  writeAppPreferences({
    version: 1,
    installPrompt: { organicVisitCount: 5 },
  });
  initInstallPromptCapture();
  const setItem = vi
    .spyOn(Storage.prototype, "setItem")
    .mockImplementation(() => {
      throw new Error("quota exceeded");
    });

  renderShell();

  expect(
    screen.getByRole("complementary", { name: "Add to home screen" }),
  ).toBeInTheDocument();

  fireEvent.click(
    screen.getByRole("button", { name: "Dismiss install offer" }),
  );
  expect(
    screen.queryByRole("complementary", { name: "Add to home screen" }),
  ).toBeNull();

  // Another tab changes temperatureUnit/location; dismissed bar stays hidden.
  act(() => {
    window.dispatchEvent(
      new StorageEvent("storage", {
        key: PREFERENCES_STORAGE_KEY,
        oldValue: JSON.stringify({
          version: 1,
          installPrompt: { organicVisitCount: 5 },
        }),
        newValue: JSON.stringify({
          version: 1,
          lastLocationCode: "sfo",
          temperatureUnit: "C",
          installPrompt: { organicVisitCount: 5 },
        }),
      }),
    );
  });

  expect(
    screen.queryByRole("complementary", { name: "Add to home screen" }),
  ).toBeNull();

  setItem.mockRestore();
});
