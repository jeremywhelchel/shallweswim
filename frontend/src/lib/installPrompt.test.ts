import {
  type BeforeInstallPromptEvent,
  dismissInstallOffer,
  evaluateInstallOffer,
  getInstallPromptStoreVersion,
  getNativePromptAvailability,
  getUnsavedInstallFallback,
  hasDeferredInstallPrompt,
  INSTALL_OFFER_MIN_VISITS,
  INSTALL_OFFER_SNOOZE_MS,
  type InstallPromptEnvironment,
  initInstallPromptCapture,
  isAllowlistedIosBrowser,
  isIosDevice,
  isMobileDevice,
  readBrowserEnvironment,
  recordOrganicVisitIfEligible,
  resetInstallPromptStoreForTests,
  subscribeInstallPromptStore,
  triggerNativeInstallPrompt,
  usesIosSafariMoreMenu,
} from "./installPrompt";
import {
  PREFERENCES_STORAGE_KEY,
  readAppPreferences,
  resetPreferenceRuntimeForTests,
  writeAppPreferences,
} from "./preferences";

const NOW_MS = Date.parse("2026-11-22T12:00:00.000Z");

const IOS_SAFARI_UA =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1";
const IOS_SAFARI_26_UA =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Mobile/15E148 Safari/604.1";
const IPAD_DESKTOP_SAFARI_UA =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15";
const IPAD_DESKTOP_SAFARI_26_UA =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.1 Safari/605.1.15";
const IOS_CHROME_UA =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/130.0.6723.90 Mobile/15E148 Safari/604.1";
const IOS_FIREFOX_UA =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) FxiOS/132.0 Mobile/15E148 Safari/605.1.15";
const IOS_EDGE_UA =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) EdgiOS/130.0.2849.68 Version/26.0 Mobile/15E148 Safari/605.1.15";
const IOS_INSTAGRAM_UA =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/22A3354 Instagram 350.0.0.0";
const IOS_FACEBOOK_UA =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/22A3354 [FBAN/FBIOS;FBAV/480.0.0]";
const IOS_GSA_UA =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) GSA/340.0.0 Mobile/15E148 Safari/604.1";
const IOS_WEBVIEW_UA =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148";
const ANDROID_CHROME_UA =
  "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Mobile Safari/537.36";
const ANDROID_TABLET_CHROME_UA =
  "Mozilla/5.0 (Linux; Android 14; SM-X700) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36";
const ANDROID_FIREFOX_UA =
  "Mozilla/5.0 (Android 14; Mobile; rv:132.0) Gecko/132.0 Firefox/132.0";
const DESKTOP_CHROME_UA =
  "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36";
const DESKTOP_MAC_SAFARI_UA =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15";

const NO_PROMPT = { available: false, isInstalling: false };
const READY_PROMPT = { available: true, isInstalling: false };
const INSTALLING_PROMPT = { available: false, isInstalling: true };

function makeEnv(
  overrides: Partial<InstallPromptEnvironment> = {},
): InstallPromptEnvironment {
  return {
    isEmbed: false,
    isStandalone: false,
    maxTouchPoints: 5,
    userAgent: ANDROID_CHROME_UA,
    userAgentDataMobile: true,
    ...overrides,
  };
}

function createSyntheticBeforeInstallPrompt(outcome: "accepted" | "dismissed") {
  const prompt = vi.fn().mockResolvedValue(undefined);
  const event = new Event("beforeinstallprompt", {
    cancelable: true,
  }) as BeforeInstallPromptEvent;
  Object.defineProperty(event, "prompt", { value: prompt });
  Object.defineProperty(event, "userChoice", {
    value: Promise.resolve({ outcome, platform: "web" }),
  });
  return { event, prompt };
}

function stubBrowserGlobals({
  pathname = "/nyc",
  standalone = false,
  standaloneMedia = false,
  userAgent = ANDROID_CHROME_UA,
  maxTouchPoints = 5,
  userAgentDataMobile,
}: {
  pathname?: string;
  standalone?: boolean;
  standaloneMedia?: boolean;
  userAgent?: string;
  maxTouchPoints?: number;
  userAgentDataMobile?: boolean;
}) {
  window.history.replaceState({}, "", pathname);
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

beforeEach(() => {
  window.localStorage.clear();
  resetPreferenceRuntimeForTests();
  resetInstallPromptStoreForTests();
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("device and browser detection", () => {
  test("allowlists iOS Safari, Chrome, Firefox, Edge, and iPadOS desktop-mode Safari", () => {
    expect(
      isAllowlistedIosBrowser(
        makeEnv({ userAgent: IOS_SAFARI_UA, userAgentDataMobile: undefined }),
      ),
    ).toBe(true);
    expect(
      isAllowlistedIosBrowser(
        makeEnv({
          userAgent: IPAD_DESKTOP_SAFARI_UA,
          maxTouchPoints: 5,
          userAgentDataMobile: undefined,
        }),
      ),
    ).toBe(true);
    expect(
      isAllowlistedIosBrowser(
        makeEnv({ userAgent: IOS_CHROME_UA, userAgentDataMobile: undefined }),
      ),
    ).toBe(true);
    expect(
      isAllowlistedIosBrowser(
        makeEnv({ userAgent: IOS_FIREFOX_UA, userAgentDataMobile: undefined }),
      ),
    ).toBe(true);
    expect(
      isAllowlistedIosBrowser(
        makeEnv({ userAgent: IOS_EDGE_UA, userAgentDataMobile: undefined }),
      ),
    ).toBe(true);
  });

  test("flags Safari 26+ on iOS and iPadOS as using the three-dot menu, but not older Safari or alt iOS browsers", () => {
    expect(
      usesIosSafariMoreMenu(
        makeEnv({
          userAgent: IOS_SAFARI_26_UA,
          userAgentDataMobile: undefined,
        }),
      ),
    ).toBe(true);
    expect(
      usesIosSafariMoreMenu(
        makeEnv({
          userAgent: IPAD_DESKTOP_SAFARI_26_UA,
          maxTouchPoints: 5,
          userAgentDataMobile: undefined,
        }),
      ),
    ).toBe(true);
    expect(
      usesIosSafariMoreMenu(
        makeEnv({ userAgent: IOS_SAFARI_UA, userAgentDataMobile: undefined }),
      ),
    ).toBe(false);
    expect(
      usesIosSafariMoreMenu(
        makeEnv({ userAgent: IOS_CHROME_UA, userAgentDataMobile: undefined }),
      ),
    ).toBe(false);
    expect(
      usesIosSafariMoreMenu(
        makeEnv({ userAgent: IOS_EDGE_UA, userAgentDataMobile: undefined }),
      ),
    ).toBe(false);
  });

  test("excludes iOS in-app browsers and generic WKWebViews", () => {
    for (const ua of [
      IOS_INSTAGRAM_UA,
      IOS_FACEBOOK_UA,
      IOS_GSA_UA,
      IOS_WEBVIEW_UA,
    ]) {
      const env = makeEnv({ userAgent: ua, userAgentDataMobile: undefined });
      expect(isIosDevice(env)).toBe(true);
      expect(isAllowlistedIosBrowser(env)).toBe(false);
    }
  });

  test("includes Android tablets even when userAgentData.mobile is false", () => {
    expect(
      isMobileDevice(
        makeEnv({
          userAgent: ANDROID_TABLET_CHROME_UA,
          maxTouchPoints: 10,
          userAgentDataMobile: false,
        }),
      ),
    ).toBe(true);
  });

  test("excludes desktop browsers including touchscreen Windows laptops", () => {
    expect(
      isMobileDevice(
        makeEnv({
          userAgent: DESKTOP_CHROME_UA,
          maxTouchPoints: 10,
          userAgentDataMobile: false,
        }),
      ),
    ).toBe(false);
    expect(
      isMobileDevice(
        makeEnv({
          userAgent: DESKTOP_MAC_SAFARI_UA,
          maxTouchPoints: 0,
          userAgentDataMobile: undefined,
        }),
      ),
    ).toBe(false);
  });
});

describe("evaluateInstallOffer", () => {
  test("stays ineligible until 5 organic visits", () => {
    const iosEnv = makeEnv({
      userAgent: IOS_SAFARI_UA,
      userAgentDataMobile: undefined,
    });
    expect(
      evaluateInstallOffer(
        { organicVisitCount: INSTALL_OFFER_MIN_VISITS - 1 },
        iosEnv,
        NO_PROMPT,
        NOW_MS,
      ),
    ).toEqual({ kind: "ineligible" });
    expect(
      evaluateInstallOffer(
        { organicVisitCount: INSTALL_OFFER_MIN_VISITS },
        iosEnv,
        NO_PROMPT,
        NOW_MS,
      ),
    ).toEqual({ kind: "ready", mode: "ios-manual", shareViaMoreMenu: false });
    expect(
      evaluateInstallOffer(
        { organicVisitCount: INSTALL_OFFER_MIN_VISITS },
        makeEnv({
          userAgent: IOS_SAFARI_26_UA,
          userAgentDataMobile: undefined,
        }),
        NO_PROMPT,
        NOW_MS,
      ),
    ).toEqual({ kind: "ready", mode: "ios-manual", shareViaMoreMenu: true });
  });

  test("returns native mode on Android only when beforeinstallprompt is captured or installing", () => {
    const androidEnv = makeEnv({ userAgent: ANDROID_CHROME_UA });
    expect(
      evaluateInstallOffer(
        { organicVisitCount: 5 },
        androidEnv,
        NO_PROMPT,
        NOW_MS,
      ),
    ).toEqual({ kind: "waiting_for_prompt" });
    expect(
      evaluateInstallOffer(
        { organicVisitCount: 5 },
        androidEnv,
        READY_PROMPT,
        NOW_MS,
      ),
    ).toEqual({ kind: "ready", mode: "native", isInstalling: false });
    expect(
      evaluateInstallOffer(
        { organicVisitCount: 5 },
        androidEnv,
        INSTALLING_PROMPT,
        NOW_MS,
      ),
    ).toEqual({ kind: "ready", mode: "native", isInstalling: true });

    // Firefox Android never fires beforeinstallprompt and stays silent.
    const firefoxAndroidEnv = makeEnv({
      userAgent: ANDROID_FIREFOX_UA,
      userAgentDataMobile: undefined,
    });
    expect(
      evaluateInstallOffer(
        { organicVisitCount: 10 },
        firefoxAndroidEnv,
        NO_PROMPT,
        NOW_MS,
      ),
    ).toEqual({ kind: "waiting_for_prompt" });
  });

  test("suppresses inside standalone apps, embeds, and desktop browsers", () => {
    expect(
      evaluateInstallOffer(
        { organicVisitCount: 10 },
        makeEnv({ isStandalone: true }),
        READY_PROMPT,
        NOW_MS,
      ),
    ).toEqual({ kind: "ineligible" });
    expect(
      evaluateInstallOffer(
        { organicVisitCount: 10 },
        makeEnv({ isEmbed: true }),
        READY_PROMPT,
        NOW_MS,
      ),
    ).toEqual({ kind: "ineligible" });
    expect(
      evaluateInstallOffer(
        { organicVisitCount: 10 },
        makeEnv({
          userAgent: DESKTOP_CHROME_UA,
          maxTouchPoints: 0,
          userAgentDataMobile: false,
        }),
        READY_PROMPT,
        NOW_MS,
      ),
    ).toEqual({ kind: "ineligible" });
  });

  test("snoozes for 90 days on first dismissal and hides permanently on second", () => {
    const iosEnv = makeEnv({
      userAgent: IOS_SAFARI_UA,
      userAgentDataMobile: undefined,
    });
    const firstDismissedAt = new Date(NOW_MS).toISOString();

    expect(
      evaluateInstallOffer(
        {
          organicVisitCount: 5,
          dismissCount: 1,
          dismissedAt: firstDismissedAt,
        },
        iosEnv,
        NO_PROMPT,
        NOW_MS + INSTALL_OFFER_SNOOZE_MS - 1,
      ),
    ).toEqual({ kind: "snoozed", untilMs: NOW_MS + INSTALL_OFFER_SNOOZE_MS });

    expect(
      evaluateInstallOffer(
        {
          organicVisitCount: 5,
          dismissCount: 1,
          dismissedAt: firstDismissedAt,
        },
        iosEnv,
        NO_PROMPT,
        NOW_MS + INSTALL_OFFER_SNOOZE_MS,
      ),
    ).toEqual({ kind: "ready", mode: "ios-manual", shareViaMoreMenu: false });

    // Legacy record without dismissCount behaves as first dismissal.
    expect(
      evaluateInstallOffer(
        {
          organicVisitCount: 5,
          dismissedAt: firstDismissedAt,
        },
        iosEnv,
        NO_PROMPT,
        NOW_MS + 1000,
      ),
    ).toEqual({ kind: "snoozed", untilMs: NOW_MS + INSTALL_OFFER_SNOOZE_MS });

    // Second dismissal is permanent regardless of elapsed time.
    expect(
      evaluateInstallOffer(
        {
          organicVisitCount: 50,
          dismissCount: 2,
          dismissedAt: firstDismissedAt,
        },
        iosEnv,
        NO_PROMPT,
        NOW_MS + INSTALL_OFFER_SNOOZE_MS * 10,
      ),
    ).toEqual({ kind: "dismissed" });
  });

  test("permanently suppresses once installed", () => {
    expect(
      evaluateInstallOffer(
        {
          organicVisitCount: 10,
          installedAt: "2026-11-20T00:00:00.000Z",
        },
        makeEnv({ userAgent: ANDROID_CHROME_UA }),
        READY_PROMPT,
        NOW_MS,
      ),
    ).toEqual({ kind: "installed" });
  });
});

describe("browser event capture, dismissal, and cross-tab sync", () => {
  test("suppresses mini-infobar and captures beforeinstallprompt on mobile app pages only", () => {
    stubBrowserGlobals({
      userAgent: DESKTOP_CHROME_UA,
      maxTouchPoints: 0,
      userAgentDataMobile: false,
    });
    initInstallPromptCapture();

    const desktopEvent = createSyntheticBeforeInstallPrompt("accepted").event;
    window.dispatchEvent(desktopEvent);
    expect(desktopEvent.defaultPrevented).toBe(false);
    expect(hasDeferredInstallPrompt()).toBe(false);

    stubBrowserGlobals({
      pathname: "/nyc/embed",
      userAgent: ANDROID_CHROME_UA,
      maxTouchPoints: 5,
      userAgentDataMobile: true,
    });
    const embedEvent = createSyntheticBeforeInstallPrompt("accepted").event;
    window.dispatchEvent(embedEvent);
    expect(embedEvent.defaultPrevented).toBe(false);
    expect(hasDeferredInstallPrompt()).toBe(false);

    stubBrowserGlobals({
      pathname: "/nyc",
      userAgent: ANDROID_CHROME_UA,
      maxTouchPoints: 5,
      userAgentDataMobile: true,
    });
    const mobileEvent = createSyntheticBeforeInstallPrompt("accepted").event;
    window.dispatchEvent(mobileEvent);
    expect(mobileEvent.defaultPrevented).toBe(true);
    expect(hasDeferredInstallPrompt()).toBe(true);
  });

  test("first persisted dismissal evaluates as snoozed rather than permanent dismissed", () => {
    stubBrowserGlobals({ userAgent: IOS_SAFARI_UA, maxTouchPoints: 5 });
    writeAppPreferences({
      version: 1,
      installPrompt: { organicVisitCount: 5 },
    });

    dismissInstallOffer(new Date(NOW_MS));

    expect(getUnsavedInstallFallback()).toBeNull();
    expect(
      evaluateInstallOffer(
        readAppPreferences().installPrompt,
        readBrowserEnvironment(),
        getNativePromptAvailability(),
        NOW_MS + 1000,
        getUnsavedInstallFallback(),
      ),
    ).toEqual({ kind: "snoozed", untilMs: NOW_MS + INSTALL_OFFER_SNOOZE_MS });
  });

  test("guards dismissInstallOffer while native prompt is in flight so decline cannot double-count", async () => {
    stubBrowserGlobals({
      userAgent: ANDROID_CHROME_UA,
      maxTouchPoints: 5,
      userAgentDataMobile: true,
    });
    writeAppPreferences({
      version: 1,
      installPrompt: { organicVisitCount: 5 },
    });
    initInstallPromptCapture();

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
    window.dispatchEvent(event);

    const pending = triggerNativeInstallPrompt(new Date(NOW_MS));
    expect(getNativePromptAvailability()).toEqual({
      available: false,
      isInstalling: true,
    });

    // Attempting to dismiss while Chrome's install dialog is open is ignored.
    dismissInstallOffer(new Date(NOW_MS));
    expect(readAppPreferences().installPrompt?.dismissCount).toBeUndefined();

    resolveChoice({ outcome: "dismissed", platform: "web" });
    expect(await pending).toBe("dismissed");
    expect(readAppPreferences().installPrompt?.dismissCount).toBe(1);
  });

  test("records install on acceptance and dismissal on decline", async () => {
    stubBrowserGlobals({
      userAgent: ANDROID_CHROME_UA,
      maxTouchPoints: 5,
      userAgentDataMobile: true,
    });
    writeAppPreferences({
      version: 1,
      installPrompt: { organicVisitCount: 5 },
    });
    initInstallPromptCapture();

    const declined = createSyntheticBeforeInstallPrompt("dismissed");
    window.dispatchEvent(declined.event);
    expect(
      await triggerNativeInstallPrompt(new Date("2026-11-22T12:00:00.000Z")),
    ).toBe("dismissed");
    expect(declined.prompt).toHaveBeenCalledTimes(1);
    expect(readAppPreferences().installPrompt).toEqual({
      organicVisitCount: 5,
      dismissCount: 1,
      dismissedAt: "2026-11-22T12:00:00.000Z",
    });

    const accepted = createSyntheticBeforeInstallPrompt("accepted");
    window.dispatchEvent(accepted.event);
    expect(
      await triggerNativeInstallPrompt(new Date("2027-03-01T12:00:00.000Z")),
    ).toBe("accepted");
    expect(accepted.prompt).toHaveBeenCalledTimes(1);
    expect(readAppPreferences().installPrompt?.installedAt).toBe(
      "2027-03-01T12:00:00.000Z",
    );
  });

  test("appinstalled clears the deferred prompt and marks installed", () => {
    stubBrowserGlobals({
      userAgent: ANDROID_CHROME_UA,
      maxTouchPoints: 5,
      userAgentDataMobile: true,
    });
    initInstallPromptCapture();
    window.dispatchEvent(createSyntheticBeforeInstallPrompt("accepted").event);
    expect(hasDeferredInstallPrompt()).toBe(true);

    window.dispatchEvent(new Event("appinstalled"));
    expect(hasDeferredInstallPrompt()).toBe(false);
    expect(readAppPreferences().installPrompt?.installedAt).toBeTruthy();
  });

  test("cross-tab storage events ignore unrelated preference writes and sync installPrompt changes", () => {
    stubBrowserGlobals({ userAgent: IOS_SAFARI_UA, maxTouchPoints: 5 });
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
    dismissInstallOffer(new Date(NOW_MS));
    setItem.mockRestore();
    expect(getUnsavedInstallFallback()).toBe("dismissed");

    const listener = vi.fn();
    const unsubscribe = subscribeInstallPromptStore(listener);
    const versionBefore = getInstallPromptStoreVersion();

    // Unrelated preference writes (location, unit, lastSeenAt) must not
    // clear unsavedFallback or notify subscribers.
    window.dispatchEvent(
      new StorageEvent("storage", {
        key: PREFERENCES_STORAGE_KEY,
        oldValue: JSON.stringify({
          version: 1,
          lastLocationCode: "nyc",
          installPrompt: { organicVisitCount: 5 },
        }),
        newValue: JSON.stringify({
          version: 1,
          lastLocationCode: "sfo",
          temperatureUnit: "C",
          installPrompt: {
            organicVisitCount: 5,
            lastSeenAt: "2026-11-22T12:05:00.000Z",
          },
        }),
      }),
    );
    expect(getUnsavedInstallFallback()).toBe("dismissed");
    expect(listener).not.toHaveBeenCalled();
    expect(getInstallPromptStoreVersion()).toBe(versionBefore);

    // A decision-affecting installPrompt change clears fallback and notifies.
    window.dispatchEvent(
      new StorageEvent("storage", {
        key: PREFERENCES_STORAGE_KEY,
        oldValue: JSON.stringify({
          version: 1,
          installPrompt: { organicVisitCount: 5 },
        }),
        newValue: JSON.stringify({
          version: 1,
          installPrompt: {
            organicVisitCount: 5,
            installedAt: "2026-11-22T12:10:00.000Z",
          },
        }),
      }),
    );
    expect(getUnsavedInstallFallback()).toBeNull();
    expect(listener).toHaveBeenCalledTimes(1);

    // Clearing all storage (key === null) also resets fallback and notifies.
    window.dispatchEvent(new StorageEvent("storage", { key: null }));
    expect(listener).toHaveBeenCalledTimes(2);
    unsubscribe();
  });

  test("recordOrganicVisitIfEligible skips embeds and standalone launches", () => {
    stubBrowserGlobals({ pathname: "/nyc/embed" });
    recordOrganicVisitIfEligible();
    expect(readAppPreferences().installPrompt).toBeUndefined();

    stubBrowserGlobals({ pathname: "/nyc", standaloneMedia: true });
    recordOrganicVisitIfEligible();
    expect(readAppPreferences().installPrompt).toBeUndefined();

    stubBrowserGlobals({ pathname: "/nyc", standaloneMedia: false });
    recordOrganicVisitIfEligible();
    expect(readAppPreferences().installPrompt?.organicVisitCount).toBe(1);
  });
});
