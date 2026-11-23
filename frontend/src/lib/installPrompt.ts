import {
  getInstallPromptDismissCount,
  type InstallPromptPreferences,
  PREFERENCES_STORAGE_KEY,
  parseAppPreferences,
  readAppPreferences,
  recordAppVisit,
  recordInstallPromptDismissal,
  recordInstallPromptInstalled,
  recordInstallPromptSeen,
} from "./preferences";

export const INSTALL_OFFER_MIN_VISITS = 5;
export const INSTALL_OFFER_SNOOZE_DAYS = 90;
export const INSTALL_OFFER_SNOOZE_MS =
  INSTALL_OFFER_SNOOZE_DAYS * 24 * 60 * 60 * 1000;
export const INSTALL_OFFER_PERMANENT_DISMISS_COUNT = 2;

const EMBED_PATH_PATTERN = /^\/[^/]+\/embed\/?$/;
const IOS_DEVICE_PATTERN = /iPhone|iPad|iPod/i;
const MACINTOSH_PATTERN = /Macintosh/i;
const IOS_ALT_BROWSER_PATTERN = /(?:CriOS|FxiOS|EdgiOS)\//i;
const IOS_SAFARI_VERSION_PATTERN = /Version\/(\d+)(?:\.\d+)*/i;
const IOS_SAFARI_MORE_MENU_MIN_MAJOR = 26;
const IOS_EXCLUDED_SAFARI_TOKEN_PATTERN =
  /(?:OPiOS|DuckDuckGo|GSA|FBAN|FBAV|FBIOS|Instagram|Line\/|MicroMessenger|Twitter|LinkedInApp|Snapchat|TikTok|BytedanceWebview|Musical_ly|Barcelona|WhatsApp|Slack|Pinterest|Reddit|Focus\/|Klar\/|YaBrowser|Vivaldi|Brave)/i;
const MOBILE_UA_PATTERN = /Android|Mobile|IEMobile|Opera Mini/i;

export type InstallOfferReadyState =
  | { kind: "ready"; mode: "native"; isInstalling: boolean }
  | { kind: "ready"; mode: "ios-manual"; shareViaMoreMenu: boolean };

export type InstallOfferState =
  | { kind: "ineligible" }
  | { kind: "snoozed"; untilMs: number }
  | { kind: "dismissed" }
  | { kind: "installed" }
  | { kind: "waiting_for_prompt" }
  | InstallOfferReadyState;

export type NativePromptAvailability = {
  available: boolean;
  isInstalling: boolean;
};

export type InstallPromptEnvironment = {
  isEmbed: boolean;
  isStandalone: boolean;
  maxTouchPoints: number;
  userAgent: string;
  userAgentDataMobile?: boolean;
};

export interface BeforeInstallPromptEvent extends Event {
  readonly platforms?: string[];
  readonly userChoice: Promise<{
    outcome: "accepted" | "dismissed";
    platform: string;
  }>;
  prompt(): Promise<void>;
}

type NavigatorWithExtensions = Navigator & {
  standalone?: boolean;
  userAgentData?: {
    mobile?: boolean;
  };
};

type UnsavedFallback = "dismissed" | "installed" | null;

let captureInitialized = false;
let deferredPrompt: BeforeInstallPromptEvent | null = null;
let installing = false;
let seenRecordedForThisPage = false;
let unsavedFallback: UnsavedFallback = null;
let storeVersion = 0;
const listeners = new Set<() => void>();

function notifyListeners() {
  storeVersion += 1;
  for (const listener of listeners) {
    listener();
  }
}

export function isEmbedPath(pathname: string) {
  return EMBED_PATH_PATTERN.test(pathname);
}

export function isStandaloneDisplayMode() {
  if (typeof window === "undefined") {
    return false;
  }
  const nav = window.navigator as NavigatorWithExtensions;
  if (nav.standalone === true) {
    return true;
  }
  return Boolean(window.matchMedia?.("(display-mode: standalone)").matches);
}

export function readBrowserEnvironment(): InstallPromptEnvironment {
  if (typeof window === "undefined") {
    return {
      isEmbed: false,
      isStandalone: false,
      maxTouchPoints: 0,
      userAgent: "",
    };
  }
  const nav = window.navigator as NavigatorWithExtensions;
  const maxTouchPoints =
    typeof nav.maxTouchPoints === "number" &&
    Number.isFinite(nav.maxTouchPoints)
      ? nav.maxTouchPoints
      : 0;

  return {
    isEmbed: isEmbedPath(window.location.pathname),
    isStandalone: isStandaloneDisplayMode(),
    maxTouchPoints,
    userAgent: nav.userAgent ?? "",
    userAgentDataMobile:
      typeof nav.userAgentData?.mobile === "boolean"
        ? nav.userAgentData.mobile
        : undefined,
  };
}

export function isIosDevice(env: InstallPromptEnvironment) {
  if (IOS_DEVICE_PATTERN.test(env.userAgent)) {
    return true;
  }
  return MACINTOSH_PATTERN.test(env.userAgent) && env.maxTouchPoints > 1;
}

export function isAllowlistedIosBrowser(env: InstallPromptEnvironment) {
  if (!isIosDevice(env)) {
    return false;
  }
  if (IOS_ALT_BROWSER_PATTERN.test(env.userAgent)) {
    return true;
  }
  return (
    /Version\//i.test(env.userAgent) &&
    /Safari\//i.test(env.userAgent) &&
    !IOS_EXCLUDED_SAFARI_TOKEN_PATTERN.test(env.userAgent)
  );
}

/**
 * Safari 26+ on iOS/iPadOS defaults to the Compact toolbar, where Share lives
 * inside the three-dot (•••) menu rather than directly on the bar.
 */
export function usesIosSafariMoreMenu(env: InstallPromptEnvironment) {
  if (
    !isAllowlistedIosBrowser(env) ||
    IOS_ALT_BROWSER_PATTERN.test(env.userAgent)
  ) {
    return false;
  }
  const match = IOS_SAFARI_VERSION_PATTERN.exec(env.userAgent);
  if (!match) {
    return false;
  }
  return Number.parseInt(match[1], 10) >= IOS_SAFARI_MORE_MENU_MIN_MAJOR;
}

export function isMobileDevice(env: InstallPromptEnvironment) {
  if (isIosDevice(env)) {
    return true;
  }
  if (env.userAgentDataMobile === true) {
    return true;
  }
  return MOBILE_UA_PATTERN.test(env.userAgent);
}

/**
 * Evaluates the install-offer lifecycle state from persisted preferences,
 * browser environment, deferred native prompt state, and clock time.
 */
export function evaluateInstallOffer(
  preferences: InstallPromptPreferences | undefined,
  env: InstallPromptEnvironment,
  nativePrompt: NativePromptAvailability,
  nowMs: number,
  fallback: UnsavedFallback = null,
): InstallOfferState {
  if (env.isEmbed || env.isStandalone || !isMobileDevice(env)) {
    return { kind: "ineligible" };
  }

  if (fallback === "installed" || preferences?.installedAt) {
    return { kind: "installed" };
  }

  if (fallback === "dismissed") {
    return { kind: "dismissed" };
  }

  const dismissCount = getInstallPromptDismissCount(preferences);
  if (dismissCount >= INSTALL_OFFER_PERMANENT_DISMISS_COUNT) {
    return { kind: "dismissed" };
  }

  if (dismissCount === 1 && preferences?.dismissedAt) {
    const dismissedMs = Date.parse(preferences.dismissedAt);
    if (
      Number.isFinite(dismissedMs) &&
      nowMs < dismissedMs + INSTALL_OFFER_SNOOZE_MS
    ) {
      return {
        kind: "snoozed",
        untilMs: dismissedMs + INSTALL_OFFER_SNOOZE_MS,
      };
    }
  }

  if ((preferences?.organicVisitCount ?? 0) < INSTALL_OFFER_MIN_VISITS) {
    return { kind: "ineligible" };
  }

  if (isIosDevice(env)) {
    return isAllowlistedIosBrowser(env)
      ? {
          kind: "ready",
          mode: "ios-manual",
          shareViaMoreMenu: usesIosSafariMoreMenu(env),
        }
      : { kind: "ineligible" };
  }

  return nativePrompt.available || nativePrompt.isInstalling
    ? { kind: "ready", mode: "native", isInstalling: nativePrompt.isInstalling }
    : { kind: "waiting_for_prompt" };
}

function isBeforeInstallPromptEvent(
  event: Event,
): event is BeforeInstallPromptEvent {
  const candidate = event as Partial<BeforeInstallPromptEvent>;
  return (
    typeof candidate.prompt === "function" && Boolean(candidate.userChoice)
  );
}

function handleBeforeInstallPrompt(event: Event) {
  const env = readBrowserEnvironment();
  if (env.isEmbed || env.isStandalone || !isMobileDevice(env)) {
    return;
  }
  event.preventDefault();
  if (isBeforeInstallPromptEvent(event)) {
    deferredPrompt = event;
    notifyListeners();
  }
}

function handleAppInstalled() {
  deferredPrompt = null;
  const persisted = recordInstallPromptInstalled(new Date().toISOString());
  unsavedFallback = persisted ? null : "installed";
  notifyListeners();
}

function decisionInstallPromptFields(raw: string | null) {
  const installPrompt = parseAppPreferences(raw).installPrompt;
  return {
    dismissCount: getInstallPromptDismissCount(installPrompt),
    dismissedAt: installPrompt?.dismissedAt ?? null,
    installedAt: installPrompt?.installedAt ?? null,
    organicVisitCount: installPrompt?.organicVisitCount ?? 0,
  };
}

function installPromptDecisionChanged(
  oldValue: string | null,
  newValue: string | null,
) {
  const previous = decisionInstallPromptFields(oldValue);
  const next = decisionInstallPromptFields(newValue);
  return (
    previous.organicVisitCount !== next.organicVisitCount ||
    previous.dismissCount !== next.dismissCount ||
    previous.dismissedAt !== next.dismissedAt ||
    previous.installedAt !== next.installedAt
  );
}

function handleStorage(event: StorageEvent) {
  if (event.key === null) {
    unsavedFallback = null;
    notifyListeners();
    return;
  }
  if (event.key !== PREFERENCES_STORAGE_KEY) {
    return;
  }
  if (!installPromptDecisionChanged(event.oldValue, event.newValue)) {
    return;
  }
  unsavedFallback = null;
  notifyListeners();
}

/**
 * Attaches early window listeners for `beforeinstallprompt`, `appinstalled`,
 * and cross-tab preference updates. Call before React mounts.
 */
export function initInstallPromptCapture() {
  if (captureInitialized || typeof window === "undefined") {
    return;
  }
  captureInitialized = true;
  window.addEventListener("beforeinstallprompt", handleBeforeInstallPrompt);
  window.addEventListener("appinstalled", handleAppInstalled);
  window.addEventListener("storage", handleStorage);
}

/**
 * Records an organic browser visit synchronously before first React render,
 * skipping embeds and standalone/installed launches.
 */
export function recordOrganicVisitIfEligible() {
  const env = readBrowserEnvironment();
  if (env.isEmbed || env.isStandalone) {
    return readAppPreferences();
  }
  return recordAppVisit();
}

export function subscribeInstallPromptStore(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function getInstallPromptStoreVersion() {
  return storeVersion;
}

export function hasDeferredInstallPrompt() {
  return deferredPrompt !== null;
}

export function getNativePromptAvailability(): NativePromptAvailability {
  return {
    available: deferredPrompt !== null,
    isInstalling: installing,
  };
}

export function getUnsavedInstallFallback() {
  return unsavedFallback;
}

export function recordInstallOfferSeenOnce(now: Date = new Date()) {
  if (seenRecordedForThisPage) {
    return;
  }
  seenRecordedForThisPage = true;
  recordInstallPromptSeen(now.toISOString());
}

export function dismissInstallOffer(now: Date = new Date()) {
  if (installing) {
    return;
  }
  const persisted = recordInstallPromptDismissal(now.toISOString());
  unsavedFallback = persisted ? null : "dismissed";
  notifyListeners();
}

export async function triggerNativeInstallPrompt(
  now: Date = new Date(),
): Promise<"accepted" | "dismissed" | "unavailable"> {
  if (!deferredPrompt || installing) {
    return "unavailable";
  }

  const prompt = deferredPrompt;
  deferredPrompt = null;
  installing = true;
  notifyListeners();

  try {
    await prompt.prompt();
    const choice = await prompt.userChoice;
    if (choice.outcome === "accepted") {
      const persisted = recordInstallPromptInstalled(now.toISOString());
      unsavedFallback = persisted ? null : "installed";
      return "accepted";
    }
    if (
      unsavedFallback !== "installed" &&
      !readAppPreferences().installPrompt?.installedAt
    ) {
      const persisted = recordInstallPromptDismissal(now.toISOString());
      unsavedFallback = persisted ? null : "dismissed";
    }
    return "dismissed";
  } catch {
    return "unavailable";
  } finally {
    installing = false;
    notifyListeners();
  }
}

export function resetInstallPromptStoreForTests() {
  if (captureInitialized && typeof window !== "undefined") {
    window.removeEventListener(
      "beforeinstallprompt",
      handleBeforeInstallPrompt,
    );
    window.removeEventListener("appinstalled", handleAppInstalled);
    window.removeEventListener("storage", handleStorage);
  }
  captureInitialized = false;
  deferredPrompt = null;
  installing = false;
  seenRecordedForThisPage = false;
  unsavedFallback = null;
  storeVersion = 0;
  listeners.clear();
}
