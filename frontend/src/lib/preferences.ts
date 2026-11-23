export const PREFERENCES_STORAGE_KEY = "shallweswim.appPreferences";
const PREFERENCES_VERSION = 1;

export type TemperatureUnit = "F" | "C";

export type InstallPromptPreferences = {
  dismissCount?: number;
  dismissedAt?: string;
  installedAt?: string;
  lastSeenAt?: string;
  organicVisitCount: number;
};

export type AppPreferences = {
  installPrompt?: InstallPromptPreferences;
  lastLocationCode?: string;
  temperatureUnit?: TemperatureUnit;
  version: typeof PREFERENCES_VERSION;
};

let appVisitRecordedForThisPage = false;

export function readAppPreferences(): AppPreferences {
  try {
    return parseAppPreferences(
      window.localStorage.getItem(PREFERENCES_STORAGE_KEY),
    );
  } catch {
    return defaultPreferences();
  }
}

/** The preferences a raw stored value (or a storage event's old/new value) holds. */
export function parseAppPreferences(raw: string | null): AppPreferences {
  if (!raw) {
    return defaultPreferences();
  }
  try {
    return normalizePreferences(JSON.parse(raw));
  } catch {
    return defaultPreferences();
  }
}

export function writeAppPreferences(preferences: AppPreferences): boolean {
  try {
    window.localStorage.setItem(
      PREFERENCES_STORAGE_KEY,
      JSON.stringify(normalizePreferences(preferences)),
    );
    return true;
  } catch {
    // Preference persistence is best-effort; storage can be unavailable.
    return false;
  }
}

export function updateAppPreferences(
  update: (preferences: AppPreferences) => AppPreferences,
): boolean {
  return writeAppPreferences(update(readAppPreferences()));
}

export function getLastLocationCode() {
  return readAppPreferences().lastLocationCode ?? null;
}

export function setLastLocationCode(locationCode: string) {
  updateAppPreferences((preferences) => ({
    ...preferences,
    lastLocationCode: locationCode,
  }));
}

export function clearLastLocationCode() {
  updateAppPreferences((preferences) => {
    const { lastLocationCode: _lastLocationCode, ...nextPreferences } =
      preferences;
    return nextPreferences;
  });
}

export function getTemperatureUnit() {
  return readAppPreferences().temperatureUnit ?? null;
}

export function setTemperatureUnit(unit: TemperatureUnit) {
  updateAppPreferences((preferences) => ({
    ...preferences,
    temperatureUnit: unit,
  }));
}

export function recordAppVisit() {
  if (appVisitRecordedForThisPage) {
    return readAppPreferences();
  }

  appVisitRecordedForThisPage = true;
  const preferences = readAppPreferences();
  const installPrompt = preferences.installPrompt ?? { organicVisitCount: 0 };
  const nextPreferences = {
    ...preferences,
    installPrompt: {
      ...installPrompt,
      organicVisitCount: installPrompt.organicVisitCount + 1,
    },
  };

  writeAppPreferences(nextPreferences);
  return nextPreferences;
}

export function getInstallPromptDismissCount(
  installPrompt: InstallPromptPreferences | undefined,
) {
  if (!installPrompt) {
    return 0;
  }
  return installPrompt.dismissCount ?? (installPrompt.dismissedAt ? 1 : 0);
}

export function recordInstallPromptDismissal(dismissedAt: string): boolean {
  return updateAppPreferences((preferences) => {
    const installPrompt = preferences.installPrompt ?? { organicVisitCount: 0 };
    const priorCount = getInstallPromptDismissCount(installPrompt);
    return {
      ...preferences,
      installPrompt: {
        ...installPrompt,
        dismissCount: priorCount + 1,
        dismissedAt,
      },
    };
  });
}

export function recordInstallPromptInstalled(installedAt: string): boolean {
  return updateAppPreferences((preferences) => {
    const installPrompt = preferences.installPrompt ?? { organicVisitCount: 0 };
    return {
      ...preferences,
      installPrompt: {
        ...installPrompt,
        installedAt,
      },
    };
  });
}

export function recordInstallPromptSeen(lastSeenAt: string): boolean {
  return updateAppPreferences((preferences) => {
    const installPrompt = preferences.installPrompt ?? { organicVisitCount: 0 };
    return {
      ...preferences,
      installPrompt: {
        ...installPrompt,
        lastSeenAt,
      },
    };
  });
}

export function resetPreferenceRuntimeForTests() {
  appVisitRecordedForThisPage = false;
}

function normalizePreferences(value: unknown): AppPreferences {
  if (!isObject(value) || value.version !== PREFERENCES_VERSION) {
    return defaultPreferences();
  }

  const preferences: AppPreferences = {
    version: PREFERENCES_VERSION,
  };

  if (typeof value.lastLocationCode === "string" && value.lastLocationCode) {
    preferences.lastLocationCode = value.lastLocationCode;
  }

  if (value.temperatureUnit === "F" || value.temperatureUnit === "C") {
    preferences.temperatureUnit = value.temperatureUnit;
  }

  if (isObject(value.installPrompt)) {
    const count = value.installPrompt.organicVisitCount;
    preferences.installPrompt = {
      organicVisitCount:
        typeof count === "number" && Number.isFinite(count) && count >= 0
          ? Math.floor(count)
          : 0,
    };

    const dismissCount = value.installPrompt.dismissCount;
    if (
      typeof dismissCount === "number" &&
      Number.isFinite(dismissCount) &&
      dismissCount >= 1
    ) {
      preferences.installPrompt.dismissCount = Math.floor(dismissCount);
    }
    if (
      typeof value.installPrompt.dismissedAt === "string" &&
      value.installPrompt.dismissedAt
    ) {
      preferences.installPrompt.dismissedAt = value.installPrompt.dismissedAt;
    }
    if (
      typeof value.installPrompt.installedAt === "string" &&
      value.installPrompt.installedAt
    ) {
      preferences.installPrompt.installedAt = value.installPrompt.installedAt;
    }
    if (
      typeof value.installPrompt.lastSeenAt === "string" &&
      value.installPrompt.lastSeenAt
    ) {
      preferences.installPrompt.lastSeenAt = value.installPrompt.lastSeenAt;
    }
  }

  return preferences;
}

function defaultPreferences(): AppPreferences {
  return { version: PREFERENCES_VERSION };
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}
