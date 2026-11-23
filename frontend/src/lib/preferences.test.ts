import {
  clearLastLocationCode,
  getLastLocationCode,
  getTemperatureUnit,
  readAppPreferences,
  recordAppVisit,
  recordInstallPromptDismissal,
  recordInstallPromptInstalled,
  recordInstallPromptSeen,
  resetPreferenceRuntimeForTests,
  setLastLocationCode,
  setTemperatureUnit,
  writeAppPreferences,
} from "./preferences";

const STORAGE_KEY = "shallweswim.appPreferences";

beforeEach(() => {
  window.localStorage.clear();
  resetPreferenceRuntimeForTests();
});

test("stores and reads the last selected location", () => {
  setLastLocationCode("sfo");

  expect(getLastLocationCode()).toBe("sfo");
  expect(readAppPreferences()).toEqual({
    version: 1,
    lastLocationCode: "sfo",
  });
});

test("clears the last selected location without dropping other preferences", () => {
  writeAppPreferences({
    version: 1,
    lastLocationCode: "missing",
    installPrompt: { organicVisitCount: 2 },
  });

  clearLastLocationCode();

  expect(readAppPreferences()).toEqual({
    version: 1,
    installPrompt: { organicVisitCount: 2 },
  });
});

test("keeps install prompt state when updating the last location", () => {
  writeAppPreferences({
    version: 1,
    installPrompt: { organicVisitCount: 2, dismissedAt: "2026-05-22T00:00Z" },
  });

  setLastLocationCode("nyc");

  expect(readAppPreferences()).toEqual({
    version: 1,
    lastLocationCode: "nyc",
    installPrompt: {
      organicVisitCount: 2,
      dismissedAt: "2026-05-22T00:00Z",
    },
  });
});

test("stores and reads the selected temperature unit", () => {
  setTemperatureUnit("C");

  expect(getTemperatureUnit()).toBe("C");
  expect(readAppPreferences()).toEqual({
    version: 1,
    temperatureUnit: "C",
  });
});

test("resets invalid or stale stored preferences", () => {
  window.localStorage.setItem(STORAGE_KEY, "{bad json");
  expect(readAppPreferences()).toEqual({ version: 1 });

  window.localStorage.setItem(
    STORAGE_KEY,
    JSON.stringify({ version: 0, lastLocationCode: "nyc" }),
  );
  expect(readAppPreferences()).toEqual({ version: 1 });

  window.localStorage.setItem(
    STORAGE_KEY,
    JSON.stringify({ version: 1, temperatureUnit: "K" }),
  );
  expect(readAppPreferences()).toEqual({ version: 1 });
});

test("records one app visit per page session", () => {
  expect(recordAppVisit().installPrompt?.organicVisitCount).toBe(1);
  expect(recordAppVisit().installPrompt?.organicVisitCount).toBe(1);

  resetPreferenceRuntimeForTests();
  expect(recordAppVisit().installPrompt?.organicVisitCount).toBe(2);
});

test("treats browser storage failures as non-fatal", () => {
  const getItem = vi
    .spyOn(Storage.prototype, "getItem")
    .mockImplementation(() => {
      throw new Error("storage unavailable");
    });
  const setItem = vi
    .spyOn(Storage.prototype, "setItem")
    .mockImplementation(() => {
      throw new Error("storage unavailable");
    });

  expect(readAppPreferences()).toEqual({ version: 1 });
  expect(() => setLastLocationCode("nyc")).not.toThrow();
  expect(recordAppVisit()).toEqual({
    version: 1,
    installPrompt: { organicVisitCount: 1 },
  });

  getItem.mockRestore();
  setItem.mockRestore();
});

test("records install prompt dismissals, installs, and impressions", () => {
  writeAppPreferences({
    version: 1,
    lastLocationCode: "nyc",
    installPrompt: { organicVisitCount: 5 },
  });

  recordInstallPromptSeen("2026-11-22T12:00:00.000Z");
  expect(readAppPreferences().installPrompt).toEqual({
    organicVisitCount: 5,
    lastSeenAt: "2026-11-22T12:00:00.000Z",
  });

  recordInstallPromptDismissal("2026-11-22T12:01:00.000Z");
  expect(readAppPreferences().installPrompt).toEqual({
    organicVisitCount: 5,
    lastSeenAt: "2026-11-22T12:00:00.000Z",
    dismissCount: 1,
    dismissedAt: "2026-11-22T12:01:00.000Z",
  });

  recordInstallPromptDismissal("2027-03-01T12:00:00.000Z");
  expect(readAppPreferences().installPrompt).toEqual({
    organicVisitCount: 5,
    lastSeenAt: "2026-11-22T12:00:00.000Z",
    dismissCount: 2,
    dismissedAt: "2027-03-01T12:00:00.000Z",
  });

  recordInstallPromptInstalled("2027-03-02T12:00:00.000Z");
  expect(readAppPreferences()).toEqual({
    version: 1,
    lastLocationCode: "nyc",
    installPrompt: {
      organicVisitCount: 5,
      lastSeenAt: "2026-11-22T12:00:00.000Z",
      dismissCount: 2,
      dismissedAt: "2027-03-01T12:00:00.000Z",
      installedAt: "2027-03-02T12:00:00.000Z",
    },
  });
});

test("counts a legacy dismissedAt without dismissCount as one prior dismissal", () => {
  writeAppPreferences({
    version: 1,
    installPrompt: {
      organicVisitCount: 6,
      dismissedAt: "2026-05-01T00:00:00.000Z",
    },
  });

  recordInstallPromptDismissal("2026-11-22T00:00:00.000Z");

  expect(readAppPreferences().installPrompt).toEqual({
    organicVisitCount: 6,
    dismissCount: 2,
    dismissedAt: "2026-11-22T00:00:00.000Z",
  });
});

test("drops invalid installPrompt subfields during normalization", () => {
  window.localStorage.setItem(
    STORAGE_KEY,
    JSON.stringify({
      version: 1,
      installPrompt: {
        organicVisitCount: 5.9,
        dismissCount: 0,
        dismissedAt: "",
        installedAt: 123,
        lastSeenAt: "",
      },
    }),
  );

  expect(readAppPreferences()).toEqual({
    version: 1,
    installPrompt: { organicVisitCount: 5 },
  });
});
