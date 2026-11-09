import { act, renderHook } from "@testing-library/react";
import {
  getTemperatureUnit,
  PREFERENCES_STORAGE_KEY,
  writeAppPreferences,
} from "../lib/preferences";
import {
  resetTemperatureUnitRuntimeForTests,
  useTemperatureUnit,
} from "./useTemperatureUnit";

beforeEach(() => {
  window.localStorage.clear();
  resetTemperatureUnitRuntimeForTests();
});

afterEach(() => {
  vi.restoreAllMocks();
});

function failWrites() {
  return vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
    throw new DOMException("quota", "QuotaExceededError");
  });
}

function prefsJson(unit?: "F" | "C", extra: object = {}) {
  return JSON.stringify({ version: 1, temperatureUnit: unit, ...extra });
}

function fireStorage(
  key: string | null,
  values: { oldValue?: string | null; newValue?: string | null } = {},
) {
  window.dispatchEvent(new StorageEvent("storage", { key, ...values }));
}

function storedUnit() {
  return getTemperatureUnit();
}

test("uses the location default until a preference is saved", () => {
  const { result } = renderHook(() => useTemperatureUnit("C"));
  expect(result.current[0]).toBe("C");
});

test("uses the saved preference over the location default", () => {
  writeAppPreferences({ version: 1, temperatureUnit: "F" });
  const { result } = renderHook(() => useTemperatureUnit("C"));
  expect(result.current[0]).toBe("F");
});

test("a toggle persists and updates every user in this tab", () => {
  const first = renderHook(() => useTemperatureUnit("F"));
  const second = renderHook(() => useTemperatureUnit("F"));

  act(() => first.result.current[1]("C"));

  expect(getTemperatureUnit()).toBe("C");
  expect(first.result.current[0]).toBe("C");
  expect(second.result.current[0]).toBe("C");
});

test("follows a change saved by another tab", () => {
  const { result } = renderHook(() => useTemperatureUnit("F"));
  expect(result.current[0]).toBe("F");

  act(() => {
    // Another tab writes storage; this tab only hears the storage event.
    writeAppPreferences({ version: 1, temperatureUnit: "C" });
    window.dispatchEvent(
      new StorageEvent("storage", {
        key: PREFERENCES_STORAGE_KEY,
        newValue: prefsJson("C"),
      }),
    );
  });
  expect(result.current[0]).toBe("C");

  act(() => {
    window.localStorage.clear();
    window.dispatchEvent(new StorageEvent("storage", { key: null }));
  });
  expect(result.current[0]).toBe("F");
});

test("registers one storage listener however many components subscribe", () => {
  const addEventListener = vi.spyOn(window, "addEventListener");
  const removeEventListener = vi.spyOn(window, "removeEventListener");
  const storageCalls = (spy: typeof addEventListener) =>
    spy.mock.calls.filter(([type]) => type === "storage").length;

  const first = renderHook(() => useTemperatureUnit("F"));
  const second = renderHook(() => useTemperatureUnit("F"));
  const third = renderHook(() => useTemperatureUnit("C"));
  expect(storageCalls(addEventListener)).toBe(1);

  first.unmount();
  second.unmount();
  expect(storageCalls(removeEventListener)).toBe(0);
  third.unmount();
  expect(storageCalls(removeEventListener)).toBe(1);

  addEventListener.mockRestore();
  removeEventListener.mockRestore();
});

test("re-renders read the cached preference, not storage", () => {
  writeAppPreferences({ version: 1, temperatureUnit: "C" });
  const first = renderHook(() => useTemperatureUnit("F"));
  const second = renderHook(() => useTemperatureUnit("F"));
  const getItem = vi.spyOn(Storage.prototype, "getItem");

  first.rerender();
  second.rerender();
  first.rerender();

  expect(getItem).not.toHaveBeenCalled();
  expect(first.result.current[0]).toBe("C");
  getItem.mockRestore();
});

test("a failed save still applies the choice to every user, over the stored value", () => {
  writeAppPreferences({ version: 1, temperatureUnit: "F" });
  const first = renderHook(() => useTemperatureUnit("F"));
  const second = renderHook(() => useTemperatureUnit("F"));
  failWrites();

  act(() => first.result.current[1]("C"));

  expect(storedUnit()).toBe("F");
  expect(first.result.current[0]).toBe("C");
  expect(second.result.current[0]).toBe("C");
});

test("a second local selection after a failed save applies too", () => {
  writeAppPreferences({ version: 1, temperatureUnit: "F" });
  const first = renderHook(() => useTemperatureUnit("F"));
  const second = renderHook(() => useTemperatureUnit("F"));
  failWrites();

  act(() => first.result.current[1]("C"));
  act(() => second.result.current[1]("F"));

  expect(first.result.current[0]).toBe("F");
  expect(second.result.current[0]).toBe("F");
});

test("a later successful save clears the unsaved fallback", () => {
  writeAppPreferences({ version: 1, temperatureUnit: "F" });
  const first = renderHook(() => useTemperatureUnit("C"));
  const second = renderHook(() => useTemperatureUnit("C"));
  const setItem = failWrites();
  act(() => first.result.current[1]("C"));
  expect(second.result.current[0]).toBe("C");

  setItem.mockRestore();
  act(() => first.result.current[1]("F"));
  expect(storedUnit()).toBe("F");
  expect(first.result.current[0]).toBe("F");
  expect(second.result.current[0]).toBe("F");

  // Remounting with storage emptied shows the default, so no fallback remains.
  first.unmount();
  second.unmount();
  window.localStorage.clear();
  const fresh = renderHook(() => useTemperatureUnit("C"));
  expect(fresh.result.current[0]).toBe("C");
});

test("another tab's update replaces the unsaved fallback", () => {
  writeAppPreferences({ version: 1, temperatureUnit: "F" });
  const { result } = renderHook(() => useTemperatureUnit("C"));
  failWrites();
  act(() => result.current[1]("C"));
  expect(result.current[0]).toBe("C");

  act(() =>
    fireStorage(PREFERENCES_STORAGE_KEY, {
      oldValue: prefsJson("C"),
      newValue: prefsJson("F"),
    }),
  );

  expect(result.current[0]).toBe("F");
});

test("a storage clear after a failed save shows the location default", () => {
  const { result } = renderHook(() => useTemperatureUnit("F"));
  failWrites();
  act(() => result.current[1]("C"));
  expect(result.current[0]).toBe("C");

  act(() => {
    window.localStorage.clear();
    fireStorage(null);
  });

  expect(result.current[0]).toBe("F");
});

test("an unrelated storage key keeps the unsaved choice and does not notify", () => {
  writeAppPreferences({ version: 1, temperatureUnit: "F" });
  let renders = 0;
  const { result } = renderHook(() => {
    renders += 1;
    return useTemperatureUnit("F");
  });
  failWrites();
  act(() => result.current[1]("C"));
  const rendersBefore = renders;
  const getItem = vi.spyOn(Storage.prototype, "getItem");

  act(() => fireStorage("unrelated"));

  expect(renders).toBe(rendersBefore);
  expect(getItem).not.toHaveBeenCalled();
  expect(result.current[0]).toBe("C");
});

test("the unsaved fallback does not leak into a later test after a reset", () => {
  failWrites();
  const first = renderHook(() => useTemperatureUnit("F"));
  act(() => first.result.current[1]("C"));
  first.unmount();

  resetTemperatureUnitRuntimeForTests();

  const second = renderHook(() => useTemperatureUnit("F"));
  expect(second.result.current[0]).toBe("F");
});

test("another preference changing in the stored value keeps the unsaved choice and does not notify", () => {
  writeAppPreferences({ version: 1, temperatureUnit: "F" });
  let renders = 0;
  const { result } = renderHook(() => {
    renders += 1;
    return useTemperatureUnit("F");
  });
  failWrites();
  act(() => result.current[1]("C"));
  const rendersBefore = renders;

  act(() =>
    fireStorage(PREFERENCES_STORAGE_KEY, {
      oldValue: prefsJson("F"),
      newValue: prefsJson("F", { lastLocationCode: "nyc" }),
    }),
  );

  expect(renders).toBe(rendersBefore);
  expect(result.current[0]).toBe("C");
});

test("an unsaved choice survives unmounting and remounting when storage is unchanged", () => {
  writeAppPreferences({ version: 1, temperatureUnit: "F" });
  const first = renderHook(() => useTemperatureUnit("F"));
  failWrites();
  act(() => first.result.current[1]("C"));
  first.unmount();

  const second = renderHook(() => useTemperatureUnit("F"));
  expect(second.result.current[0]).toBe("C");
});

test("a stored unit changed to the unsaved value while unmounted replaces the fallback", () => {
  writeAppPreferences({ version: 1, temperatureUnit: "F" });
  const first = renderHook(() => useTemperatureUnit("F"));
  const setItem = failWrites();
  act(() => first.result.current[1]("C"));
  first.unmount();
  setItem.mockRestore();
  // Another tab saves C while nobody listens here; no event reaches this tab.
  writeAppPreferences({ version: 1, temperatureUnit: "C" });

  const second = renderHook(() => useTemperatureUnit("F"));
  expect(second.result.current[0]).toBe("C");

  act(() => {
    window.localStorage.clear();
    fireStorage(null);
  });
  expect(second.result.current[0]).toBe("F");
});

test("a stored unit cleared while unmounted replaces the fallback", () => {
  writeAppPreferences({ version: 1, temperatureUnit: "C" });
  const first = renderHook(() => useTemperatureUnit("C"));
  failWrites();
  act(() => first.result.current[1]("F"));
  expect(first.result.current[0]).toBe("F");
  first.unmount();
  // Another tab clears storage while nobody listens here; no event arrives.
  window.localStorage.clear();

  const second = renderHook(() => useTemperatureUnit("C"));
  expect(second.result.current[0]).toBe("C");
});
