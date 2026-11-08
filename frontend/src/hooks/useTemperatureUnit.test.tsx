import { act, renderHook } from "@testing-library/react";
import {
  getTemperatureUnit,
  PREFERENCES_STORAGE_KEY,
  writeAppPreferences,
} from "../lib/preferences";
import { useTemperatureUnit } from "./useTemperatureUnit";

beforeEach(() => {
  window.localStorage.clear();
});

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
      new StorageEvent("storage", { key: PREFERENCES_STORAGE_KEY }),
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
