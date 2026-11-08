import { useCallback, useSyncExternalStore } from "react";
import {
  getTemperatureUnit,
  PREFERENCES_STORAGE_KEY,
  setTemperatureUnit,
  type TemperatureUnit,
} from "../lib/preferences";
import { resolveTemperatureUnit } from "../lib/temperature";

// Same-tab subscribers. The browser fires `storage` only in other tabs, so a
// toggle notifies this tab's components directly.
const listeners = new Set<() => void>();
// Holds the choice only when saving it failed (localStorage unavailable), so
// a toggle still takes effect for the rest of this page's life.
let unsavedUnit: TemperatureUnit | null = null;

function subscribe(listener: () => void) {
  const onStorage = (event: StorageEvent) => {
    if (event.key === null || event.key === PREFERENCES_STORAGE_KEY) {
      listener();
    }
  };
  listeners.add(listener);
  window.addEventListener("storage", onStorage);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", onStorage);
  };
}

function getSnapshot(): TemperatureUnit | null {
  return getTemperatureUnit() ?? unsavedUnit;
}

/**
 * The display temperature unit: the saved preference if there is one,
 * otherwise the location default. Toggling persists the preference, and every
 * component using this hook, in this tab or another, follows the change.
 */
export function useTemperatureUnit(
  locationDefault?: TemperatureUnit,
): [TemperatureUnit, (unit: TemperatureUnit) => void] {
  const preference = useSyncExternalStore(subscribe, getSnapshot);
  const setUnit = useCallback((unit: TemperatureUnit) => {
    setTemperatureUnit(unit);
    unsavedUnit = getTemperatureUnit() === unit ? null : unit;
    for (const listener of listeners) {
      listener();
    }
  }, []);

  return [resolveTemperatureUnit({ locationDefault, preference }), setUnit];
}
