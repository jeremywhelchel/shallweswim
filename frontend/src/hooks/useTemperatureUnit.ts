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

// The preference as last read from storage. It is kept only while there are
// subscribers: every change then reaches `notify`, which invalidates it. With
// no subscribers nothing would invalidate it, so reads go to storage.
type Snapshot =
  | { kind: "unread" }
  | { kind: "read"; unit: TemperatureUnit | null };
let snapshot: Snapshot = { kind: "unread" };

function notify() {
  snapshot = { kind: "unread" };
  for (const listener of listeners) {
    listener();
  }
}

// One `storage` listener for the page, fanned out to every subscriber.
function onStorage(event: StorageEvent) {
  if (event.key === null || event.key === PREFERENCES_STORAGE_KEY) {
    notify();
  }
}

function subscribe(listener: () => void) {
  if (listeners.size === 0) {
    snapshot = { kind: "unread" };
    window.addEventListener("storage", onStorage);
  }
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
    if (listeners.size === 0) {
      window.removeEventListener("storage", onStorage);
      snapshot = { kind: "unread" };
    }
  };
}

function getSnapshot(): TemperatureUnit | null {
  if (snapshot.kind === "read") {
    return snapshot.unit;
  }
  const unit = getTemperatureUnit() ?? unsavedUnit;
  if (listeners.size > 0) {
    snapshot = { kind: "read", unit };
  }
  return unit;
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
    notify();
  }, []);

  return [resolveTemperatureUnit({ locationDefault, preference }), setUnit];
}
