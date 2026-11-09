import { useCallback, useSyncExternalStore } from "react";
import {
  getTemperatureUnit,
  PREFERENCES_STORAGE_KEY,
  parseAppPreferences,
  setTemperatureUnit,
  type TemperatureUnit,
} from "../lib/preferences";
import { resolveTemperatureUnit } from "../lib/temperature";

// Same-tab subscribers. The browser fires `storage` only in other tabs, so a
// toggle notifies this tab's components directly.
const listeners = new Set<() => void>();
// Holds the latest local choice only when saving it failed (localStorage
// unavailable or full). While set it wins over whatever storage contains, so
// the toggle takes effect for the rest of this page's life. A successful save
// or an external change to the stored unit clears it.
let unsavedUnit: TemperatureUnit | null = null;
// The stored unit as last observed by this tab's own saves or by the storage
// listener, or undefined if never observed. The listener is detached while no
// component is mounted, so on re-attach a stored unit that differs from this
// means another tab changed it meanwhile, which replaces the fallback.
let observedStoredUnit: TemperatureUnit | null | undefined;

// The preference as last read from storage. It is kept only while there are
// subscribers: every change then reaches `notify`, which invalidates it. With
// no subscribers nothing would invalidate it, so reads go to storage.
type Snapshot =
  | { kind: "unread" }
  | { kind: "read"; unit: TemperatureUnit | null };
let snapshot: Snapshot = { kind: "unread" };

/** Clears the unsaved fallback and cached snapshot between tests. */
export function resetTemperatureUnitRuntimeForTests() {
  unsavedUnit = null;
  observedStoredUnit = undefined;
  snapshot = { kind: "unread" };
}

function notify() {
  snapshot = { kind: "unread" };
  for (const listener of listeners) {
    listener();
  }
}

// One `storage` listener for the page, fanned out to every subscriber.
function onStorage(event: StorageEvent) {
  if (event.key === null) {
    // A clear replaces any unsaved local choice.
    unsavedUnit = null;
    observedStoredUnit = getTemperatureUnit();
    notify();
  } else if (event.key === PREFERENCES_STORAGE_KEY) {
    // The key also holds other preferences; only a changed unit is a genuine
    // external change that replaces the unsaved local choice.
    const before = parseAppPreferences(event.oldValue).temperatureUnit;
    const after = parseAppPreferences(event.newValue).temperatureUnit;
    if (before !== after) {
      unsavedUnit = null;
      observedStoredUnit = getTemperatureUnit();
      notify();
    }
  }
}

function subscribe(listener: () => void) {
  if (listeners.size === 0) {
    snapshot = { kind: "unread" };
    if (
      unsavedUnit !== null &&
      observedStoredUnit !== undefined &&
      getTemperatureUnit() !== observedStoredUnit
    ) {
      // The stored unit changed while nobody was listening.
      unsavedUnit = null;
    }
    observedStoredUnit = getTemperatureUnit();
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
  const unit = unsavedUnit ?? getTemperatureUnit();
  if (listeners.size > 0) {
    snapshot = { kind: "read", unit };
  }
  return unit;
}

/**
 * The display temperature unit: the saved preference if there is one,
 * otherwise the location default. Toggling persists the preference, and every
 * component using this hook, in this tab or another, follows the change.
 * If saving fails, the latest local choice still applies in this tab and wins
 * over the stored value until a save succeeds or another tab changes the
 * stored unit (whether or not this tab was listening at the time) or clears
 * storage. Other preferences changing in the same
 * stored value, and storage events for other keys, are ignored.
 */
export function useTemperatureUnit(
  locationDefault?: TemperatureUnit,
): [TemperatureUnit, (unit: TemperatureUnit) => void] {
  const preference = useSyncExternalStore(subscribe, getSnapshot);
  const setUnit = useCallback((unit: TemperatureUnit) => {
    setTemperatureUnit(unit);
    const stored = getTemperatureUnit();
    observedStoredUnit = stored;
    unsavedUnit = stored === unit ? null : unit;
    notify();
  }, []);

  return [resolveTemperatureUnit({ locationDefault, preference }), setUnit];
}
