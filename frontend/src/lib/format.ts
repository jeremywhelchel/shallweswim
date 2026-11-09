import { parseWallTime } from "./planner";

// A wall time, optionally followed by fractional seconds and an offset. The API
// sends naive location-local times, with microseconds when derived from the
// request time; fractions and any offset are dropped because the wall time is
// what the location shows, whatever zone the viewer is in.
const WALL_TIME_WITH_SUFFIX = /^(.+?)(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?$/;

/**
 * Format a location-local wall time. The components are read off the string
 * and formatted as UTC, so the browser's zone never shifts them.
 */
export function formatTimestamp(
  isoString: string | undefined,
  options: Intl.DateTimeFormatOptions,
) {
  if (!isoString) {
    return "";
  }

  const wall = parseWallTime(
    isoString.match(WALL_TIME_WITH_SUFFIX)?.[1] ?? isoString,
  );
  if (wall === null) {
    return "";
  }

  return new Date(wall).toLocaleString("en-US", {
    ...options,
    timeZone: "UTC",
  });
}

export function formatTideDate(isoString: string | undefined) {
  return formatTimestamp(isoString, {
    weekday: "long",
    month: "long",
    day: "numeric",
  });
}

export function formatTime(isoString: string | undefined) {
  return formatTimestamp(isoString, {
    hour: "numeric",
    minute: "numeric",
    hour12: true,
  });
}

export function formatStationTimestamp(isoString: string | undefined) {
  return formatTimestamp(isoString, {
    month: "long",
    day: "numeric",
    hour: "numeric",
    minute: "numeric",
    hour12: true,
  });
}

export function formatMagnitude(value: number | undefined) {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(1)
    : "N/A";
}

export function formatTideHeight(value: number | undefined) {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(1)
    : "N/A";
}

/**
 * Render an observation's age, as the server reports it, for display.
 *
 * The server decides freshness and the age; the page never does clock
 * arithmetic of its own, so this only words a number of seconds.
 */
export function formatAge(ageSeconds: number) {
  const minutes = Math.floor(ageSeconds / 60);
  if (minutes < 60) {
    return minutes === 1 ? "1 minute ago" : `${minutes} minutes ago`;
  }
  const hours = Math.floor(minutes / 60);
  if (hours < 48) {
    return hours === 1 ? "1 hour ago" : `${hours} hours ago`;
  }
  const days = Math.floor(hours / 24);
  return `${days} days ago`;
}
