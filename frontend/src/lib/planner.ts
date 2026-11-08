import { assertNever } from "./assertNever";

/**
 * Planner and detail-panel state for the location page.
 *
 * The state lives in the URL (`planner=open`, `at=<location-local ISO>`,
 * `detail=open`). `parsePlannerState` is the only reader of those params and
 * `writePlannerState` the only writer; handlers apply a pure transition to the
 * parsed state and write the result.
 */

export const PLANNER_MIN_MINUTES = -180;
export const PLANNER_MAX_MINUTES = 1440;
export const PLANNER_STEP_MINUTES = 15;

export type WaterMovementPlotType = "current_tide" | "tide";

/** What the location supports, from its bootstrap feature flags. */
export type PlannerCapabilities = {
  planning: boolean;
  /** The detail plot, or null when the location has no detail panel. */
  detailPlotType: WaterMovementPlotType | null;
  /** IANA timezone the `at` wall time is expressed in. */
  timezone: string;
};

/**
 * The time water movement is shown for. `planned` carries the
 * location-local wall time sent to the API, labelled, and used for the detail
 * plot, plus its true offset from now in minutes. The offset moves as time
 * passes and may leave the slider's range; the time stays planned, and only
 * the slider position is clamped. An `at` that is missing or unparsable is
 * `now`.
 */
export type PlannerTime =
  | { kind: "now" }
  | { kind: "planned"; at: string; offsetMinutes: number };

export type PlannerState = {
  planner: "open" | "closed";
  time: PlannerTime;
  detail: "open" | "closed";
};

const NOW: PlannerTime = { kind: "now" };
const WALL_TIME_PATTERN =
  /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2}))?$/;

export function parsePlannerState(
  searchParams: URLSearchParams,
  capabilities: PlannerCapabilities,
  now: Date,
): PlannerState {
  return {
    planner:
      capabilities.planning && searchParams.get("planner") === "open"
        ? "open"
        : "closed",
    time: capabilities.planning
      ? parsePlannerTime(searchParams.get("at"), capabilities.timezone, now)
      : NOW,
    detail:
      capabilities.detailPlotType !== null &&
      searchParams.get("detail") === "open"
        ? "open"
        : "closed",
  };
}

/** Returns `base` with the planner params replaced by `state`. */
export function writePlannerState(
  state: PlannerState,
  base: URLSearchParams,
): URLSearchParams {
  const next = new URLSearchParams(base);
  if (state.planner === "open") {
    next.set("planner", "open");
  } else {
    next.delete("planner");
  }
  if (state.time.kind === "planned") {
    next.set("at", state.time.at);
  } else {
    next.delete("at");
  }
  if (state.detail === "open") {
    next.set("detail", "open");
  } else {
    next.delete("detail");
  }
  return next;
}

export function openPlanner(state: PlannerState): PlannerState {
  return { ...state, planner: "open" };
}

/** Closing the planner returns to current conditions. */
export function closePlanner(state: PlannerState): PlannerState {
  return { ...state, planner: "closed", time: NOW };
}

export function resetPlannerTime(state: PlannerState): PlannerState {
  return { ...state, time: NOW };
}

/** Moves the planned time to `minutes` from now and keeps the planner open. */
export function setPlannerOffset(
  state: PlannerState,
  minutes: number,
  timezone: string,
  now: Date,
): PlannerState {
  if (minutes === 0) {
    return { ...state, planner: "open", time: NOW };
  }
  const base = parseWallTime(formatLocationIso(now, timezone));
  if (base === null) {
    // Not expected: Intl always formats a parsable wall time. Never throw
    // from an input handler.
    return { ...state, planner: "open", time: NOW };
  }
  return {
    ...state,
    planner: "open",
    time: {
      kind: "planned",
      at: formatWallTime(base + minutes * 60_000),
      offsetMinutes: minutes,
    },
  };
}

export function openDetail(state: PlannerState): PlannerState {
  return { ...state, detail: "open" };
}

export function closeDetail(state: PlannerState): PlannerState {
  return { ...state, detail: "closed" };
}

/**
 * The offset a planner time describes, snapped to the slider step but not
 * clamped, for the "+/-" text beside the slider.
 */
export function plannerOffsetMinutes(time: PlannerTime): number {
  switch (time.kind) {
    case "now":
      return 0;
    case "planned":
      return snapToStep(time.offsetMinutes);
    default:
      return assertNever(time);
  }
}

/**
 * The slider position for a planner time: the snapped offset clamped to the
 * slider's range, so a planned time past either end sits at the end stop.
 */
export function plannerSliderMinutes(time: PlannerTime): number {
  return Math.min(
    PLANNER_MAX_MINUTES,
    Math.max(PLANNER_MIN_MINUTES, plannerOffsetMinutes(time)),
  );
}

function parsePlannerTime(
  at: string | null,
  timezone: string,
  now: Date,
): PlannerTime {
  const planned = at ? parseWallTime(at) : null;
  const base = parseWallTime(formatLocationIso(now, timezone));
  if (!at || planned === null || base === null) {
    return NOW;
  }
  return { kind: "planned", at, offsetMinutes: (planned - base) / 60_000 };
}

function snapToStep(minutes: number) {
  // `+ 0` folds -0 into 0.
  return Math.round(minutes / PLANNER_STEP_MINUTES) * PLANNER_STEP_MINUTES + 0;
}

/**
 * Parses a naive `YYYY-MM-DDTHH:MM[:SS]` wall time into milliseconds on a UTC
 * timeline, or null if it is not one (for example a 13th month). UTC has no
 * DST, so differences and sums of these values are pure calendar arithmetic,
 * independent of the browser's timezone.
 */
export function parseWallTime(value: string): number | null {
  const match = value.match(WALL_TIME_PATTERN);
  if (!match) {
    return null;
  }
  const [year, month, day, hour, minute, second] = match
    .slice(1)
    .map((part) => Number(part ?? "0"));
  const ms = Date.UTC(year, month - 1, day, hour, minute, second);
  const date = new Date(ms);
  if (
    date.getUTCFullYear() !== year ||
    date.getUTCMonth() !== month - 1 ||
    date.getUTCDate() !== day ||
    date.getUTCHours() !== hour ||
    date.getUTCMinutes() !== minute ||
    date.getUTCSeconds() !== second
  ) {
    return null;
  }
  return ms;
}

/** Formats a `parseWallTime` value back to `YYYY-MM-DDTHH:MM:SS`. */
export function formatWallTime(ms: number) {
  const date = new Date(ms);
  const pad = (value: number) => String(value).padStart(2, "0");
  return `${date.getUTCFullYear()}-${pad(date.getUTCMonth() + 1)}-${pad(date.getUTCDate())}T${pad(date.getUTCHours())}:${pad(date.getUTCMinutes())}:${pad(date.getUTCSeconds())}`;
}

// One formatter per timezone: constructing an Intl.DateTimeFormat is costly,
// and the planner formats on every parse.
const locationIsoFormatters = new Map<string, Intl.DateTimeFormat>();

function locationIsoFormatter(timezone: string): Intl.DateTimeFormat {
  let formatter = locationIsoFormatters.get(timezone);
  if (formatter === undefined) {
    formatter = new Intl.DateTimeFormat("en-US", {
      day: "2-digit",
      hour: "2-digit",
      hourCycle: "h23",
      hour12: false,
      minute: "2-digit",
      month: "2-digit",
      second: "2-digit",
      timeZone: timezone,
      year: "numeric",
    });
    locationIsoFormatters.set(timezone, formatter);
  }
  return formatter;
}

/** The wall time at `timezone` for an instant, as `YYYY-MM-DDTHH:MM:SS`. */
export function formatLocationIso(date: Date, timezone: string) {
  const parts = locationIsoFormatter(timezone).formatToParts(date);
  const values = Object.fromEntries(
    parts.map((part) => [part.type, part.value]),
  );

  return `${values.year}-${values.month}-${values.day}T${values.hour}:${values.minute}:${values.second}`;
}

type PlotImage = { src: string; alt: string };

/**
 * The planner chart's lifecycle. `updating` keeps the shown chart on screen
 * while the next one preloads; `failed` names the image that could not load,
 * so the page says the chart for the new time is unavailable instead of
 * leaving the previous time's chart up.
 */
export type PlannerPlotState =
  | { kind: "showing"; image: PlotImage }
  | { kind: "updating"; shown: PlotImage; next: PlotImage }
  | { kind: "failed"; image: PlotImage };

export type PlannerPlotEvent =
  | { type: "requested"; image: PlotImage }
  | { type: "loaded"; src: string }
  | { type: "failed"; src: string };

export function nextPlannerPlotState(
  state: PlannerPlotState,
  event: PlannerPlotEvent,
): PlannerPlotState {
  switch (event.type) {
    case "requested":
      return requestPlot(state, event.image);
    case "loaded":
      return state.kind === "updating" && state.next.src === event.src
        ? { kind: "showing", image: state.next }
        : state;
    case "failed":
      if (state.kind === "updating" && state.next.src === event.src) {
        return { kind: "failed", image: state.next };
      }
      if (state.kind === "showing" && state.image.src === event.src) {
        return { kind: "failed", image: state.image };
      }
      return state;
    default:
      return assertNever(event);
  }
}

function requestPlot(
  state: PlannerPlotState,
  image: PlotImage,
): PlannerPlotState {
  switch (state.kind) {
    case "showing":
      if (state.image.src !== image.src) {
        return { kind: "updating", shown: state.image, next: image };
      }
      return state.image.alt === image.alt ? state : { kind: "showing", image };
    case "updating":
      if (state.shown.src === image.src) {
        return { kind: "showing", image };
      }
      return { ...state, next: image };
    case "failed":
      // Nothing worth keeping on screen: show the new image directly.
      return state.image.src === image.src
        ? { kind: "failed", image }
        : { kind: "showing", image };
    default:
      return assertNever(state);
  }
}
