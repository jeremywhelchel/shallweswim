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
/**
 * The farthest a slider stop plans from now, in real minutes. The backend
 * accepts `at` up to 1440 minutes away, measured when the request arrives, so
 * a stop at the slider's end stays one minute inside that window.
 */
export const PLANNER_MAX_OFFSET_MINUTES = 1439;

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
 * plot, plus its true offset from now in real minutes. The offset moves as time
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
const DAY_MS = 24 * 60 * 60_000;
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

/**
 * Moves the planned time to `minutes` real minutes from now, limited to
 * `PLANNER_MAX_OFFSET_MINUTES` either way, and keeps the planner open. The
 * planned wall time is that instant's wall time at the location, so it is
 * never a skipped spring-forward time; across a fall-back it may be a
 * repeated one, which the backend reads as its earlier instant.
 */
export function setPlannerOffset(
  state: PlannerState,
  minutes: number,
  timezone: string,
  now: Date,
): PlannerState {
  if (minutes === 0) {
    return { ...state, planner: "open", time: NOW };
  }
  const offsetMinutes = Math.min(
    PLANNER_MAX_OFFSET_MINUTES,
    Math.max(-PLANNER_MAX_OFFSET_MINUTES, minutes),
  );
  const instant = new Date(wholeSeconds(now) + offsetMinutes * 60_000);
  return {
    ...state,
    planner: "open",
    time: {
      kind: "planned",
      at: formatLocationIso(instant, timezone),
      offsetMinutes,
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
  const planned = at ? locationInstant(at, timezone) : null;
  if (!at || planned === null) {
    return NOW;
  }
  return {
    kind: "planned",
    at,
    offsetMinutes: (planned - wholeSeconds(now)) / 60_000,
  };
}

/**
 * `now` truncated to whole seconds, the precision of a planned wall time, so
 * a stop's offset parses back exactly.
 */
function wholeSeconds(now: Date) {
  return Math.floor(now.getTime() / 1000) * 1000;
}

/**
 * The instant a location-local wall time names, in epoch milliseconds, or
 * null if it is not a wall time or names no instant (a skipped spring-forward
 * time). A repeated fall-back wall time names its earlier instant, as the
 * backend reads it.
 */
function locationInstant(value: string, timezone: string): number | null {
  const wall = parseWallTime(value);
  if (wall === null) {
    return null;
  }
  // The zone's UTC offset a day either side bounds the offsets in force at
  // this wall time; zones change offset far less often than once a day.
  const offsets = [wall - DAY_MS, wall + DAY_MS].map(
    (instant) =>
      (parseWallTime(formatLocationIso(new Date(instant), timezone)) ??
        instant) - instant,
  );
  const instants = offsets
    .map((offset) => wall - offset)
    .filter(
      (instant) =>
        parseWallTime(formatLocationIso(new Date(instant), timezone)) === wall,
    );
  return instants.length === 0 ? null : Math.min(...instants);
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
