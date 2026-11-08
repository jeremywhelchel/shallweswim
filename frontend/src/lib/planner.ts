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
 * location-local wall time sent to the API and its offset from now in
 * minutes; an `at` that is missing, unparsable, or outside the slider's range
 * is `now`.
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
  if (!base) {
    throw new Error("formatLocationIso produced an unparsable wall time");
  }
  return {
    ...state,
    planner: "open",
    time: {
      kind: "planned",
      at: formatLocalIso(addMinutes(base, minutes)),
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

/** The slider position for a planner time, snapped to the slider step. */
export function plannerSliderMinutes(time: PlannerTime): number {
  switch (time.kind) {
    case "now":
      return 0;
    case "planned":
      return snapToStep(time.offsetMinutes);
    default:
      return assertNever(time);
  }
}

function parsePlannerTime(
  at: string | null,
  timezone: string,
  now: Date,
): PlannerTime {
  const planned = at ? parseWallTime(at) : null;
  const base = parseWallTime(formatLocationIso(now, timezone));
  if (!at || !planned || !base) {
    return NOW;
  }
  const offsetMinutes = (planned.getTime() - base.getTime()) / 60_000;
  const snapped = snapToStep(offsetMinutes);
  if (snapped < PLANNER_MIN_MINUTES || snapped > PLANNER_MAX_MINUTES) {
    return NOW;
  }
  return { kind: "planned", at, offsetMinutes };
}

function snapToStep(minutes: number) {
  // `+ 0` folds -0 into 0.
  return Math.round(minutes / PLANNER_STEP_MINUTES) * PLANNER_STEP_MINUTES + 0;
}

/**
 * Parses a location-local `YYYY-MM-DDTHH:MM[:SS]` wall time into a Date whose
 * browser-local fields carry that wall time, or null if it is not one (for
 * example a 13th month).
 */
export function parseWallTime(value: string): Date | null {
  const match = value.match(WALL_TIME_PATTERN);
  if (!match) {
    return null;
  }
  const [, year, month, day, hour, minute, second = "00"] = match;
  const date = new Date(
    Number(year),
    Number(month) - 1,
    Number(day),
    Number(hour),
    Number(minute),
    Number(second),
  );
  if (
    date.getFullYear() !== Number(year) ||
    date.getMonth() !== Number(month) - 1 ||
    date.getDate() !== Number(day) ||
    date.getHours() !== Number(hour) ||
    date.getMinutes() !== Number(minute)
  ) {
    return null;
  }
  return date;
}

export function formatLocalIso(date: Date) {
  const pad = (value: number) => String(value).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

/** The wall time at `timezone` for an instant, as `YYYY-MM-DDTHH:MM:SS`. */
export function formatLocationIso(date: Date, timezone: string) {
  const parts = new Intl.DateTimeFormat("en-US", {
    day: "2-digit",
    hour: "2-digit",
    hourCycle: "h23",
    hour12: false,
    minute: "2-digit",
    month: "2-digit",
    second: "2-digit",
    timeZone: timezone,
    year: "numeric",
  }).formatToParts(date);
  const values = Object.fromEntries(
    parts.map((part) => [part.type, part.value]),
  );

  return `${values.year}-${values.month}-${values.day}T${values.hour}:${values.minute}:${values.second}`;
}

function addMinutes(date: Date, minutes: number) {
  return new Date(date.getTime() + minutes * 60_000);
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
