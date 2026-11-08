import {
  closeDetail,
  closePlanner,
  formatLocationIso,
  nextPlannerPlotState,
  openDetail,
  openPlanner,
  PLANNER_MAX_MINUTES,
  PLANNER_MAX_OFFSET_MINUTES,
  PLANNER_MIN_MINUTES,
  PLANNER_STEP_MINUTES,
  type PlannerCapabilities,
  type PlannerPlotState,
  type PlannerState,
  parsePlannerState,
  plannerOffsetMinutes,
  plannerSliderMinutes,
  resetPlannerTime,
  setPlannerOffset,
  writePlannerState,
} from "./planner";

// Browser-local Date arithmetic would break in a zone whose DST change falls
// at a different moment from the location's. London springs forward at 01:00
// on 2026-03-29, while New York is already on daylight time.
const ORIGINAL_TZ = process.env.TZ;
beforeAll(() => {
  process.env.TZ = "Europe/London";
});
afterAll(() => {
  process.env.TZ = ORIGINAL_TZ;
});

// 07:30 in New York.
const NOW = new Date("2026-05-13T11:30:00Z");
const ALL: PlannerCapabilities = {
  planning: true,
  detailPlotType: "current_tide",
  timezone: "America/New_York",
};

function parse(query: string, capabilities = ALL, now = NOW) {
  return parsePlannerState(new URLSearchParams(query), capabilities, now);
}

test("parses open planner, planned time, and open detail", () => {
  expect(parse("planner=open&at=2026-05-13T08:30:00&detail=open")).toEqual({
    planner: "open",
    time: { kind: "planned", at: "2026-05-13T08:30:00", offsetMinutes: 60 },
    detail: "open",
  });
});

test("parses empty params as closed panels at now", () => {
  expect(parse("")).toEqual({
    planner: "closed",
    time: { kind: "now" },
    detail: "closed",
  });
});

test("gates each field by what the location supports", () => {
  const query = "planner=open&at=2026-05-13T08:30:00&detail=open";
  expect(parse(query, { ...ALL, planning: false })).toEqual({
    planner: "closed",
    time: { kind: "now" },
    detail: "open",
  });
  // Detail supported in name but without a plot is not open.
  expect(parse(query, { ...ALL, detailPlotType: null }).detail).toBe("closed");
});

test.each([
  ["unparsable", "tomorrow"],
  ["impossible date", "2026-13-40T08:30:00"],
])("treats an %s at as now everywhere", (_label, at) => {
  const state = parse(`planner=open&at=${at}`);
  expect(state.time).toEqual({ kind: "now" });
  expect(plannerSliderMinutes(state.time)).toBe(0);
  // Writing it back drops the bad value, so the request uses now too.
  expect(writePlannerState(state, new URLSearchParams()).has("at")).toBe(false);
});

test("accepts the edges of the slider range", () => {
  expect(parse("at=2026-05-13T04:30:00").time).toMatchObject({
    kind: "planned",
    offsetMinutes: -180,
  });
  expect(parse("at=2026-05-14T07:30:00").time).toMatchObject({
    kind: "planned",
    offsetMinutes: 1440,
  });
});

test.each([
  ["before", "2026-05-13T04:00:00", -210, PLANNER_MIN_MINUTES],
  ["after", "2026-05-14T09:00:00", 1530, PLANNER_MAX_MINUTES],
])(
  "an at just %s the slider range stays planned with the slider clamped",
  (_label, at, offset, slider) => {
    const state = parse(`planner=open&at=${at}`);
    expect(state.time).toEqual({ kind: "planned", at, offsetMinutes: offset });
    expect(plannerSliderMinutes(state.time)).toBe(slider);
    // The offset text still describes the true time.
    expect(plannerOffsetMinutes(state.time)).toBe(offset);
    // The request keeps the at.
    expect(writePlannerState(state, new URLSearchParams()).get("at")).toBe(at);
  },
);

test("an at at the range edge stays planned as time passes", () => {
  const at = "2026-05-13T04:30:00";
  const later = new Date(NOW.getTime() + 10 * 60_000);
  expect(parse(`at=${at}`, ALL, later).time).toEqual({
    kind: "planned",
    at,
    offsetMinutes: -190,
  });
  expect(plannerSliderMinutes(parse(`at=${at}`, ALL, later).time)).toBe(
    PLANNER_MIN_MINUTES,
  );
});

test("the slider derives its offset from at relative to the current time", () => {
  const at = "planner=open&at=2026-05-13T09:30:00";
  expect(plannerSliderMinutes(parse(at).time)).toBe(120);
  // Twenty minutes later the same at is nearer: 100 minutes snaps to 105.
  const later = new Date(NOW.getTime() + 20 * 60_000);
  expect(plannerSliderMinutes(parse(at, ALL, later).time)).toBe(105);
});

test("write then parse round-trips every state and keeps other params", () => {
  const states: PlannerState[] = [
    { planner: "closed", time: { kind: "now" }, detail: "closed" },
    { planner: "open", time: { kind: "now" }, detail: "open" },
    {
      planner: "open",
      time: { kind: "planned", at: "2026-05-13T08:30:00", offsetMinutes: 60 },
      detail: "closed",
    },
    {
      planner: "closed",
      time: { kind: "planned", at: "2026-05-13T06:00:00", offsetMinutes: -90 },
      detail: "open",
    },
  ];
  for (const state of states) {
    const params = writePlannerState(
      state,
      new URLSearchParams("source=pwa-react&planner=open&detail=open"),
    );
    expect(params.get("source")).toBe("pwa-react");
    expect(parsePlannerState(params, ALL, NOW)).toEqual(state);
  }
});

test("closing the planner clears at", () => {
  const state = closePlanner(
    parse("planner=open&at=2026-05-13T08:30:00&detail=open"),
  );
  expect(state).toEqual({
    planner: "closed",
    time: { kind: "now" },
    detail: "open",
  });
  expect(writePlannerState(state, new URLSearchParams()).toString()).toBe(
    "detail=open",
  );
});

test("transitions open, reset, and close panels", () => {
  const start = parse("at=2026-05-13T08:30:00");
  expect(openPlanner(start).planner).toBe("open");
  expect(resetPlannerTime(start).time).toEqual({ kind: "now" });
  expect(openDetail(start).detail).toBe("open");
  expect(closeDetail(openDetail(start)).detail).toBe("closed");
  // Closing detail leaves the planned time alone.
  expect(closeDetail(openDetail(start)).time).toEqual(start.time);
});

test("setting a slider offset plans a location-local time and opens the planner", () => {
  const start = parse("");
  expect(setPlannerOffset(start, 120, ALL.timezone, NOW)).toEqual({
    planner: "open",
    time: { kind: "planned", at: "2026-05-13T09:30:00", offsetMinutes: 120 },
    detail: "closed",
  });
  expect(
    setPlannerOffset(parse("at=2026-05-13T08:30:00"), 0, ALL.timezone, NOW)
      .time,
  ).toEqual({ kind: "now" });
});

test("an offset from a location time in the browser zone's DST gap", () => {
  // 01:30 in New York, a wall time London skips on this day. Parsing it as a
  // browser-local Date would normalize it to 02:30.
  const now = new Date("2026-03-29T05:30:00Z");
  expect(setPlannerOffset(parse(""), 15, ALL.timezone, now).time).toEqual({
    kind: "planned",
    at: "2026-03-29T01:45:00",
    offsetMinutes: 15,
  });
});

test("an offset across a browser DST change counts the location's minutes", () => {
  // 00:30 in New York; two hours of wall time later crosses London's
  // spring-forward, which must not add an hour.
  const now = new Date("2026-03-29T04:30:00Z");
  const state = setPlannerOffset(parse(""), 120, ALL.timezone, now);
  expect(state.time).toEqual({
    kind: "planned",
    at: "2026-03-29T02:30:00",
    offsetMinutes: 120,
  });
  // The planned time parses back to the same offset.
  expect(parse("at=2026-03-29T02:30:00", ALL, now).time).toEqual(state.time);
});

test("slider stops across the location's fall-back are its real wall times", () => {
  // 01:30 EDT, the first pass through New York's repeated hour.
  const now = new Date("2026-11-01T05:30:00Z");
  for (
    let minutes = PLANNER_MIN_MINUTES;
    minutes <= PLANNER_MAX_MINUTES;
    minutes += PLANNER_STEP_MINUTES
  ) {
    if (minutes === 0) {
      continue;
    }
    const time = setPlannerOffset(parse(""), minutes, ALL.timezone, now).time;
    if (time.kind !== "planned") {
      throw new Error(`stop ${minutes} is not planned`);
    }
    expect(Math.abs(time.offsetMinutes)).toBeLessThanOrEqual(
      PLANNER_MAX_OFFSET_MINUTES,
    );
    const instant = new Date(now.getTime() + time.offsetMinutes * 60_000);
    expect(time.at).toBe(formatLocationIso(instant, ALL.timezone));
    // 06:00Z to 06:59Z is the second, standard-time pass through 01:00-01:59,
    // whose wall times name the earlier, daylight-time instant.
    const secondFold =
      instant >= new Date("2026-11-01T06:00:00Z") &&
      instant < new Date("2026-11-01T07:00:00Z");
    expect(parse(`at=${time.at}`, ALL, now).time).toEqual({
      ...time,
      offsetMinutes: secondFold ? time.offsetMinutes - 60 : time.offsetMinutes,
    });
  }
});

test("slider stops across the location's spring-forward skip no wall time", () => {
  // 01:30 EST; 02:00-02:59 does not happen in New York on this day.
  const now = new Date("2026-03-08T06:30:00Z");
  for (
    let minutes = PLANNER_MIN_MINUTES;
    minutes <= PLANNER_MAX_MINUTES;
    minutes += PLANNER_STEP_MINUTES
  ) {
    if (minutes === 0) {
      continue;
    }
    const time = setPlannerOffset(parse(""), minutes, ALL.timezone, now).time;
    expect(time).toMatchObject({ kind: "planned" });
    if (time.kind === "planned") {
      expect(time.at.slice(0, 13)).not.toBe("2026-03-08T02");
      // Every stop parses back to the offset it planned.
      expect(parse(`at=${time.at}`, ALL, now).time).toEqual(time);
    }
  }
});

test("a stop past the backend window is held one minute inside it", () => {
  const time = setPlannerOffset(parse(""), 1440, ALL.timezone, NOW).time;
  expect(time).toEqual({
    kind: "planned",
    at: "2026-05-14T07:29:00",
    offsetMinutes: PLANNER_MAX_OFFSET_MINUTES,
  });
  expect(plannerSliderMinutes(time)).toBe(PLANNER_MAX_MINUTES);
});

test("a skipped spring-forward at is now; a repeated fall-back at is its earlier instant", () => {
  expect(
    parse("at=2026-03-08T02:30:00", ALL, new Date("2026-03-08T06:30:00Z")).time,
  ).toEqual({ kind: "now" });
  // 01:30 EDT is 05:30Z, thirty minutes before 06:00Z (01:00 EST).
  expect(
    parse("at=2026-11-01T01:30:00", ALL, new Date("2026-11-01T06:00:00Z")).time,
  ).toEqual({ kind: "planned", at: "2026-11-01T01:30:00", offsetMinutes: -30 });
});

describe("planner chart state", () => {
  const first = { src: "/plot?at=1", alt: "Chart for 8:00" };
  const second = { src: "/plot?at=2", alt: "Chart for 9:00" };
  const third = { src: "/plot?at=3", alt: "Chart for 10:00" };
  const showing: PlannerPlotState = { kind: "showing", image: first };

  test("a new source preloads while the shown chart stays", () => {
    expect(
      nextPlannerPlotState(showing, { type: "requested", image: second }),
    ).toEqual({ kind: "updating", shown: first, next: second });
  });

  test("a loaded preload is shown", () => {
    const updating = nextPlannerPlotState(showing, {
      type: "requested",
      image: second,
    });
    expect(
      nextPlannerPlotState(updating, { type: "loaded", src: second.src }),
    ).toEqual({ kind: "showing", image: second });
  });

  test("a failed preload names the new time instead of keeping the old chart", () => {
    const updating = nextPlannerPlotState(showing, {
      type: "requested",
      image: second,
    });
    expect(
      nextPlannerPlotState(updating, { type: "failed", src: second.src }),
    ).toEqual({ kind: "failed", image: second });
  });

  test("the shown image failing is failed too", () => {
    expect(
      nextPlannerPlotState(showing, { type: "failed", src: first.src }),
    ).toEqual({ kind: "failed", image: first });
  });

  test("events for a superseded preload are ignored", () => {
    const updating = nextPlannerPlotState(
      nextPlannerPlotState(showing, { type: "requested", image: second }),
      { type: "requested", image: third },
    );
    expect(updating).toEqual({ kind: "updating", shown: first, next: third });
    expect(
      nextPlannerPlotState(updating, { type: "failed", src: second.src }),
    ).toBe(updating);
    expect(
      nextPlannerPlotState(updating, { type: "loaded", src: second.src }),
    ).toBe(updating);
  });

  test("after a failure a new source is shown directly", () => {
    expect(
      nextPlannerPlotState(
        { kind: "failed", image: second },
        { type: "requested", image: third },
      ),
    ).toEqual({ kind: "showing", image: third });
  });
});
