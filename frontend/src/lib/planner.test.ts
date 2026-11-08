import {
  closeDetail,
  closePlanner,
  nextPlannerPlotState,
  openDetail,
  openPlanner,
  type PlannerCapabilities,
  type PlannerPlotState,
  type PlannerState,
  parsePlannerState,
  plannerSliderMinutes,
  resetPlannerTime,
  setPlannerOffset,
  writePlannerState,
} from "./planner";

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
  ["before the slider range", "2026-05-13T03:00:00"],
  ["after the slider range", "2026-05-14T09:00:00"],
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
