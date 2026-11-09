import { formatStationTimestamp, formatTideDate, formatTime } from "./format";

// The viewer is in Sydney; the wall time belongs to New York. Node reads TZ
// lazily, so setting it here, before any Date is built, takes effect.
process.env.TZ = "Australia/Sydney";

test("the viewer's zone is not the test's assumed zone", () => {
  expect(new Date(2026, 4, 13, 12).getTimezoneOffset()).toBe(-600);
});

test("formats a naive location wall time as written, in any viewer zone", () => {
  expect(formatTime("2026-05-13T06:00:00")).toBe("6:00 AM");
  expect(formatTideDate("2026-05-13T06:00:00")).toBe("Wednesday, May 13");
  expect(formatStationTimestamp("2026-05-13T23:30:00")).toBe(
    "May 13 at 11:30 PM",
  );
});

test("an offset on the string does not move the wall time", () => {
  expect(formatTime("2026-05-13T06:00:00-04:00")).toBe("6:00 AM");
});

test("a microsecond timestamp formats like its whole-second form", () => {
  expect(formatStationTimestamp("2026-11-08T18:59:24.634746")).toBe(
    formatStationTimestamp("2026-11-08T18:59:24"),
  );
  expect(formatTime("2026-11-08T18:59:24.634746-05:00")).toBe("6:59 PM");
});

test("an invalid or missing time renders empty", () => {
  expect(formatTime("2026-13-13T06:00:00")).toBe("");
  expect(formatTime(undefined)).toBe("");
});
