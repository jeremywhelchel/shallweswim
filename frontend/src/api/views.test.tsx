import {
  onlineManager,
  QueryClient,
  QueryClientProvider,
  useQueryClient,
} from "@tanstack/react-query";
import { renderHook, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { bootstrapViewFromQuery, useBootstrapView } from "./bootstrap";
import {
  conditionsViewFromQuery,
  useConditionsView,
  useLocationConditions,
} from "./conditions";
import type { components } from "./generated";

function wrapperFor(queryClient: QueryClient) {
  return ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );
}

function testQueryClient() {
  return new QueryClient({ defaultOptions: { queries: { retry: false } } });
}

afterEach(() => {
  onlineManager.setOnline(true);
  vi.unstubAllGlobals();
});

describe("view hooks against real queries", () => {
  test("a fetch paused while offline reads as loading", async () => {
    onlineManager.setOnline(false);
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    const { result } = renderHook(
      () => ({
        bootstrap: useBootstrapView(),
        conditions: useConditionsView("nyc"),
        query: useLocationConditions("nyc"),
      }),
      { wrapper: wrapperFor(testQueryClient()) },
    );

    await waitFor(() =>
      expect(result.current.query.fetchStatus).toBe("paused"),
    );
    // isLoading is false while paused; the views must still say loading.
    expect(result.current.query.isLoading).toBe(false);
    expect(result.current.conditions).toEqual({ kind: "loading" });
    expect(result.current.bootstrap).toEqual({ kind: "loading" });
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test("a refetch error keeps the last data and flags the refresh", async () => {
    const queryClient = testQueryClient();
    queryClient.setQueryData(["location-conditions", "nyc", null], conditions);
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("{}", { status: 503 })),
    );
    const { result } = renderHook(
      () => ({
        client: useQueryClient(),
        view: useConditionsView("nyc"),
      }),
      { wrapper: wrapperFor(queryClient) },
    );

    await result.current.client.refetchQueries({
      queryKey: ["location-conditions", "nyc", null],
    });

    await waitFor(() =>
      expect(result.current.view).toEqual({
        kind: "ready",
        data: conditions,
        refreshError: true,
      }),
    );
  });

  test("a failed fetch for a new time is failed, not the previous time's data", async () => {
    const queryClient = testQueryClient();
    queryClient.setQueryData(["location-conditions", "nyc", null], conditions);
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("{}", { status: 503 })),
    );
    const { result, rerender } = renderHook(
      ({ at }: { at: string | null }) => useConditionsView("nyc", at),
      {
        initialProps: { at: null as string | null },
        wrapper: wrapperFor(queryClient),
      },
    );
    expect(result.current).toEqual({
      kind: "ready",
      data: conditions,
      refreshError: false,
    });

    rerender({ at: "2026-05-13T08:30:00" });
    expect(result.current).toEqual({ kind: "placeholder", data: conditions });
    await waitFor(() => expect(result.current).toEqual({ kind: "failed" }));
  });
});

type LocationConditions = components["schemas"]["LocationConditions"];
type AppBootstrapResponse = components["schemas"]["AppBootstrapResponse"];

const conditions = {
  location: { code: "nyc", name: "New York", swim_location: "Beach" },
} as LocationConditions;
const bootstrap = { default_location_code: "nyc" } as AppBootstrapResponse;

describe("conditionsViewFromQuery", () => {
  test("first load in flight is loading", () => {
    expect(
      conditionsViewFromQuery({
        data: undefined,
        isPlaceholderData: false,
        status: "pending",
      }),
    ).toEqual({ kind: "loading" });
  });

  test("success is ready", () => {
    expect(
      conditionsViewFromQuery({
        data: conditions,
        isPlaceholderData: false,
        status: "success",
      }),
    ).toEqual({
      kind: "ready",
      data: conditions,
      refreshError: false,
    });
  });

  test("a refetch error with data keeps the data and flags it", () => {
    expect(
      conditionsViewFromQuery({
        data: conditions,
        isPlaceholderData: false,
        status: "error",
      }),
    ).toEqual({
      kind: "ready",
      data: conditions,
      refreshError: true,
    });
  });

  test("previous-time data shown while a new time loads is a placeholder", () => {
    expect(
      conditionsViewFromQuery({
        data: conditions,
        isPlaceholderData: true,
        status: "success",
      }),
    ).toEqual({ kind: "placeholder", data: conditions });
  });

  test("placeholder data with a failed fetch for the new time is failed", () => {
    expect(
      conditionsViewFromQuery({
        data: conditions,
        isPlaceholderData: true,
        status: "error",
      }),
    ).toEqual({ kind: "failed" });
  });

  test("an error with no data is failed", () => {
    expect(
      conditionsViewFromQuery({
        data: undefined,
        isPlaceholderData: false,
        status: "error",
      }),
    ).toEqual({ kind: "failed" });
  });
});

describe("bootstrapViewFromQuery", () => {
  test("pending, including paused offline, is loading", () => {
    expect(
      bootstrapViewFromQuery({ data: undefined, status: "pending" }),
    ).toEqual({ kind: "loading" });
  });

  test("an error with no data is failed", () => {
    expect(
      bootstrapViewFromQuery({ data: undefined, status: "error" }),
    ).toEqual({ kind: "failed" });
  });

  test("data is ready, even after a failed refetch", () => {
    expect(
      bootstrapViewFromQuery({ data: bootstrap, status: "success" }),
    ).toEqual({ kind: "ready", data: bootstrap });
    expect(
      bootstrapViewFromQuery({ data: bootstrap, status: "error" }),
    ).toEqual({ kind: "ready", data: bootstrap });
  });
});
