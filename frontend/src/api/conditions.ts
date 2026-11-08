import {
  keepPreviousData,
  type UseQueryResult,
  useQuery,
} from "@tanstack/react-query";
import { apiClient } from "./client";
import type { components } from "./generated";

type LocationConditions = components["schemas"]["LocationConditions"];

const REFRESH_INTERVAL_MS = 60_000;

/**
 * What a page can render from the conditions fetch, derived in one place so
 * every page reads the same lifecycle.
 *
 * - `loading`: no data yet, including a fetch paused while offline.
 * - `placeholder`: the requested time is loading and `data` is the previous
 *   planner time's answer, kept on screen until the new one arrives.
 * - `ready`: data for the requested time. `refreshError` is true when a later
 *   refetch failed and `data` is the last good answer. A tide or current
 *   missing from `data` is a prediction the server does not hold for that
 *   time, whether or not a refresh failed.
 * - `failed`: the fetch for the requested time failed and there is no data
 *   for it, including when only the previous time's data was on screen.
 */
export type ConditionsView =
  | { kind: "loading" }
  | { kind: "placeholder"; data: LocationConditions }
  | { kind: "ready"; data: LocationConditions; refreshError: boolean }
  | { kind: "failed" };

export const CONDITIONS_REFRESH_ERROR_MESSAGE =
  "Could not refresh latest conditions. Showing last loaded data.";
export const CONDITIONS_FAILED_MESSAGE =
  "Unable to load latest conditions. Please try again later.";
export const PLANNED_CONDITIONS_FAILED_MESSAGE =
  "Unable to load conditions for the planned time. Please try again later.";

export function useLocationConditions(
  locationCode: string,
  at?: string | null,
) {
  return useQuery({
    queryKey: ["location-conditions", locationCode, at ?? null],
    queryFn: async () => {
      const { data, error } = await apiClient.GET(
        "/api/{location}/conditions",
        {
          params: {
            path: { location: locationCode },
            query: at ? { at } : undefined,
          },
        },
      );

      if (error) {
        throw new Error("Conditions request failed");
      }

      return data;
    },
    enabled: Boolean(locationCode),
    placeholderData: keepPreviousData,
    refetchInterval: at ? false : REFRESH_INTERVAL_MS,
    refetchIntervalInBackground: false,
    refetchOnWindowFocus: false,
  });
}

export function conditionsViewFromQuery(
  query: Pick<
    UseQueryResult<LocationConditions>,
    "data" | "isPlaceholderData" | "status"
  >,
): ConditionsView {
  if (query.data !== undefined && query.isPlaceholderData) {
    // Placeholder data belongs to another time: once the requested time's
    // fetch fails there is nothing to show for it. (TanStack drops the
    // placeholder on error, but the view does not rely on that.)
    return query.status === "error"
      ? { kind: "failed" }
      : { kind: "placeholder", data: query.data };
  }
  if (query.data !== undefined) {
    return {
      kind: "ready",
      data: query.data,
      refreshError: query.status === "error",
    };
  }
  // With no data, TanStack reports a fetch paused while offline as status
  // "pending", so it reads as loading here.
  return query.status === "error" ? { kind: "failed" } : { kind: "loading" };
}

export function useConditionsView(
  locationCode: string,
  at?: string | null,
): ConditionsView {
  return conditionsViewFromQuery(useLocationConditions(locationCode, at));
}
