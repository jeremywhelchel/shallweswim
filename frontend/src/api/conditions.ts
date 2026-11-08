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
 * - `ready`: data to show. `refreshError` is true when a later refetch failed
 *   and `data` is the last good answer. `isPlaceholder` is true while `data`
 *   belongs to the previous planner time and the requested time is loading.
 *   A tide or current missing from `data` is a prediction the server does not
 *   hold for that time, whether or not a refresh failed.
 * - `failed`: the fetch failed and there is no data to show.
 */
export type ConditionsView =
  | { kind: "loading" }
  | {
      kind: "ready";
      data: LocationConditions;
      refreshError: boolean;
      isPlaceholder: boolean;
    }
  | { kind: "failed" };

export const CONDITIONS_REFRESH_ERROR_MESSAGE =
  "Could not refresh latest conditions. Showing last loaded data.";
export const CONDITIONS_FAILED_MESSAGE =
  "Unable to load latest conditions. Please try again later.";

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
  if (query.data !== undefined) {
    return {
      kind: "ready",
      data: query.data,
      refreshError: query.status === "error",
      isPlaceholder: query.isPlaceholderData,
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
