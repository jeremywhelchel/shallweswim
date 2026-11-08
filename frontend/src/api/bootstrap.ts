import { type UseQueryResult, useQuery } from "@tanstack/react-query";
import { apiClient } from "./client";
import type { components } from "./generated";

type AppBootstrapResponse = components["schemas"]["AppBootstrapResponse"];

/**
 * What a page can render from the bootstrap fetch. Bootstrap is static
 * metadata, so data from an earlier success stays `ready` even if a later
 * refetch fails. A fetch paused while the browser is offline is `loading`,
 * never a missing location.
 */
export type BootstrapView =
  | { kind: "loading" }
  | { kind: "failed" }
  | { kind: "ready"; data: AppBootstrapResponse };

export function useAppBootstrap() {
  return useQuery({
    queryKey: ["app-bootstrap"],
    queryFn: async () => {
      const { data, error } = await apiClient.GET("/api/app/bootstrap");

      if (error) {
        throw new Error("Bootstrap request failed");
      }

      return data;
    },
  });
}

export function bootstrapViewFromQuery(
  query: Pick<UseQueryResult<AppBootstrapResponse>, "data" | "status">,
): BootstrapView {
  if (query.data !== undefined) {
    return { kind: "ready", data: query.data };
  }
  // With no data, TanStack reports a fetch paused while offline as status
  // "pending", so it reads as loading here.
  return query.status === "error" ? { kind: "failed" } : { kind: "loading" };
}

export function useBootstrapView(): BootstrapView {
  return bootstrapViewFromQuery(useAppBootstrap());
}
