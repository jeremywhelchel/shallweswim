import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useEffect } from "react";
import { BrowserRouter, Route, Routes, useParams } from "react-router-dom";
import { bootstrapLocation, useBootstrapView } from "../api/bootstrap";
import { AppShell } from "../components/AppShell";
import { assertNever } from "../lib/assertNever";
import {
  clearLastLocationCode,
  getLastLocationCode,
  recordAppVisit,
  setLastLocationCode,
} from "../lib/preferences";
import { EmbedPage } from "../pages/EmbedPage";
import { LocationPage } from "../pages/LocationPage";
import { LocationPlaceholderPage } from "../pages/LocationPlaceholderPage";
import { LocationsRoutePage } from "../pages/LocationsPage";
import { NotFoundPage } from "../pages/NotFoundPage";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 30_000,
      retry: 1,
      refetchOnWindowFocus: false,
    },
  },
});

export function DefaultLocationPage() {
  const bootstrap = useBootstrapView();
  const data = bootstrap.kind === "ready" ? bootstrap.data : null;
  const savedLocationCode = getLastLocationCode();
  const savedLocationIsValid = Boolean(
    data && savedLocationCode && bootstrapLocation(data, savedLocationCode),
  );

  useEffect(() => {
    if (data && savedLocationCode && !savedLocationIsValid) {
      clearLastLocationCode();
    }
  }, [data, savedLocationCode, savedLocationIsValid]);

  switch (bootstrap.kind) {
    case "loading":
    case "failed":
      return <LocationPlaceholderPage preserveDefaultUrl />;
    case "ready": {
      const locationCode =
        savedLocationIsValid && savedLocationCode
          ? savedLocationCode
          : bootstrap.data.default_location_code;
      return (
        <LocationPage
          bootstrap={bootstrap.data}
          key={locationCode}
          locationCode={locationCode}
        />
      );
    }
    default:
      return assertNever(bootstrap);
  }
}

export function LocationRoute() {
  const { locationCode } = useParams();
  const bootstrap = useBootstrapView();
  const data = bootstrap.kind === "ready" ? bootstrap.data : null;
  const effectiveCode = locationCode ?? data?.default_location_code ?? "nyc";

  useEffect(() => {
    if (data && bootstrapLocation(data, effectiveCode)) {
      setLastLocationCode(effectiveCode);
    }
  }, [data, effectiveCode]);

  switch (bootstrap.kind) {
    case "loading":
    case "failed":
      return <LocationPlaceholderPage locationCode={locationCode} />;
    case "ready":
      // Keyed by location so the conditions observer, the webcam load latch,
      // and local selections such as the temperature plot reset when
      // navigating between locations. The temperature unit lives in
      // localStorage and survives.
      return bootstrapLocation(bootstrap.data, effectiveCode) ? (
        <LocationPage
          bootstrap={bootstrap.data}
          key={effectiveCode}
          locationCode={effectiveCode}
        />
      ) : (
        <NotFoundPage />
      );
    default:
      return assertNever(bootstrap);
  }
}

export function App() {
  useEffect(() => {
    if (!/^\/[^/]+\/embed\/?$/.test(window.location.pathname)) {
      recordAppVisit();
    }
  }, []);

  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Routes>
          <Route path=":locationCode/embed" element={<EmbedPage />} />
          <Route element={<AppShell />}>
            <Route index element={<DefaultLocationPage />} />
            <Route path="locations" element={<LocationsRoutePage />} />
            <Route path=":locationCode" element={<LocationRoute />} />
            <Route path="*" element={<NotFoundPage />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </QueryClientProvider>
  );
}
