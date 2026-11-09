import { useParams } from "react-router-dom";
import {
  type BootstrapView,
  bootstrapLocation,
  useBootstrapView,
} from "../api/bootstrap";
import {
  CONDITIONS_FAILED_MESSAGE,
  CONDITIONS_REFRESH_ERROR_MESSAGE,
  type ConditionsView,
  useConditionsView,
} from "../api/conditions";
import type { components } from "../api/generated";
import { PageMessage } from "../components/PageMessage";
import { usePageTitle } from "../hooks/usePageTitle";
import { useTemperatureUnit } from "../hooks/useTemperatureUnit";
import { assertNever } from "../lib/assertNever";
import {
  formatAge,
  formatMagnitude,
  formatTime,
  formatTimestamp,
} from "../lib/format";
import { locationPageTitle } from "../lib/pageTitle";
import { TemperatureSummary, WindyEmbed } from "./LocationPage";
import "../styles/embed.css";

type Location = components["schemas"]["AppBootstrapLocation"];

export function EmbedPage() {
  const { locationCode = "" } = useParams();
  const bootstrap = useBootstrapView();
  const location =
    bootstrap.kind === "ready"
      ? bootstrapLocation(bootstrap.data, locationCode)
      : undefined;
  usePageTitle(
    location
      ? locationPageTitle(location.metadata.swim_location)
      : "Swimming conditions | shall we swim?",
  );

  return (
    <main
      className="swim-embed"
      aria-label={
        location
          ? `Swimming conditions at ${location.metadata.swim_location}`
          : "Swimming conditions"
      }
    >
      {location ? (
        <EmbedConditions key={locationCode} location={location} />
      ) : (
        <PageMessage title={embedBootstrapTitle(bootstrap)} />
      )}
      <footer className="text-sm">
        For more info see{" "}
        <a
          className="text-swim-blue underline"
          href={location ? `/${location.metadata.code}` : "/"}
          target="_blank"
          rel="noopener noreferrer"
        >
          shallweswim.today
        </a>
        .
      </footer>
    </main>
  );
}

function embedBootstrapTitle(bootstrap: BootstrapView) {
  switch (bootstrap.kind) {
    case "loading":
      return "Loading swimming conditions";
    case "failed":
      return "Unable to load swimming conditions";
    case "ready":
      return "Location not found";
    default:
      return assertNever(bootstrap);
  }
}

function embedStatus(
  view: ConditionsView,
  features: Location["metadata"]["features"],
) {
  switch (view.kind) {
    case "loading":
    case "placeholder":
      return "Loading latest conditions…";
    case "failed":
      return CONDITIONS_FAILED_MESSAGE;
    case "ready": {
      if (view.refreshError) {
        return CONDITIONS_REFRESH_ERROR_MESSAGE;
      }
      const { temperature, tides, current } = view.data;
      const partial =
        (features.temperature && !temperature) ||
        (features.tides &&
          (!tides?.past.length || (tides?.next.length ?? 0) < 2)) ||
        (features.currents && !current);
      return partial ? "Some conditions are currently unavailable." : "";
    }
    default:
      return assertNever(view);
  }
}

function EmbedConditions({ location }: { location: Location }) {
  const { metadata } = location;
  const conditions = useConditionsView(metadata.code);
  const [unit, setUnit] = useTemperatureUnit(metadata.default_temperature_unit);
  const data = conditions.kind === "ready" ? conditions.data : undefined;
  const { tides, current } = data ?? {};
  const features = metadata.features;
  const status = embedStatus(conditions, features);
  // Placeholder data is another query's answer; this page never changes its
  // query, so it reads as loading.
  const isLoading =
    conditions.kind === "loading" || conditions.kind === "placeholder";
  const events = [tides?.past.at(-1), tides?.next[0], tides?.next[1]];
  // There is data, even if a later refresh failed, so a missing tide or
  // current is a prediction the server does not hold for this time, not a
  // failed load.
  const predictionAbsent = conditions.kind === "ready";

  return (
    <>
      <div
        role="status"
        className={status ? "text-sm text-swim-ink" : "sr-only"}
      >
        {status}
      </div>
      <div
        className={`grid items-start gap-3 ${features.temperature && (features.tides || features.currents) ? "md:grid-cols-[minmax(0,1fr)_minmax(0,1.5fr)]" : ""}`}
      >
        {features.temperature ? (
          isLoading ? (
            <section className="embed-card" aria-busy="true">
              <h2 className="font-semibold">Water Temperature</h2>
              <p className="mt-2 text-sm">Loading water temperature…</p>
            </section>
          ) : (
            <TemperatureSummary
              className="embed-card"
              conditions={data}
              location={location}
              onSetTemperatureUnit={setUnit}
              temperatureUnit={unit}
            />
          )
        ) : null}
        {features.tides || features.currents ? (
          <div className="min-w-0 space-y-3">
            {features.tides ? (
              <section aria-label="Tides" className="embed-card">
                <h2 className="mb-2 font-semibold">Tides</h2>
                {predictionAbsent && !tides ? (
                  <p className="text-sm">No tide prediction for this time.</p>
                ) : (
                  <div className="grid grid-cols-3 gap-2">
                    {events.map((event, index) => (
                      <div
                        className="embed-tide"
                        key={["Last", "Next", "Following"][index]}
                      >
                        <h3 className="font-semibold capitalize">
                          {["Last", "Next", "Following"][index]} {event?.type}{" "}
                          tide
                        </h3>
                        {event ? (
                          <time dateTime={event.time} className="mt-2 block">
                            <span className="block">
                              {formatTimestamp(event.time, {
                                weekday: "short",
                                month: "short",
                                day: "numeric",
                              })}
                            </span>
                            <strong className="mt-1 block tabular-nums">
                              {formatTime(event.time)}
                            </strong>
                          </time>
                        ) : (
                          <p className="mt-2">
                            {isLoading ? "Loading…" : "Unavailable"}
                          </p>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </section>
            ) : null}
            {features.currents ? (
              <section aria-label="Current estimate" className="embed-card">
                <h2 className="font-semibold">Current estimate</h2>
                {current ? (
                  <>
                    <p className="mt-2 text-base">
                      {current.state_description ??
                        current.direction ??
                        (current.freshness?.state === "old"
                          ? "Last observed flow"
                          : "Observed flow")}
                    </p>
                    <p className="mt-1 text-sm">
                      <strong className="font-mono text-xl">
                        {formatMagnitude(Math.abs(current.magnitude))}
                      </strong>{" "}
                      knots
                    </p>
                    {current.freshness &&
                    current.freshness.state !== "fresh" ? (
                      <p className="mt-1 text-sm">
                        Last reading {formatAge(current.freshness.age_seconds)}
                        {current.freshness.state === "old"
                          ? ". No newer reading is available."
                          : "."}
                      </p>
                    ) : null}
                  </>
                ) : (
                  <p className="mt-2 text-sm">
                    {isLoading
                      ? "Loading…"
                      : predictionAbsent
                        ? "No current prediction for this time."
                        : "Unavailable"}
                  </p>
                )}
                {features.water_movement_detail ? (
                  <a
                    className="mt-2 inline-block text-sm text-swim-blue underline"
                    href={`/${metadata.code}?detail=open`}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    Current details
                  </a>
                ) : null}
              </section>
            ) : null}
          </div>
        ) : null}
      </div>
      <section aria-label="Windy map and forecast" className="embed-card">
        <h2 className="mb-2 font-semibold">Map and forecast</h2>
        <WindyEmbed
          config={location.integrations.windy}
          metadata={metadata}
          temperatureUnit={unit}
        />
      </section>
    </>
  );
}
