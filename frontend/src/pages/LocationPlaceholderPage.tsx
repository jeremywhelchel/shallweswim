import { Link } from "react-router-dom";
import { bootstrapLocation, useBootstrapView } from "../api/bootstrap";
import { PageMessage } from "../components/PageMessage";
import { assertNever } from "../lib/assertNever";

type LocationPlaceholderPageProps = {
  locationCode?: string;
  preserveDefaultUrl?: boolean;
};

export function LocationPlaceholderPage({
  locationCode,
  preserveDefaultUrl = false,
}: LocationPlaceholderPageProps) {
  const bootstrap = useBootstrapView();

  switch (bootstrap.kind) {
    case "loading":
      return <PageMessage title="Loading app shell" />;
    case "failed":
      return (
        <PageMessage
          tone="warning"
          title="App metadata is unavailable"
          body="The React shell loaded, but bootstrap metadata could not be fetched."
        />
      );
    case "ready":
      break;
    default:
      return assertNever(bootstrap);
  }

  // "Location not found" only once bootstrap has answered and the code is
  // not in it.
  const effectiveCode = locationCode ?? bootstrap.data.default_location_code;
  const location = bootstrapLocation(bootstrap.data, effectiveCode)?.metadata;

  if (!location) {
    return (
      <PageMessage
        tone="warning"
        title="Location not found"
        body={`No app metadata exists for ${effectiveCode}.`}
      />
    );
  }

  return (
    <section className="space-y-5">
      <div>
        <p className="font-medium text-swim-current text-sm uppercase">
          {preserveDefaultUrl ? "Default location" : "Location"}
        </p>
        <h1 className="mt-1 font-semibold text-3xl text-swim-ink">
          {location.name}
        </h1>
        <p className="mt-2 max-w-2xl text-base text-slate-700">
          {location.swim_location}
        </p>
      </div>

      <div className="grid gap-3 sm:grid-cols-3">
        <StatusTile
          label="Temperature"
          enabled={location.features.temperature}
        />
        <StatusTile label="Tides" enabled={location.features.tides} />
        <StatusTile label="Currents" enabled={location.features.currents} />
      </div>

      <div className="border-swim-line border-l-4 bg-white px-4 py-3">
        <p className="text-sm text-slate-700">
          React app shell route loaded for <strong>{effectiveCode}</strong>.
          Feature parity starts in the next milestone.
        </p>
      </div>

      {location.features.currents ? (
        <Link
          className="inline-flex min-h-11 items-center rounded bg-swim-blue px-4 py-2 font-medium text-white"
          to={`/${effectiveCode}?planner=open`}
        >
          Currents
        </Link>
      ) : null}
    </section>
  );
}

function StatusTile({ label, enabled }: { label: string; enabled: boolean }) {
  return (
    <div className="border-swim-line rounded border bg-white p-4">
      <p className="font-medium text-sm">{label}</p>
      <p className={enabled ? "text-swim-tide" : "text-slate-500"}>
        {enabled ? "Configured" : "Not configured"}
      </p>
    </div>
  );
}
