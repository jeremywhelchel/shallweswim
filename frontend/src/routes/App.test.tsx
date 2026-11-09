import {
  onlineManager,
  QueryClient,
  QueryClientProvider,
} from "@tanstack/react-query";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import type { ConditionsView } from "../api/conditions";
import type { components } from "../api/generated";
import type { TransitStatus } from "../api/transit";
import {
  LOCATIONS_PAGE_TITLE,
  locationPageTitle,
  PAGE_NOT_FOUND_TITLE,
} from "../lib/pageTitle";
import { EmbedPage } from "../pages/EmbedPage";
import {
  ConditionsSummary,
  LocationPage,
  PlannerPlotImage,
} from "../pages/LocationPage";
import { LocationPlaceholderPage } from "../pages/LocationPlaceholderPage";
import { LocationsPage, LocationsRoutePage } from "../pages/LocationsPage";
import { NotFoundPage } from "../pages/NotFoundPage";
import { DefaultLocationPage, LocationRoute } from "./App";

// Fixtures plan for 2026-05-13T08:30 New York time, which the planner accepts
// only within its range of the current time, so pin the clock to 07:30 there
// (as the e2e suite does). Only Date is faked; timers stay real for waitFor.
const FIXED_NOW = new Date("2026-05-13T11:30:00Z");

beforeEach(() => {
  vi.useFakeTimers({ now: FIXED_NOW, toFake: ["Date"] });
  window.localStorage.clear();
  document.title = "shall we swim?";
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  onlineManager.setOnline(true);
});

const bootstrapPayload: components["schemas"]["AppBootstrapResponse"] = {
  app_name: "shall we swim?",
  short_name: "shallweswim",
  default_location_code: "nyc",
  location_order: ["nyc"],
  source_code_link: {
    label: "jeremywhelchel/shallweswim",
    url: "https://github.com/jeremywhelchel/shallweswim",
    description: "Site source on github:",
  },
  locations: {
    nyc: {
      metadata: {
        code: "nyc",
        name: "New York",
        nav_label: "New York, NY",
        swim_location: "Grimaldo's Chair, Brighton Beach",
        swim_location_link: "https://example.com",
        description:
          "A mid-beach swimming spot at NYC's Brighton Beach, near Coney Island, used by local swimmers year-round.",
        latitude: 40.573,
        longitude: -73.954,
        timezone: "US/Eastern",
        default_temperature_unit: "F",
        temperature_note:
          "The Battery is at the southern tip of Manhattan, not Brighton Beach.",
        temperature_source_at_swim_location: false,
        water_movement_note:
          "Current predictions combine nearby channel stations rather than a sensor at the swim spot.",
        features: {
          temperature: true,
          tides: true,
          currents: true,
          water_movement_planning: true,
          water_movement_detail: true,
          water_movement_detail_plot_type: "current_tide",
          webcam: false,
          transit: false,
          windy: false,
        },
        temperature_plots: {
          live: true,
          historic: true,
        },
        citations: {
          location_info:
            'Location info: <a href="https://example.com">CIBBOWS, essentials</a>',
          temperature: '<a href="https://example.com/temp">Temp source</a>',
          tides: '<a href="https://example.com/tides">Tide source</a>',
          currents: '<a href="https://example.com/currents">Current source</a>',
        },
      },
      integrations: {
        webcam: null,
        transit_routes: [],
        transit_source: null,
        resources: [
          {
            label: "NYC Health beach information",
            url: "https://www.nyc.gov/site/doh/health/health-topics/beach-homepage.page",
            description: "Water quality samples and official beach status.",
          },
        ],
        windy: null,
      },
    },
  },
};

const conditionsPayload: components["schemas"]["LocationConditions"] = {
  location: {
    code: "nyc",
    name: "New York",
    swim_location: "Grimaldo's Chair, Brighton Beach",
  },
  temperature: {
    timestamp: "2026-05-13T07:30:00-04:00",
    water_temp_f: 61.4,
    water_temp_c: 16.3,
    station_name: "Coney Island",
    freshness: { state: "fresh", age_seconds: 1800 },
  },
  tides: {
    past: [
      {
        time: "2026-05-13T06:00:00-04:00",
        type: "low",
        prediction: 0.2,
      },
    ],
    next: [
      {
        time: "2026-05-13T12:00:00-04:00",
        type: "high",
        prediction: 4.8,
      },
      {
        time: "2026-05-13T18:15:00-04:00",
        type: "low",
        prediction: 0.4,
      },
    ],
    state: {
      timestamp: "2026-05-13T07:30:00-04:00",
      estimated_height: 1.6,
      units: "ft",
      trend: "rising",
      height_pct: 0.35,
    },
  },
  current: {
    timestamp: "2026-05-13T07:30:00-04:00",
    direction: "ebbing",
    phase: "ebb",
    strength: "moderate",
    trend: "building",
    magnitude: 1.25,
    magnitude_pct: 0.5,
    state_description: "moderate ebb and building",
    range: {
      slack: {
        timestamp: "2026-05-13T05:45:00",
        magnitude: 0,
        units: "kt",
        phase: null,
      },
      peak: {
        timestamp: "2026-05-13T08:30:00",
        magnitude: 1.8,
        units: "kt",
        phase: "ebb",
      },
    },
    source_type: "prediction",
  },
};

const shiftedConditionsPayload: components["schemas"]["LocationConditions"] = {
  ...conditionsPayload,
  current: {
    ...(conditionsPayload.current as components["schemas"]["CurrentInfo"]),
    timestamp: "2026-05-13T08:30:00",
    magnitude: 1.4,
    trend: "easing",
  },
  tides: {
    past: conditionsPayload.tides?.past ?? [],
    next: conditionsPayload.tides?.next ?? [],
    state: {
      timestamp: "2026-05-13T08:30:00-04:00",
      estimated_height: 2.2,
      units: "ft",
      trend: "rising",
      height_pct: 0.52,
    },
  },
};

function renderLocation({
  bootstrap = bootstrapPayload,
  conditions = conditionsPayload,
  initialEntry = "/",
  locationCode = "nyc",
  shiftedConditions = shiftedConditionsPayload,
  transitStatuses = {},
}: {
  bootstrap?: components["schemas"]["AppBootstrapResponse"];
  conditions?: components["schemas"]["LocationConditions"];
  initialEntry?: string;
  locationCode?: string;
  shiftedConditions?: components["schemas"]["LocationConditions"];
  transitStatuses?: Record<string, TransitStatus>;
} = {}) {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false, staleTime: Number.POSITIVE_INFINITY },
    },
  });
  queryClient.setQueryData(["location-conditions", locationCode, null], {
    ...conditions,
    location: {
      ...conditions.location,
      code: locationCode,
    },
  });
  queryClient.setQueryData(
    ["location-conditions", locationCode, "2026-05-13T08:30:00"],
    {
      ...shiftedConditions,
      location: {
        ...shiftedConditions.location,
        code: locationCode,
      },
    },
  );
  for (const route of bootstrap.locations[locationCode].integrations
    .transit_routes ?? []) {
    const seededStatus =
      transitStatuses[
        `${route.goodservice_route_id}:${route.goodservice_direction}`
      ];
    if (seededStatus) {
      queryClient.setQueryData(
        [
          "transit-route",
          route.goodservice_route_id,
          route.goodservice_direction,
        ],
        seededStatus,
      );
    }
  }
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[initialEntry]}>
        <LocationPage bootstrap={bootstrap} locationCode={locationCode} />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

function renderLocationWithConditions({
  conditions,
  initialEntry = "/nyc?detail=open",
}: {
  conditions: components["schemas"]["LocationConditions"];
  initialEntry?: string;
}) {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false, staleTime: Number.POSITIVE_INFINITY },
    },
  });
  const at = new URL(`http://test${initialEntry}`).searchParams.get("at");
  queryClient.setQueryData(["location-conditions", "nyc", at], conditions);

  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[initialEntry]}>
        <LocationPage bootstrap={bootstrapPayload} locationCode="nyc" />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

function readyView(
  data: components["schemas"]["LocationConditions"],
  { refreshError = false }: { refreshError?: boolean } = {},
): ConditionsView {
  return { kind: "ready", data, refreshError };
}

function renderConditions(
  overrides: Partial<components["schemas"]["LocationConditions"]> = {},
) {
  return render(
    <MemoryRouter>
      <ConditionsSummary
        location={bootstrapPayload.locations.nyc}
        onSetTemperatureUnit={() => {}}
        temperatureUnit="F"
        view={readyView({ ...conditionsPayload, ...overrides })}
      />
    </MemoryRouter>,
  );
}

test("updates the document title for the selected location", async () => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false, staleTime: Number.POSITIVE_INFINITY },
    },
  });
  const syntheticSfoLocation = syntheticLocation({ code: "sfo" });
  const sfoLocation = {
    ...syntheticSfoLocation,
    metadata: {
      ...syntheticSfoLocation.metadata,
      swim_location: "Aquatic Park",
    },
  };
  const bootstrap = {
    ...bootstrapPayload,
    location_order: ["nyc", "sfo"],
    locations: {
      ...bootstrapPayload.locations,
      sfo: sfoLocation,
    },
  };

  const view = render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <LocationPage bootstrap={bootstrap} locationCode="nyc" />
      </MemoryRouter>
    </QueryClientProvider>,
  );

  await waitFor(() =>
    expect(document.title).toBe(
      locationPageTitle("Grimaldo's Chair, Brighton Beach"),
    ),
  );

  view.rerender(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <LocationPage bootstrap={bootstrap} locationCode="sfo" />
      </MemoryRouter>
    </QueryClientProvider>,
  );

  await waitFor(() =>
    expect(document.title).toBe(locationPageTitle("Aquatic Park")),
  );
});

test("updates the document title for route-level non-location pages", async () => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false, staleTime: Number.POSITIVE_INFINITY },
    },
  });

  const view = render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <LocationsPage bootstrap={bootstrapPayload} />
      </MemoryRouter>
    </QueryClientProvider>,
  );

  await waitFor(() => expect(document.title).toBe(LOCATIONS_PAGE_TITLE));

  view.rerender(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <NotFoundPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );

  await waitFor(() => expect(document.title).toBe(PAGE_NOT_FOUND_TITLE));
});

function tideState(
  trend: components["schemas"]["TideTrend"],
  heightPct: number,
): components["schemas"]["TideState"] {
  return {
    timestamp: "2026-05-13T07:30:00-04:00",
    estimated_height: 1.6,
    units: "ft",
    trend,
    height_pct: heightPct,
  };
}

function currentState(
  overrides: Partial<components["schemas"]["CurrentInfo"]> = {},
): components["schemas"]["CurrentInfo"] {
  return {
    ...(conditionsPayload.current as components["schemas"]["CurrentInfo"]),
    ...overrides,
  };
}

function syntheticLocation({
  code,
  features = {},
  integrations = {},
  metadata = {},
  temperaturePlots = {},
}: {
  code: string;
  features?: Partial<components["schemas"]["AppFeatureFlags"]>;
  integrations?: Partial<components["schemas"]["AppExternalIntegrations"]>;
  metadata?: Partial<components["schemas"]["AppLocationMetadata"]>;
  temperaturePlots?: Partial<components["schemas"]["AppTemperaturePlotConfig"]>;
}): components["schemas"]["AppBootstrapLocation"] {
  return {
    metadata: {
      ...bootstrapPayload.locations.nyc.metadata,
      code,
      name: `Test ${code.toUpperCase()}`,
      nav_label: `Test ${code.toUpperCase()}`,
      swim_location: "Test Beach",
      swim_location_link: "https://example.com/test-beach",
      description: "Synthetic swimming location for capability tests.",
      latitude: 38,
      longitude: -85,
      timezone: "US/Eastern",
      temperature_note: null,
      features: {
        temperature: false,
        tides: false,
        currents: false,
        water_movement_planning: false,
        water_movement_detail: false,
        water_movement_detail_plot_type: null,
        webcam: false,
        transit: false,
        windy: false,
        ...features,
      },
      temperature_plots: {
        live: false,
        historic: false,
        ...temperaturePlots,
      },
      citations: {
        location_info:
          'Location info: <a href="https://example.com/test-beach">Test Beach</a>',
        temperature: '<a href="https://example.com/temp">Temp source</a>',
        tides: features.tides
          ? '<a href="https://example.com/tides">Tide source</a>'
          : null,
        currents: features.currents
          ? '<a href="https://example.com/currents">Current source</a>'
          : null,
      },
      ...metadata,
    },
    integrations: {
      webcam: null,
      transit_routes: [],
      transit_source: null,
      windy: null,
      ...integrations,
    },
  };
}

function syntheticBootstrap(
  location: components["schemas"]["AppBootstrapLocation"],
): components["schemas"]["AppBootstrapResponse"] {
  return {
    ...bootstrapPayload,
    default_location_code: location.metadata.code,
    location_order: [location.metadata.code],
    locations: {
      [location.metadata.code]: location,
    },
  };
}

function syntheticConditions({
  code,
  current = null,
  temperature = conditionsPayload.temperature,
  tides = null,
}: {
  code: string;
  current?: components["schemas"]["CurrentInfo"] | null;
  temperature?: components["schemas"]["TemperatureInfo"] | null;
  tides?: components["schemas"]["TideInfo"] | null;
}): components["schemas"]["LocationConditions"] {
  return {
    ...conditionsPayload,
    location: {
      code,
      name: `Test ${code.toUpperCase()}`,
      swim_location: "Test Beach",
    },
    current,
    temperature,
    tides,
  };
}

test("renders the NYC location page from bootstrap and conditions metadata", async () => {
  renderLocation();

  expect(
    await screen.findByRole("heading", { name: "shall we swim today?" }),
  ).toBeVisible();
  expect(screen.getByText("Grimaldo's Chair, Brighton Beach")).toBeVisible();
  expect(
    screen.getByText(/A mid-beach swimming spot at NYC's Brighton Beach/),
  ).toBeVisible();
  expect(
    screen.getByText(
      /Water temperature at Grimaldo's Chair, Brighton Beach may differ/,
    ),
  ).toBeVisible();
  expect(
    screen.queryByRole("region", { name: "Temperature data note" }),
  ).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Info" }));
  expect(
    screen.getByRole("region", { name: "Temperature data note" }),
  ).toHaveTextContent(
    "The Battery is at the southern tip of Manhattan, not Brighton Beach.",
  );
  expect(screen.getByText("61.4°F")).toBeVisible();
  expect(screen.getByRole("heading", { name: "Water Movement" })).toBeVisible();
  expect(screen.getByText("Predicted")).toBeVisible();
  expect(
    screen.getByText(
      "At Grimaldo's, expect a fast push west toward Coney Island Pier. The current is getting stronger.",
    ),
  ).toBeVisible();
  expect(
    screen.queryByText(/Tide height is rising; ebb current/),
  ).not.toBeInTheDocument();
  expect(screen.getByText("TIDE")).toBeVisible();
  // Trend word is rendered in two CSS-toggled locations (mobile header /
  // desktop arrow callout); just confirm it's in the DOM at least once.
  expect(screen.getAllByText(/rising/).length).toBeGreaterThan(0);
  expect(screen.getByText(/low 0.2 ft/)).toBeVisible();
  expect(screen.getByText("1.6 ft")).toBeVisible();
  expect(screen.getByText(/high 4.8 ft/)).toBeVisible();
  expect(screen.getByText("CURRENT")).toBeVisible();
  expect(
    screen.getByText((_, element) => {
      const text = element?.textContent?.replace(/\s+/g, " ").trim();
      return text === "slack · 5:45 AM";
    }),
  ).toBeVisible();
  expect(screen.getByText("1.3 kt")).toBeVisible();
  expect(screen.getByText(/peak 1.8 kt/)).toBeVisible();
  expect(
    screen.getByRole("heading", { name: "Local Info & Data Sources" }),
  ).toBeVisible();
  expect(screen.getByRole("link", { name: "Temp source" })).toHaveAttribute(
    "target",
    "_blank",
  );
  expect(screen.getByRole("link", { name: "Temp source" })).toHaveAttribute(
    "rel",
    "noopener noreferrer",
  );
  expect(
    screen.getByRole("link", { name: "NOAA CO-OPS Station NYH1905_12" }),
  ).toHaveAttribute("target", "_blank");
  expect(
    screen.getByRole("link", { name: "NOAA CO-OPS Station NYH1905_12" }),
  ).toHaveAttribute(
    "href",
    "https://tidesandcurrents.noaa.gov/noaacurrents/predictions?id=NYH1905_12",
  );
  expect(
    screen.getByRole("link", { name: "NOAA CO-OPS Station ACT3876" }),
  ).toHaveAttribute("target", "_blank");
  expect(
    screen.getByRole("link", { name: "NOAA CO-OPS Station ACT3876" }),
  ).toHaveAttribute(
    "href",
    "https://tidesandcurrents.noaa.gov/noaacurrents/predictions?id=ACT3876_1",
  );
  expect(screen.queryByRole("link", { name: "Current source" })).toBeNull();
  expect(
    screen.getByRole("link", {
      name: "Tidal current charts, New York Harbor",
    }),
  ).toBeVisible();
  expect(
    screen.getAllByText((_, element) => {
      const text = element?.textContent?.replace(/\s+/g, " ").trim();
      return Boolean(
        text?.includes("Tidal current charts, New York Harbor from U.S."),
      );
    }).length,
  ).toBeGreaterThan(0);
  expect(screen.getByRole("img", { name: "Map credit" })).toBeVisible();
  expect(
    screen.getByRole("link", { name: "NYC Health beach information" }),
  ).toHaveAttribute(
    "href",
    "https://www.nyc.gov/site/doh/health/health-topics/beach-homepage.page",
  );
  expect(screen.getByRole("link", { name: "Liam Hartigan" })).toBeVisible();
  expect(
    screen.getAllByText((_, element) => {
      const text = element?.textContent?.replace(/\s+/g, " ").trim();
      return (
        text ===
        "Coney Island Brighton Beach Map, Gary Atlas 5000 Edition, by Liam Hartigan"
      );
    }).length,
  ).toBeGreaterThan(0);
  expect(screen.getByRole("button", { name: "Details" })).toBeVisible();
  expect(screen.getByRole("button", { name: "Plan" })).toBeVisible();
  expect(screen.queryByRole("button", { name: "Now" })).toBeNull();
  expect(screen.queryByRole("region", { name: "Planner mode" })).toBeNull();
  expect(
    screen.queryByRole("img", { name: /^Tide and current plot/ }),
  ).not.toBeInTheDocument();
});

test("toggles water temperature units and persists the preference", async () => {
  renderLocation();

  expect(await screen.findByText("61.4°F")).toBeVisible();

  fireEvent.click(screen.getByRole("button", { name: "°C" }));

  expect(screen.getByText("16.3°C")).toBeVisible();
  expect(
    JSON.parse(
      window.localStorage.getItem("shallweswim.appPreferences") ?? "{}",
    ).temperatureUnit,
  ).toBe("C");
});

test("omits temperature difference caveat when station and swim spot match", async () => {
  const location = syntheticLocation({
    code: "loc",
    features: {
      temperature: true,
    },
    metadata: {
      swim_location: "Barton Springs",
      temperature_source_at_swim_location: false,
    },
  });

  renderLocation({
    bootstrap: syntheticBootstrap(location),
    conditions: syntheticConditions({
      code: "loc",
      temperature: {
        timestamp: "2026-05-13T07:30:00-04:00",
        water_temp_f: 68,
        water_temp_c: 20,
        station_name: "Barton Springs",
        freshness: { state: "fresh", age_seconds: 1800 },
      },
    }),
    locationCode: "loc",
  });

  expect(await screen.findByText("68.0°F")).toBeVisible();
  expect(
    screen.queryByText(/Water temperature at Barton Springs may differ/),
  ).toBeNull();
});

test("omits temperature difference caveat for sources marked as local", async () => {
  const location = syntheticLocation({
    code: "loc",
    features: {
      temperature: true,
    },
    metadata: {
      swim_location: "La Jolla Cove",
      temperature_source_at_swim_location: true,
    },
  });

  renderLocation({
    bootstrap: syntheticBootstrap(location),
    conditions: syntheticConditions({
      code: "loc",
      temperature: {
        timestamp: "2026-05-13T07:30:00-07:00",
        water_temp_f: 64,
        water_temp_c: 17.8,
        station_name: "La Jolla, CA",
        freshness: { state: "fresh", age_seconds: 1800 },
      },
    }),
    locationCode: "loc",
  });

  expect(await screen.findByText("64.0°F")).toBeVisible();
  expect(
    screen.queryByText(/Water temperature at La Jolla Cove may differ/),
  ).toBeNull();
});

test("does not label observed current sources as predictions", async () => {
  const location = syntheticLocation({
    code: "riv",
    features: {
      currents: true,
      temperature: true,
    },
  });

  renderLocation({
    bootstrap: syntheticBootstrap(location),
    conditions: syntheticConditions({
      code: "riv",
      current: currentState({ source_type: "observation" }),
      temperature: null,
      tides: null,
    }),
    locationCode: "riv",
  });

  expect(
    await screen.findByRole("heading", { name: "Local Info & Data Sources" }),
  ).toBeVisible();
  expect(screen.getByRole("link", { name: "Current source" })).toBeVisible();
  expect(screen.queryByText(/Predictions are model guidance/)).toBeNull();
});

test("uses tide-only wording in tide detail data note", async () => {
  const location = syntheticLocation({
    code: "tid",
    features: {
      tides: true,
      water_movement_planning: true,
      water_movement_detail: true,
      water_movement_detail_plot_type: "tide",
    },
  });

  renderLocation({
    bootstrap: syntheticBootstrap(location),
    conditions: syntheticConditions({
      code: "tid",
      current: null,
      tides: conditionsPayload.tides,
    }),
    initialEntry: "/tid?detail=open",
    locationCode: "tid",
  });

  expect(
    await screen.findByRole("region", { name: "Water movement data note" }),
  ).toHaveTextContent("Tide predictions are estimates.");
  expect(
    screen.queryByText(/Tide and current predictions are estimates/),
  ).toBeNull();
});

test("renders all configured locations from bootstrap metadata", () => {
  const sdfConditions: components["schemas"]["LocationConditions"] = {
    ...conditionsPayload,
    location: {
      code: "sdf",
      name: "Louisville",
      swim_location: "Community Boathouse",
    },
    temperature: {
      timestamp: "2026-05-13T07:30:00-04:00",
      water_temp_f: 66.7,
      water_temp_c: 19.3,
      station_name: "Ohio River at Water Tower",
      freshness: { state: "fresh", age_seconds: 1800 },
    },
    current: {
      ...(conditionsPayload.current as components["schemas"]["CurrentInfo"]),
      source_type: "observation",
    },
    tides: null,
  };
  const bootstrap: components["schemas"]["AppBootstrapResponse"] = {
    ...bootstrapPayload,
    location_order: ["nyc", "sdf"],
    locations: {
      ...bootstrapPayload.locations,
      sdf: {
        ...bootstrapPayload.locations.nyc,
        metadata: {
          ...bootstrapPayload.locations.nyc.metadata,
          code: "sdf",
          name: "Louisville",
          nav_label: "Louisville, KY",
          swim_location: "Community Boathouse",
          description:
            "An Ohio River swim channel near Louisville's Community Boathouse and Towhead Island.",
          default_temperature_unit: "C",
          features: {
            ...bootstrapPayload.locations.nyc.metadata.features,
            tides: false,
            currents: true,
            water_movement_planning: false,
            water_movement_detail: false,
            water_movement_detail_plot_type: null,
            transit: false,
          },
        },
        integrations: {
          webcam: null,
          transit_routes: [],
          transit_source: null,
        },
      },
    },
  };
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false, staleTime: Number.POSITIVE_INFINITY },
    },
  });
  queryClient.setQueryData(
    ["location-conditions", "nyc", null],
    conditionsPayload,
  );
  queryClient.setQueryData(["location-conditions", "sdf", null], sdfConditions);

  render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <LocationsPage bootstrap={bootstrap} />
      </MemoryRouter>
    </QueryClientProvider>,
  );

  expect(
    screen.getByRole("heading", { name: "All Swim Locations" }),
  ).toBeVisible();
  expect(screen.getByRole("link", { name: /New York, NY/ })).toHaveAttribute(
    "href",
    "/nyc",
  );
  expect(screen.getByRole("link", { name: /Louisville, KY/ })).toHaveAttribute(
    "href",
    "/sdf",
  );
  expect(screen.getAllByText("New York, NY")).toHaveLength(1);
  expect(screen.getByText("Grimaldo's Chair, Brighton Beach")).toBeVisible();
  expect(
    screen.getByText(/A mid-beach swimming spot at NYC's Brighton Beach/),
  ).toBeVisible();
  expect(screen.getAllByText("Louisville, KY")).toHaveLength(1);
  expect(screen.getByText("Community Boathouse")).toBeVisible();
  expect(screen.getByText(/An Ohio River swim channel/)).toBeVisible();
  expect(screen.getByText("61.4°F")).toBeVisible();
  expect(screen.getByText("19.3°C")).toBeVisible();
  expect(screen.getByText(/Data from Coney Island/)).toBeVisible();
  expect(screen.getByText(/Data from Ohio River at Water Tower/)).toBeVisible();
  expect(screen.getByText("Observed flow")).toBeVisible();
  expect(screen.getByText("Current detail")).toBeVisible();
  expect(screen.getAllByText("Transit").length).toBeGreaterThan(0);
});

test("renders optional page sections from synthetic feature capabilities", async () => {
  const location = syntheticLocation({
    code: "cap",
    features: {
      temperature: true,
      tides: true,
      water_movement_planning: true,
      webcam: true,
      transit: true,
      windy: true,
    },
    temperaturePlots: {
      live: true,
      historic: true,
    },
    integrations: {
      webcam: {
        provider: "iframe",
        label: "Synthetic webcam",
        embed_url: "https://example.com/synthetic-webcam",
        script_url: null,
        watch_url: null,
        channel_id: null,
        note: null,
        source: {
          label: "Synthetic webcam source",
          url: "https://example.com/synthetic-webcam",
          description: "Synthetic webcam source.",
        },
        alternative: null,
      },
      transit_routes: [
        {
          label: "T",
          goodservice_route_id: "T",
          goodservice_direction: "south",
          icon_url: null,
        },
      ],
      transit_source: {
        label: "Synthetic transit",
        url: "https://example.com/transit",
        description: "Synthetic transit source.",
      },
      resources: [
        {
          label: "Local beach guide",
          url: "https://example.com/beach-guide",
          description: "Local guidance and flag meanings.",
        },
        {
          label: "Local swim group",
          url: "https://example.com/swim-group",
          description: null,
        },
      ],
      windy: {
        overlay: "wind",
        product: "ecmwf",
        level: "surface",
        zoom: 10,
        metric_wind: "kt",
        metric_temp: "°F",
      },
    },
  });

  renderLocation({
    bootstrap: syntheticBootstrap(location),
    conditions: syntheticConditions({
      code: "cap",
      tides: conditionsPayload.tides,
    }),
    locationCode: "cap",
    transitStatuses: {
      "T:south": {
        status: "Good Service",
        destination: "Test Beach",
      },
    },
  });

  expect(
    await screen.findByRole("heading", { name: "Water Movement" }),
  ).toBeVisible();
  expect(screen.getByRole("button", { name: "Plan" })).toBeVisible();
  expect(screen.getByRole("heading", { name: "Forecast" })).toBeVisible();
  const windyFrame = screen.getByTitle("Windy forecast");
  expect(windyFrame).toBeVisible();
  const windyUrl = new URL(windyFrame.getAttribute("src") ?? "");
  expect(windyUrl.searchParams.get("overlay")).toBe("wind");
  expect(windyUrl.searchParams.get("product")).toBe("ecmwf");
  expect(windyUrl.searchParams.get("zoom")).toBe("10");
  expect(windyUrl.searchParams.get("metricWind")).toBe("kt");
  expect(windyUrl.searchParams.get("metricTemp")).toBe("°F");
  fireEvent.click(screen.getByRole("button", { name: "°C" }));
  await waitFor(() => {
    const updatedWindyUrl = new URL(windyFrame.getAttribute("src") ?? "");
    expect(updatedWindyUrl.searchParams.get("metricTemp")).toBe("°C");
  });
  expect(
    screen.getByRole("heading", { name: "Synthetic webcam" }),
  ).toBeVisible();
  expect(screen.getByTitle("Synthetic webcam")).toHaveAttribute(
    "src",
    "https://example.com/synthetic-webcam",
  );
  expect(
    screen.getByRole("heading", { name: "Temperature Trends" }),
  ).toBeVisible();
  expect(screen.getByRole("button", { name: "12 mo" })).toBeVisible();
  expect(screen.getByRole("heading", { name: "Transit Status" })).toBeVisible();
  expect(screen.getByText("Good Service")).toBeVisible();
  const resourcesAndSources = screen.getByRole("heading", {
    name: "Local Info & Data Sources",
  }).parentElement as HTMLElement;
  const links = within(resourcesAndSources).getAllByRole("link");
  expect(links.slice(0, 4).map((link) => link.textContent)).toEqual([
    "Test Beach",
    "Local beach guide",
    "Local swim group",
    "Temp source",
  ]);
  expect(links[1]).toHaveAttribute("href", "https://example.com/beach-guide");
  expect(links[1]).toHaveAttribute("target", "_blank");
  expect(links[1]).toHaveAttribute("rel", "noopener noreferrer");
  expect(
    within(resourcesAndSources).getByText(/Local guidance and flag meanings/),
  ).toBeVisible();
  expect(
    screen.queryByRole("heading", { name: "Local information" }),
  ).not.toBeInTheDocument();
  expect(
    screen.getByRole("link", { name: "Synthetic webcam source" }),
  ).toHaveAttribute("href", "https://example.com/synthetic-webcam");
  expect(
    screen.getByRole("link", { name: "Synthetic webcam source" }),
  ).toHaveAttribute("target", "_blank");
  expect(
    screen.getByRole("link", { name: "Synthetic transit" }),
  ).toHaveAttribute("href", "https://example.com/transit");
  expect(
    screen.getByRole("link", { name: "Synthetic transit" }),
  ).toHaveAttribute("target", "_blank");
});

test("omits optional page sections when synthetic capabilities are disabled", () => {
  const location = syntheticLocation({
    code: "min",
    features: {
      tides: false,
      currents: false,
      water_movement_planning: false,
      water_movement_detail: false,
      webcam: false,
      transit: false,
      windy: false,
    },
  });

  renderLocation({
    bootstrap: syntheticBootstrap(location),
    conditions: syntheticConditions({ code: "min" }),
    locationCode: "min",
  });

  expect(
    screen.queryByRole("heading", { name: "Water Movement" }),
  ).not.toBeInTheDocument();
  expect(
    screen.queryByRole("heading", { name: "Forecast" }),
  ).not.toBeInTheDocument();
  expect(
    screen.queryByRole("heading", { name: /webcam/i }),
  ).not.toBeInTheDocument();
  expect(
    screen.queryByRole("heading", { name: "Local information" }),
  ).not.toBeInTheDocument();
  expect(
    screen.queryByRole("heading", { name: "Temperature Trends" }),
  ).not.toBeInTheDocument();
  expect(
    screen.queryByRole("heading", { name: "Transit Status" }),
  ).not.toBeInTheDocument();
  expect(
    screen.getByRole("heading", { name: "Local Info & Data Sources" }),
  ).toBeVisible();
});

test("renders only live temperature plot controls when historic plots are disabled", async () => {
  const location = syntheticLocation({
    code: "live",
    features: {
      temperature: true,
    },
    temperaturePlots: {
      live: true,
      historic: false,
    },
  });

  renderLocation({
    bootstrap: syntheticBootstrap(location),
    conditions: syntheticConditions({ code: "live" }),
    locationCode: "live",
  });

  expect(
    await screen.findByRole("heading", { name: "Temperature Trends" }),
  ).toBeVisible();
  expect(screen.queryByRole("button", { name: "Live" })).toBeNull();
  expect(screen.queryByRole("button", { name: "2 mo" })).toBeNull();
  expect(screen.queryByRole("button", { name: "12 mo" })).toBeNull();
  expect(screen.queryByRole("button", { name: "All" })).toBeNull();
  expect(screen.getByText("Loading plot")).toBeVisible();
});

test.each([
  {
    code: "none",
    conditions: syntheticConditions({ code: "none" }),
    features: { tides: false, currents: false },
    planVisible: false,
    sourceBadge: null,
    waterMovementVisible: false,
  },
  {
    code: "tide",
    conditions: syntheticConditions({
      code: "tide",
      tides: conditionsPayload.tides,
    }),
    features: {
      tides: true,
      currents: false,
      water_movement_planning: true,
      water_movement_detail: true,
      water_movement_detail_plot_type: "tide",
    },
    planVisible: true,
    sourceBadge: "Predicted",
    waterMovementVisible: true,
  },
  {
    code: "flow",
    conditions: syntheticConditions({
      code: "flow",
      current: currentState({
        direction: null,
        phase: null,
        strength: null,
        trend: null,
        magnitude: 0.82,
        magnitude_pct: null,
        state_description: null,
        range: null,
        source_type: "observation",
      }),
    }),
    features: {
      tides: false,
      currents: true,
      water_movement_planning: false,
      water_movement_detail: false,
      water_movement_detail_plot_type: null,
    },
    planVisible: false,
    sourceBadge: "Observed",
    waterMovementVisible: true,
  },
] as const)(
  "renders water movement controls from synthetic $code capabilities",
  ({
    code,
    conditions,
    features,
    planVisible,
    sourceBadge,
    waterMovementVisible,
  }) => {
    const location = syntheticLocation({ code, features });

    renderLocation({
      bootstrap: syntheticBootstrap(location),
      conditions,
      initialEntry: `/${code}?planner=open`,
      locationCode: code,
    });

    const heading = screen.queryByRole("heading", { name: "Water Movement" });
    if (waterMovementVisible) {
      expect(heading).toBeVisible();
    } else {
      expect(heading).not.toBeInTheDocument();
    }

    const planButton = screen.queryByRole("button", { name: "Plan" });
    if (planVisible) {
      expect(planButton).toBeVisible();
      expect(
        screen.getByRole("region", { name: "Planner mode" }),
      ).toBeVisible();
    } else {
      expect(planButton).not.toBeInTheDocument();
      expect(
        screen.queryByRole("region", { name: "Planner mode" }),
      ).not.toBeInTheDocument();
    }

    if (sourceBadge) {
      expect(screen.getByText(sourceBadge)).toBeVisible();
    }
  },
);

test("renders not-scheduled transit without an unavailable destination", async () => {
  const bootstrap: components["schemas"]["AppBootstrapResponse"] = {
    ...bootstrapPayload,
    locations: {
      nyc: {
        ...bootstrapPayload.locations.nyc,
        metadata: {
          ...bootstrapPayload.locations.nyc.metadata,
          features: {
            ...bootstrapPayload.locations.nyc.metadata.features,
            transit: true,
          },
        },
        integrations: {
          ...bootstrapPayload.locations.nyc.integrations,
          transit_routes: [
            {
              label: "B",
              goodservice_route_id: "B",
              goodservice_direction: "south",
              icon_url: "/static/B-train.svg",
            },
          ],
          transit_source: null,
        },
      },
    },
  };

  renderLocation({
    bootstrap,
    transitStatuses: {
      "B:south": {
        status: "Not Scheduled",
        destination: "no scheduled service",
      },
    },
  });

  expect(
    await screen.findByRole("heading", { name: "Transit Status" }),
  ).toBeVisible();
  expect(screen.getByText("No scheduled service now")).toBeVisible();
  expect(screen.getByText("Not Scheduled")).toBeVisible();
  expect(screen.queryByText("unavailable")).not.toBeInTheDocument();
});

test("renders a YouTube live webcam from provider-aware integration config", async () => {
  renderLocation({
    bootstrap: {
      ...bootstrapPayload,
      locations: {
        nyc: {
          ...bootstrapPayload.locations.nyc,
          metadata: {
            ...bootstrapPayload.locations.nyc.metadata,
            features: {
              ...bootstrapPayload.locations.nyc.metadata.features,
              webcam: true,
            },
          },
          integrations: {
            ...bootstrapPayload.locations.nyc.integrations,
            webcam: {
              provider: "youtube_live",
              label: "Live webcam",
              embed_url:
                "https://www.youtube.com/embed/live_stream?channel=abc&enablejsapi=1",
              script_url: null,
              watch_url: "https://www.youtube.com/channel/abc/live",
              channel_id: "abc",
              note: "Looking southwest from Brighton 4th Street.",
              source: {
                label: "Webcam",
                url: "https://www.youtube.com/channel/abc/live",
                description: "thanks to the webcam hosts",
              },
              alternative: {
                label: "Alternate camera",
                url: "https://example.com/alt",
                description: "Another useful view.",
              },
            },
          },
        },
      },
    },
  });

  expect(
    await screen.findByRole("heading", { name: "Live webcam" }),
  ).toBeVisible();
  expect(screen.getByTitle("Live webcam")).toHaveAttribute(
    "src",
    "https://www.youtube.com/embed/live_stream?channel=abc&enablejsapi=1",
  );
  expect(screen.getByRole("link", { name: "Webcam" })).toHaveAttribute(
    "href",
    "https://www.youtube.com/channel/abc/live",
  );
  expect(
    screen.getByRole("link", { name: "Alternate camera" }),
  ).toHaveAttribute("href", "https://example.com/alt");
  expect(
    screen.getByText("Looking southwest from Brighton 4th Street."),
  ).toBeVisible();
});

test("renders an iframe webcam provider for non-NYC locations", async () => {
  const bootstrap: components["schemas"]["AppBootstrapResponse"] = {
    ...bootstrapPayload,
    location_order: ["nyc", "chi"],
    locations: {
      ...bootstrapPayload.locations,
      chi: {
        ...bootstrapPayload.locations.nyc,
        metadata: {
          ...bootstrapPayload.locations.nyc.metadata,
          code: "chi",
          name: "Chicago",
          nav_label: "Chicago",
          swim_location: "Ohio Street Beach",
          features: {
            ...bootstrapPayload.locations.nyc.metadata.features,
            currents: false,
            water_movement_detail: false,
            water_movement_detail_plot_type: null,
            webcam: true,
          },
        },
        integrations: {
          webcam: {
            provider: "iframe",
            label: "Live webcam",
            embed_url: "https://example.com/chicago-webcam",
            script_url: null,
            watch_url: null,
            channel_id: null,
            note: "Ohio Street Beach view from Willis Tower.",
            source: {
              label: "Chicago webcam",
              url: "https://example.com/chicago-webcam",
              description: "Live webcam for Ohio Street Beach conditions.",
            },
            alternative: null,
          },
          transit_routes: [],
          transit_source: null,
        },
      },
    },
  };

  renderLocation({ bootstrap, locationCode: "chi" });

  expect(
    await screen.findByRole("heading", { name: "Live webcam" }),
  ).toBeVisible();
  expect(screen.getByTitle("Live webcam")).toHaveAttribute(
    "src",
    "https://example.com/chicago-webcam",
  );
  expect(screen.getByRole("link", { name: "Chicago webcam" })).toHaveAttribute(
    "href",
    "https://example.com/chicago-webcam",
  );
  expect(
    screen.getByText("Ohio Street Beach view from Willis Tower."),
  ).toBeVisible();
});

test("renders a named EarthCam provider as a contained iframe", async () => {
  const bootstrap: components["schemas"]["AppBootstrapResponse"] = {
    ...bootstrapPayload,
    location_order: ["nyc", "sdf"],
    locations: {
      ...bootstrapPayload.locations,
      sdf: {
        ...bootstrapPayload.locations.nyc,
        metadata: {
          ...bootstrapPayload.locations.nyc.metadata,
          code: "sdf",
          name: "Louisville",
          nav_label: "Louisville",
          swim_location: "Community Boathouse",
          features: {
            ...bootstrapPayload.locations.nyc.metadata.features,
            currents: false,
            water_movement_detail: false,
            water_movement_detail_plot_type: null,
            webcam: true,
          },
        },
        integrations: {
          webcam: {
            provider: "earthcam_embed",
            label: "Live webcam",
            embed_url: "https://share.earthcam.net/test.player",
            script_url: null,
            watch_url: "https://www.earthcam.com/test",
            channel_id: null,
            note: "View overlooking Toehead Island swim channel",
            source: {
              label: "EarthCam Ohio River",
              url: "https://www.earthcam.com/test",
              description: "View overlooking Toehead Island swim channel.",
            },
            alternative: null,
          },
          transit_routes: [],
          transit_source: null,
        },
      },
    },
  };

  renderLocation({ bootstrap, locationCode: "sdf" });

  expect(
    await screen.findByRole("heading", { name: "Live webcam" }),
  ).toBeVisible();
  const embedRoot = document.querySelector("[data-earthcam-embed-root]");
  expect(embedRoot).not.toBeNull();
  expect(
    within(embedRoot as HTMLElement).getByTitle("Live webcam"),
  ).toHaveAttribute("src", "https://share.earthcam.net/test.player");
  expect(document.querySelector("script.earthcam-embed")).toBeNull();
  expect(
    screen.getByText("View overlooking Toehead Island swim channel"),
  ).toBeVisible();
  expect(
    screen.getByRole("link", { name: "EarthCam Ohio River" }),
  ).toHaveAttribute("href", "https://www.earthcam.com/test");
});

test("planner mode shifts all time-aware water movement elements", async () => {
  renderLocation({
    initialEntry: "/nyc?planner=open&at=2026-05-13T08:30:00",
  });

  const panel = await screen.findByRole("region", {
    name: "Planner mode",
  });
  const controls = screen.getByRole("region", {
    name: "Water movement controls",
  });
  expect(panel).toBeVisible();
  expect(controls).toHaveClass("sticky");
  expect(within(controls).getByText("Water Movement")).toBeVisible();
  expect(within(controls).getByRole("button", { name: "Now" })).toBeVisible();
  expect(screen.getByText("May 13, 2026, 8:30 AM")).toBeVisible();
  expect(
    screen.getByText(/expect a fast push west toward Coney Island Pier/),
  ).toBeVisible();
  expect(screen.getAllByText(/rising/).length).toBeGreaterThan(0);
  expect(screen.getByText("1.4 kt")).toBeVisible();
  expect(within(panel).getByLabelText("Planner time")).toHaveAttribute(
    "max",
    "1440",
  );
  expect(
    screen.queryByRole("img", { name: /^Tide and current plot/ }),
  ).not.toBeInTheDocument();
  expect(screen.getByText("2.2 ft")).toBeVisible();
  expect(screen.queryByText("1.6 ft")).not.toBeInTheDocument();

  fireEvent.change(within(panel).getByLabelText("Planner time"), {
    target: { value: "120" },
  });
  expect(within(panel).getByText("+2h")).toBeVisible();
});

test("a failed load for a new planner time says so and is not left busy", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response("{}", { status: 503 })),
  );
  const { container } = renderLocation({
    initialEntry: "/nyc?planner=open&at=2026-05-13T08:30:00",
  });
  const panel = screen.getByRole("region", { name: "Planner mode" });

  fireEvent.change(within(panel).getByLabelText("Planner time"), {
    target: { value: "120" },
  });
  // While 09:30 loads, the 08:30 data stays on screen, marked busy.
  expect(container.querySelector('[aria-busy="true"]')).not.toBeNull();
  expect(screen.getByText("2.2 ft")).toBeVisible();

  expect(
    await screen.findByText(
      "Unable to load conditions for the planned time. Please try again later.",
    ),
  ).toBeVisible();
  expect(container.querySelector("[aria-busy]")).toBeNull();
  expect(screen.queryByText("2.2 ft")).not.toBeInTheDocument();
  expect(
    screen.queryByText(
      "Could not refresh latest conditions. Showing last loaded data.",
    ),
  ).toBeNull();
});

test("detail mode shows the current and tide plot independently", async () => {
  renderLocation({
    initialEntry: "/nyc?detail=open&at=2026-05-13T08:30:00",
  });

  expect(screen.queryByRole("region", { name: "Planner mode" })).toBeNull();
  expect(
    screen.getByText(/expect a fast push west toward Coney Island Pier/),
  ).toBeVisible();
  expect(screen.getByText("1.4 kt")).toBeVisible();
  expect(screen.getByText("2.2 ft")).toBeVisible();
  expect(screen.queryByText("1.6 ft")).not.toBeInTheDocument();
  const shiftedPlot = screen.getByRole("img", {
    name: "Current and tide detail chart for May 13, 2026, 8:30 AM",
  });
  expect(shiftedPlot).toHaveAttribute(
    "src",
    "/api/nyc/plots/current_tide?at=2026-05-13T08%3A30%3A00",
  );
  expect(
    screen.getByRole("heading", {
      name: "Grimaldo's Chair current guidance",
    }),
  ).toBeVisible();
  expect(screen.getByText(/Start east toward Manhattan Beach/)).toBeVisible();
  expect(screen.getByText("Flood current")).toBeVisible();
  expect(
    screen.getByText("Water usually pushes east toward Manhattan Beach."),
  ).toBeVisible();
  expect(screen.getByText("Ebb current")).toBeVisible();
  expect(
    screen.getByText("Water usually pushes west toward Coney Island Pier."),
  ).toBeVisible();
  expect(
    screen.getByText(/describe current movement, not a required swim route/),
  ).toBeVisible();
  expect(
    screen.getByText(
      /Farther west toward the Aquarium and Coney Island Pier, the current can behave differently and may switch direction/,
    ),
  ).toBeVisible();
  expect(
    screen.getByRole("link", { name: "CIBBOWS Essentials" }),
  ).toHaveAttribute("href", "https://example.com");
  expect(
    screen.getByRole("link", { name: "CIBBOWS Essentials" }),
  ).toHaveAttribute("target", "_blank");
  expect(
    screen.getByRole("img", {
      name: "Coney Island ebbing current map at 55% strength",
    }),
  ).toHaveAttribute("src", "/static/plots/nyc/current_chart_ebbing_55.png");
  expect(
    screen.getByRole("img", {
      name: "Historic New York Harbor chart: 3 Hours after Low Water at New York",
    }),
  ).toHaveAttribute("src", "/static/tidecharts/low+3.png");
});

test("detail mode is enabled by capability for non-NYC prediction-current locations", () => {
  const location = syntheticLocation({
    code: "sfo",
    features: {
      tides: true,
      currents: true,
      water_movement_planning: true,
      water_movement_detail: true,
      water_movement_detail_plot_type: "current_tide",
    },
  });

  renderLocation({
    bootstrap: syntheticBootstrap(location),
    initialEntry: "/sfo?detail=open&at=2026-05-13T08:30:00",
    locationCode: "sfo",
  });

  expect(screen.getByRole("button", { name: "Details" })).toBeVisible();
  expect(
    screen.getByRole("img", {
      name: "Current and tide detail chart for May 13, 2026, 8:30 AM",
    }),
  ).toHaveAttribute(
    "src",
    "/api/sfo/plots/current_tide?at=2026-05-13T08%3A30%3A00",
  );
  expect(
    screen.queryByRole("heading", {
      name: "Grimaldo's Chair current guidance",
    }),
  ).not.toBeInTheDocument();
});

test("detail mode supports tide-only locations", () => {
  const location = syntheticLocation({
    code: "tde",
    features: {
      tides: true,
      currents: false,
      water_movement_planning: true,
      water_movement_detail: true,
      water_movement_detail_plot_type: "tide",
    },
  });

  renderLocation({
    bootstrap: syntheticBootstrap(location),
    conditions: syntheticConditions({
      code: "tde",
      current: null,
      tides: conditionsPayload.tides,
    }),
    initialEntry: "/tde?detail=open&at=2026-05-13T08:30:00",
    locationCode: "tde",
  });

  expect(screen.getByRole("button", { name: "Tide details" })).toBeVisible();
  expect(screen.getByText("Tide detail chart")).toBeVisible();
  expect(
    screen.getByRole("img", {
      name: "Tide detail chart for May 13, 2026, 8:30 AM",
    }),
  ).toHaveAttribute("src", "/api/tde/plots/tide?at=2026-05-13T08%3A30%3A00");
  expect(screen.getByText("2.2 ft")).toBeVisible();
  expect(screen.queryByText("1.4 kt")).not.toBeInTheDocument();
  expect(
    screen.queryByRole("heading", {
      name: "Grimaldo's Chair current guidance",
    }),
  ).not.toBeInTheDocument();
});

test("detail mode uses tide-only plot when currents are observation-only", () => {
  const location = syntheticLocation({
    code: "obs",
    features: {
      tides: true,
      currents: true,
      water_movement_planning: true,
      water_movement_detail: true,
      water_movement_detail_plot_type: "tide",
    },
  });

  renderLocation({
    bootstrap: syntheticBootstrap(location),
    initialEntry: "/obs?detail=open&at=2026-05-13T08:30:00",
    locationCode: "obs",
  });

  expect(screen.getByRole("button", { name: "Tide details" })).toBeVisible();
  expect(
    screen.getByRole("img", {
      name: "Tide detail chart for May 13, 2026, 8:30 AM",
    }),
  ).toHaveAttribute("src", "/api/obs/plots/tide?at=2026-05-13T08%3A30%3A00");
  expect(screen.queryByText("1.4 kt")).not.toBeInTheDocument();
});

test("NYC local map and harbor chart derive from selected time state", () => {
  const floodConditions: components["schemas"]["LocationConditions"] = {
    ...shiftedConditionsPayload,
    current: currentState({
      timestamp: "2026-05-13T09:30:00",
      direction: "flooding",
      phase: "flood",
      magnitude: 1.7,
      magnitude_pct: 0.91,
      trend: "building",
    }),
    tides: {
      past: [
        {
          time: "2026-05-13T06:00:00-04:00",
          type: "high",
          prediction: 4.8,
        },
      ],
      next: shiftedConditionsPayload.tides?.next ?? [],
      state: shiftedConditionsPayload.tides?.state ?? null,
    },
  };

  renderLocationWithConditions({
    conditions: floodConditions,
    initialEntry: "/nyc?detail=open&at=2026-05-13T09:30:00",
  });

  expect(
    screen.getByRole("img", {
      name: "Coney Island flooding current map at 100% strength",
    }),
  ).toHaveAttribute("src", "/static/plots/nyc/current_chart_flooding_100.png");
  expect(
    screen.getByRole("img", {
      name: "Historic New York Harbor chart: 4 Hours after High Water at New York",
    }),
  ).toHaveAttribute("src", "/static/tidecharts/high+4.png");
});

test("at shifts water movement without opening planner or detail panels", async () => {
  renderLocation({
    initialEntry: "/nyc?at=2026-05-13T08:30:00",
  });

  expect(screen.queryByRole("region", { name: "Planner mode" })).toBeNull();
  expect(
    screen.queryByRole("img", { name: /^Tide and current plot/ }),
  ).not.toBeInTheDocument();
  expect(
    screen.getByText(/expect a fast push west toward Coney Island Pier/),
  ).toBeVisible();
  expect(screen.getByText("1.4 kt")).toBeVisible();
  expect(screen.getByText("2.2 ft")).toBeVisible();
  expect(screen.queryByText("1.6 ft")).not.toBeInTheDocument();
  expect(screen.getByText("May 13, 2026, 8:30 AM")).toBeVisible();

  fireEvent.click(
    within(
      screen.getByRole("region", { name: "Water movement controls" }),
    ).getByRole("button", { name: "Now" }),
  );
  await waitFor(() => {
    expect(screen.getByText("1.6 ft")).toBeVisible();
  });
  expect(screen.queryByText("2.2 ft")).not.toBeInTheDocument();
  expect(screen.queryByText("May 13, 2026, 8:30 AM")).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Now" })).toBeNull();
  expect(screen.queryByRole("region", { name: "Planner mode" })).toBeNull();
});

test("omits water movement for locations without tide or current data", () => {
  const bootstrap: components["schemas"]["AppBootstrapResponse"] = {
    ...bootstrapPayload,
    location_order: ["nyc", "chi"],
    locations: {
      ...bootstrapPayload.locations,
      chi: {
        ...bootstrapPayload.locations.nyc,
        metadata: {
          ...bootstrapPayload.locations.nyc.metadata,
          code: "chi",
          name: "Chicago",
          nav_label: "Chicago",
          features: {
            ...bootstrapPayload.locations.nyc.metadata.features,
            currents: false,
            tides: false,
            water_movement_planning: false,
            water_movement_detail: false,
            water_movement_detail_plot_type: null,
          },
        },
      },
    },
  };

  renderLocation({
    bootstrap,
    initialEntry: "/chi?planner=open&at=2026-05-13T08:30:00",
    locationCode: "chi",
  });

  expect(
    screen.queryByRole("heading", { name: "Water Movement" }),
  ).not.toBeInTheDocument();
  expect(
    screen.queryByRole("region", { name: "Planner mode" }),
  ).not.toBeInTheDocument();
});

test("supports planner and detail mode for tide-only locations", () => {
  const tideOnlyConditions: components["schemas"]["LocationConditions"] = {
    ...conditionsPayload,
    current: null,
  };
  const shiftedTideOnlyConditions: components["schemas"]["LocationConditions"] =
    {
      ...shiftedConditionsPayload,
      current: null,
    };
  const bootstrap: components["schemas"]["AppBootstrapResponse"] = {
    ...bootstrapPayload,
    location_order: ["nyc", "sfo"],
    locations: {
      ...bootstrapPayload.locations,
      sfo: {
        ...bootstrapPayload.locations.nyc,
        metadata: {
          ...bootstrapPayload.locations.nyc.metadata,
          code: "sfo",
          name: "San Francisco",
          nav_label: "San Francisco",
          swim_location: "Aquatic Park",
          features: {
            ...bootstrapPayload.locations.nyc.metadata.features,
            currents: false,
            tides: true,
            water_movement_detail: true,
            water_movement_detail_plot_type: "tide",
          },
        },
      },
    },
  };

  renderLocation({
    bootstrap,
    conditions: tideOnlyConditions,
    initialEntry: "/sfo?planner=open&detail=open&at=2026-05-13T08:30:00",
    locationCode: "sfo",
    shiftedConditions: shiftedTideOnlyConditions,
  });

  expect(screen.getByRole("heading", { name: "Water Movement" })).toBeVisible();
  expect(
    screen.getByText("The tide is rising toward high tide."),
  ).toBeVisible();
  expect(screen.getByRole("button", { name: "Plan" })).toBeVisible();
  expect(screen.getByRole("button", { name: "Tide details" })).toBeVisible();
  expect(screen.getByRole("region", { name: "Planner mode" })).toBeVisible();
  expect(screen.getByText("2.2 ft")).toBeVisible();
  expect(screen.queryByText("1.6 ft")).not.toBeInTheDocument();
  expect(
    screen.getByRole("img", {
      name: "Tide detail chart for May 13, 2026, 8:30 AM",
    }),
  ).toHaveAttribute("src", "/api/sfo/plots/tide?at=2026-05-13T08%3A30%3A00");
});

test("renders observed flow without tidal water movement for river-current locations", () => {
  const sdfConditions: components["schemas"]["LocationConditions"] = {
    ...conditionsPayload,
    current: {
      timestamp: "2026-05-13T07:30:00-04:00",
      direction: null,
      phase: null,
      strength: null,
      trend: null,
      magnitude: 0.82,
      magnitude_pct: null,
      state_description: null,
      range: null,
      source_type: "observation",
    },
    tides: null,
  };
  const bootstrap: components["schemas"]["AppBootstrapResponse"] = {
    ...bootstrapPayload,
    location_order: ["nyc", "sdf"],
    locations: {
      ...bootstrapPayload.locations,
      sdf: {
        ...bootstrapPayload.locations.nyc,
        metadata: {
          ...bootstrapPayload.locations.nyc.metadata,
          code: "sdf",
          name: "Louisville",
          nav_label: "Louisville",
          swim_location: "Community Boathouse",
          features: {
            ...bootstrapPayload.locations.nyc.metadata.features,
            currents: true,
            tides: false,
            water_movement_planning: false,
            water_movement_detail: false,
            water_movement_detail_plot_type: null,
          },
        },
      },
    },
  };

  renderLocation({
    bootstrap,
    conditions: sdfConditions,
    initialEntry: "/sdf?planner=open",
    locationCode: "sdf",
  });

  expect(screen.getByRole("heading", { name: "Water Movement" })).toBeVisible();
  expect(screen.queryByRole("button", { name: "Plan" })).toBeNull();
  expect(screen.queryByRole("button", { name: "Details" })).toBeNull();
  expect(screen.getByText("Observed")).toBeVisible();
  expect(screen.getByText("0.8 kt")).toBeVisible();
  expect(screen.queryByText(/not a tide prediction/)).toBeNull();
});

test("renders unavailable condition states on first-load failure", () => {
  render(
    <MemoryRouter>
      <ConditionsSummary
        location={bootstrapPayload.locations.nyc}
        onSetTemperatureUnit={() => {}}
        temperatureUnit="F"
        view={{ kind: "failed" }}
      />
    </MemoryRouter>,
  );

  expect(screen.getAllByText("Unavailable").length).toBeGreaterThan(0);
  expect(
    screen.getByText("Current water temperature is unavailable."),
  ).toBeVisible();
  expect(
    screen.getByText("Water movement is unavailable right now."),
  ).toBeVisible();
});

test("keeps water movement summary when tide state is unavailable", () => {
  render(
    <MemoryRouter>
      <ConditionsSummary
        location={bootstrapPayload.locations.nyc}
        onSetTemperatureUnit={() => {}}
        temperatureUnit="F"
        view={readyView({
          ...conditionsPayload,
          tides: {
            past: conditionsPayload.tides?.past ?? [],
            next: conditionsPayload.tides?.next ?? [],
            state: null,
          },
        })}
      />
    </MemoryRouter>,
  );

  expect(screen.queryByText("TIDE")).not.toBeInTheDocument();
  expect(
    screen.getByText(
      "Right now, the water is going out fast and getting stronger.",
    ),
  ).toBeVisible();
  expect(screen.queryByText("Last tide")).not.toBeInTheDocument();
  expect(screen.queryByText("Next tide")).not.toBeInTheDocument();
});

test("describes easing currents near low tide in swimmer language", () => {
  renderConditions({
    tides: {
      past: conditionsPayload.tides?.past ?? [],
      next: conditionsPayload.tides?.next ?? [],
      state: tideState("falling", 0.1),
    },
    current: currentState({
      strength: "strong",
      trend: "easing",
    }),
  });

  expect(
    screen.getByText(
      "Near low tide, the water is going out fast, but starting to ease.",
    ),
  ).toBeVisible();
});

test.each([
  {
    name: "middle of rising tide with ebb building",
    tides: tideState("rising", 0.35),
    current: currentState({
      direction: "ebbing",
      phase: "ebb",
      strength: "moderate",
      magnitude: 0.8,
      trend: "building",
    }),
    expected:
      "The tide is rising, and the water is going out steadily and getting stronger.",
  },
  {
    name: "middle of falling tide with gentle flood holding steady",
    tides: tideState("falling", 0.55),
    current: currentState({
      direction: "flooding",
      phase: "flood",
      strength: "light",
      magnitude: 0.25,
      trend: "steady",
    }),
    expected:
      "The tide is falling, and the water is coming in gently and holding steady.",
  },
  {
    name: "near high tide with strong flood building",
    tides: tideState("rising", 0.9),
    current: currentState({
      direction: "flooding",
      phase: "flood",
      strength: "strong",
      magnitude: 1.1,
      trend: "building",
    }),
    expected:
      "Near high tide, the water is coming in fast and getting stronger.",
  },
  {
    name: "near low tide with strong ebb easing",
    tides: tideState("falling", 0.1),
    current: currentState({
      direction: "ebbing",
      phase: "ebb",
      strength: "strong",
      magnitude: 1.1,
      trend: "easing",
    }),
    expected:
      "Near low tide, the water is going out fast, but starting to ease.",
  },
  {
    name: "at low tide with slack",
    tides: tideState("falling", 0.02),
    current: currentState({
      direction: null,
      phase: "slack",
      strength: null,
      trend: null,
      magnitude: 0,
      magnitude_pct: 0,
    }),
    expected: "It's at low tide and calm.",
  },
  {
    name: "at high tide with gentle absolute current",
    tides: tideState("rising", 0.99),
    current: currentState({
      direction: "flooding",
      phase: "flood",
      strength: "strong",
      magnitude: 0.35,
      trend: "building",
    }),
    expected:
      "At high tide, the water is coming in gently and getting stronger.",
  },
  {
    name: "moderate relative current but fast absolute current",
    tides: tideState("falling", 0.45),
    current: currentState({
      direction: "ebbing",
      phase: "ebb",
      strength: "moderate",
      magnitude: 1.2,
      trend: "steady",
    }),
    expected:
      "The tide is falling, and the water is going out fast and holding steady.",
  },
  {
    name: "near low tide and slack",
    tides: tideState("falling", 0.1),
    current: currentState({
      direction: null,
      phase: "slack",
      strength: null,
      trend: null,
      magnitude_pct: 0,
    }),
    expected: "It's near low tide and calm.",
  },
  {
    name: "slack before flood without tide position",
    tides: tideState("rising", 0.45),
    current: currentState({
      direction: "flooding",
      phase: "slack_before_flood",
      strength: null,
      trend: null,
      magnitude_pct: 0,
    }),
    expected: "It's calm before the water starts coming in.",
  },
  {
    name: "slack before ebb without tide position",
    tides: tideState("falling", 0.45),
    current: currentState({
      direction: "ebbing",
      phase: "slack_before_ebb",
      strength: null,
      trend: null,
      magnitude_pct: 0,
    }),
    expected: "It's calm before the water starts going out.",
  },
])("describes water movement for $name", ({ tides, current, expected }) => {
  renderConditions({
    tides: {
      past: conditionsPayload.tides?.past ?? [],
      next: conditionsPayload.tides?.next ?? [],
      state: tides,
    },
    current,
  });

  expect(screen.getByText(expected)).toBeVisible();
});

test("describes tide-only water movement when currents are unavailable", () => {
  renderConditions({
    tides: {
      past: conditionsPayload.tides?.past ?? [],
      next: conditionsPayload.tides?.next ?? [],
      state: tideState("falling", 0.96),
    },
    current: null,
  });

  expect(
    screen.getByText("It's at high tide, and the tide is falling."),
  ).toBeVisible();
});

test("describes mid-cycle tide-only water movement with target tide", () => {
  renderConditions({
    tides: {
      past: conditionsPayload.tides?.past ?? [],
      next: conditionsPayload.tides?.next ?? [],
      state: tideState("rising", 0.5),
    },
    current: null,
  });

  expect(
    screen.getByText("The tide is rising toward high tide."),
  ).toBeVisible();
});

test("shows a stale temperature reading's age beside the value", () => {
  renderConditions({
    temperature: {
      ...(conditionsPayload.temperature as components["schemas"]["TemperatureInfo"]),
      freshness: { state: "stale", age_seconds: 3 * 3600 + 20 * 60 },
    },
  });

  expect(screen.getByText("The water is currently")).toBeVisible();
  expect(screen.getByText("61.4°F")).toBeVisible();
  expect(screen.getByText(/Last reading/)).toBeVisible();
  expect(screen.getByText("3 hours ago")).toBeVisible();
  expect(screen.getByText(/as of/)).toBeVisible();
});

test("stops presenting an old temperature reading as the current condition", () => {
  renderConditions({
    temperature: {
      ...(conditionsPayload.temperature as components["schemas"]["TemperatureInfo"]),
      freshness: { state: "old", age_seconds: 2 * 86400 + 3600 },
    },
  });

  expect(screen.queryByText("The water is currently")).toBeNull();
  expect(screen.getByText("The last reading was")).toBeVisible();
  expect(screen.getByText("61.4°F")).toBeVisible();
  expect(screen.getByText("2 days ago")).toBeVisible();
  expect(screen.getByText(/No newer reading is available/)).toBeVisible();
  expect(screen.getByText(/as of/)).toBeVisible();
});

test("says when there is no prediction for the requested time", () => {
  renderConditions({ tides: null, current: null });

  expect(
    screen.getByText("There's no tide or current prediction for this time."),
  ).toBeVisible();
  expect(
    screen.queryByText("Water movement is unavailable right now."),
  ).toBeNull();
});

function riverCurrentBootstrap(): components["schemas"]["AppBootstrapResponse"] {
  return {
    ...bootstrapPayload,
    location_order: ["nyc", "sdf"],
    locations: {
      ...bootstrapPayload.locations,
      sdf: {
        ...bootstrapPayload.locations.nyc,
        metadata: {
          ...bootstrapPayload.locations.nyc.metadata,
          code: "sdf",
          name: "Louisville",
          nav_label: "Louisville",
          swim_location: "Community Boathouse",
          features: {
            ...bootstrapPayload.locations.nyc.metadata.features,
            currents: true,
            tides: false,
            water_movement_planning: false,
            water_movement_detail: false,
            water_movement_detail_plot_type: null,
          },
        },
      },
    },
  };
}

function observedFlow(
  freshness: components["schemas"]["Freshness"],
): components["schemas"]["LocationConditions"] {
  return {
    ...conditionsPayload,
    current: {
      timestamp: "2026-05-13T07:30:00-04:00",
      direction: null,
      phase: null,
      strength: null,
      trend: null,
      magnitude: 0.82,
      magnitude_pct: null,
      state_description: null,
      range: null,
      source_type: "observation",
      freshness,
    },
    tides: null,
  };
}

test("shows a stale observed flow's age", () => {
  renderLocation({
    bootstrap: riverCurrentBootstrap(),
    conditions: observedFlow({ state: "stale", age_seconds: 5 * 3600 }),
    initialEntry: "/sdf",
    locationCode: "sdf",
  });

  expect(screen.getByText("The river current is currently")).toBeVisible();
  expect(screen.getByText("0.8 kt")).toBeVisible();
  expect(screen.getByText(/Last reading/)).toBeVisible();
  expect(screen.getByText("5 hours ago")).toBeVisible();
});

test("stops presenting an old observed flow as the current condition", () => {
  renderLocation({
    bootstrap: riverCurrentBootstrap(),
    conditions: observedFlow({ state: "old", age_seconds: 3 * 86400 }),
    initialEntry: "/sdf",
    locationCode: "sdf",
  });

  expect(screen.queryByText("The river current is currently")).toBeNull();
  expect(screen.getByText("The last observed river current was")).toBeVisible();
  expect(screen.getByText("0.8 kt")).toBeVisible();
  expect(screen.getByText("3 days ago")).toBeVisible();
  expect(screen.getByText(/No newer reading is available/)).toBeVisible();
});

test("closing the planner returns to current conditions", async () => {
  renderLocation({
    initialEntry: "/nyc?planner=open&at=2026-05-13T08:30:00",
  });
  expect(screen.getByText("2.2 ft")).toBeVisible();

  fireEvent.click(screen.getByRole("button", { name: "Plan" }));

  await waitFor(() => {
    expect(screen.getByText("1.6 ft")).toBeVisible();
  });
  expect(screen.queryByRole("region", { name: "Planner mode" })).toBeNull();
  expect(screen.queryByText("May 13, 2026, 8:30 AM")).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Now" })).toBeNull();
});

test("an at just past the slider range stays planned with the slider at its end stop", () => {
  // 11:45 in New York: the 08:30 fixture is 3h 15m back, beyond the slider's
  // 3h minimum.
  vi.setSystemTime(new Date("2026-05-13T15:45:00Z"));
  renderLocation({
    initialEntry: "/nyc?planner=open&detail=open&at=2026-05-13T08:30:00",
  });

  // The request, label, and detail plot all use the at itself.
  expect(screen.getByText("2.2 ft")).toBeVisible();
  expect(screen.queryByText("1.6 ft")).not.toBeInTheDocument();
  expect(screen.getByText("May 13, 2026, 8:30 AM")).toBeVisible();
  expect(
    screen.getByRole("img", {
      name: "Current and tide detail chart for May 13, 2026, 8:30 AM",
    }),
  ).toHaveAttribute(
    "src",
    "/api/nyc/plots/current_tide?at=2026-05-13T08%3A30%3A00",
  );
  // The slider sits at its minimum; the text describes the true offset.
  const panel = screen.getByRole("region", { name: "Planner mode" });
  expect(within(panel).getByLabelText("Planner time")).toHaveValue("-180");
  expect(within(panel).getByText("-3h 15m")).toBeVisible();
});

test("the planner offset follows the clock across re-renders", async () => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false, staleTime: Number.POSITIVE_INFINITY },
    },
  });
  const key = ["location-conditions", "nyc", "2026-05-13T08:30:00"];
  queryClient.setQueryData(key, shiftedConditionsPayload);
  render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter
        initialEntries={["/nyc?planner=open&at=2026-05-13T08:30:00"]}
      >
        <LocationPage bootstrap={bootstrapPayload} locationCode="nyc" />
      </MemoryRouter>
    </QueryClientProvider>,
  );
  const panel = screen.getByRole("region", { name: "Planner mode" });
  // 07:30 in New York: the 08:30 fixture is an hour ahead.
  expect(within(panel).getByText("+1h")).toBeVisible();

  // Half an hour later a refetch brings new data and re-renders the page
  // with the same URL.
  vi.setSystemTime(new Date("2026-05-13T12:00:00Z"));
  act(() => {
    queryClient.setQueryData(key, {
      ...shiftedConditionsPayload,
      current: {
        ...(shiftedConditionsPayload.current as components["schemas"]["CurrentInfo"]),
        magnitude: 1.5,
      },
    });
  });

  await waitFor(() => {
    expect(within(panel).getByText("+30m")).toBeVisible();
  });
  expect(within(panel).getByLabelText("Planner time")).toHaveValue("30");
});

test("an unparsable at shows current conditions with the slider at now", () => {
  renderLocation({
    initialEntry: "/nyc?planner=open&at=tomorrow",
  });

  expect(screen.getByText("1.6 ft")).toBeVisible();
  expect(screen.queryByText("Planned for")).toBeNull();
  expect(screen.getByLabelText("Planner time")).toHaveValue("0");
});

test("detail is not offered without a detail plot", () => {
  const location = syntheticLocation({
    code: "dtl",
    features: {
      tides: true,
      currents: true,
      water_movement_planning: false,
      water_movement_detail: true,
      water_movement_detail_plot_type: null,
    },
  });

  renderLocation({
    bootstrap: syntheticBootstrap(location),
    initialEntry: "/dtl?detail=open",
    locationCode: "dtl",
  });

  expect(screen.queryByRole("button", { name: /details/i })).toBeNull();
  expect(
    screen.queryByRole("region", { name: /detail chart/ }),
  ).not.toBeInTheDocument();
});

test("conditions that failed to refresh still report absent predictions as absent", () => {
  render(
    <MemoryRouter>
      <ConditionsSummary
        location={bootstrapPayload.locations.nyc}
        onSetTemperatureUnit={() => {}}
        temperatureUnit="F"
        view={readyView(
          { ...conditionsPayload, tides: null, current: null },
          { refreshError: true },
        )}
      />
    </MemoryRouter>,
  );

  expect(
    screen.getByText("There's no tide or current prediction for this time."),
  ).toBeVisible();
  expect(screen.getByText("61.4°F")).toBeVisible();
});

test("the embed keeps last data on a refresh error and says predictions are absent", async () => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false, staleTime: Number.POSITIVE_INFINITY },
    },
  });
  queryClient.setQueryData(["app-bootstrap"], bootstrapPayload);
  queryClient.setQueryData(["location-conditions", "nyc", null], {
    ...conditionsPayload,
    tides: null,
    current: null,
  });
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response("{}", { status: 503 })),
  );
  render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/nyc/embed"]}>
        <Routes>
          <Route path=":locationCode/embed" element={<EmbedPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );

  await act(() =>
    queryClient.refetchQueries({ queryKey: ["location-conditions"] }),
  );

  expect(
    await screen.findByText(
      "Could not refresh latest conditions. Showing last loaded data.",
    ),
  ).toBeInTheDocument();
  expect(screen.getByText("No tide prediction for this time.")).toBeVisible();
  expect(
    screen.getByText("No current prediction for this time."),
  ).toBeVisible();
  expect(screen.getByText("61.4°F")).toBeVisible();
});

test("the embed shows and saves the temperature unit preference", () => {
  window.localStorage.setItem(
    "shallweswim.appPreferences",
    JSON.stringify({ version: 1, temperatureUnit: "C" }),
  );
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false, staleTime: Number.POSITIVE_INFINITY },
    },
  });
  queryClient.setQueryData(["app-bootstrap"], bootstrapPayload);
  queryClient.setQueryData(
    ["location-conditions", "nyc", null],
    conditionsPayload,
  );
  render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/nyc/embed"]}>
        <Routes>
          <Route path=":locationCode/embed" element={<EmbedPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );

  expect(screen.getByText("16.3°C")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "°F" }));
  expect(screen.getByText("61.4°F")).toBeVisible();
  expect(
    JSON.parse(
      window.localStorage.getItem("shallweswim.appPreferences") ?? "{}",
    ),
  ).toMatchObject({ temperatureUnit: "F" });
});

test("navigating between locations does not show the previous location's conditions", () => {
  const sfo = syntheticLocation({
    code: "sfo",
    features: { temperature: true, tides: true, currents: true },
  });
  const bootstrap = {
    ...bootstrapPayload,
    location_order: ["nyc", "sfo"],
    locations: { ...bootstrapPayload.locations, sfo },
  };
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false, staleTime: Number.POSITIVE_INFINITY },
    },
  });
  queryClient.setQueryData(["app-bootstrap"], bootstrap);
  queryClient.setQueryData(
    ["location-conditions", "nyc", null],
    conditionsPayload,
  );
  // sfo's conditions never arrive.
  vi.stubGlobal(
    "fetch",
    vi.fn(() => new Promise<Response>(() => {})),
  );
  render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/nyc"]}>
        <Routes>
          <Route path=":locationCode" element={<LocationRoute />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
  expect(screen.getByText("61.4°F")).toBeVisible();

  fireEvent.click(screen.getByRole("link", { name: "sfo" }));

  expect(screen.getByText("Test SFO")).toBeVisible();
  expect(screen.queryByText("61.4°F")).toBeNull();
  expect(screen.getByText("Loading the latest station reading.")).toBeVisible();
});

test("an offline bootstrap fetch reads as loading, never location not found", async () => {
  onlineManager.setOnline(false);
  const fetchMock = vi.fn();
  vi.stubGlobal("fetch", fetchMock);
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <LocationPlaceholderPage locationCode="nyc" />
        <LocationsRoutePage />
      </MemoryRouter>
    </QueryClientProvider>,
  );

  await waitFor(() =>
    expect(queryClient.getQueryState(["app-bootstrap"])?.fetchStatus).toBe(
      "paused",
    ),
  );
  expect(screen.getByText("Loading app shell")).toBeVisible();
  expect(screen.getByText("Loading locations")).toBeVisible();
  expect(screen.queryByText("Location not found")).toBeNull();
  expect(screen.queryByText("Locations unavailable")).toBeNull();
  expect(fetchMock).not.toHaveBeenCalled();
});

describe("planner chart", () => {
  const preloads: Array<{
    onerror: (() => void) | null;
    onload: (() => void) | null;
    src: string;
  }> = [];

  beforeEach(() => {
    preloads.length = 0;
    vi.stubGlobal(
      "Image",
      class {
        onerror: (() => void) | null = null;
        onload: (() => void) | null = null;
        #src = "";
        get src() {
          return this.#src;
        }
        set src(value: string) {
          this.#src = value;
          preloads.push(this);
        }
      },
    );
  });

  test("a failed first image shows an unavailable state", () => {
    render(<PlannerPlotImage alt="Chart for 8:00 AM" src="/plot?at=8" />);

    fireEvent.error(screen.getByRole("img", { name: "Chart for 8:00 AM" }));

    expect(screen.queryByRole("img")).toBeNull();
    expect(
      screen.getByText("Chart for 8:00 AM is unavailable right now."),
    ).toBeVisible();
  });

  test("a failed preload replaces the old chart with an unavailable state for the new time", () => {
    const view = render(
      <PlannerPlotImage alt="Chart for 8:00 AM" src="/plot?at=8" />,
    );
    view.rerender(
      <PlannerPlotImage alt="Chart for 9:00 AM" src="/plot?at=9" />,
    );

    expect(
      screen.getByRole("img", { name: "Chart for 8:00 AM" }),
    ).toBeVisible();
    expect(screen.getByText("Updating")).toBeVisible();
    const preload = preloads.find((image) => image.src === "/plot?at=9");
    expect(preload).toBeDefined();

    act(() => preload?.onerror?.());

    expect(screen.queryByRole("img")).toBeNull();
    expect(
      screen.getByText("Chart for 9:00 AM is unavailable right now."),
    ).toBeVisible();
  });

  test("a loaded preload replaces the old chart", () => {
    const view = render(
      <PlannerPlotImage alt="Chart for 8:00 AM" src="/plot?at=8" />,
    );
    view.rerender(
      <PlannerPlotImage alt="Chart for 9:00 AM" src="/plot?at=9" />,
    );

    act(() => preloads.find((image) => image.src === "/plot?at=9")?.onload?.());

    expect(
      screen.getByRole("img", { name: "Chart for 9:00 AM" }),
    ).toHaveAttribute("src", "/plot?at=9");
    expect(screen.queryByText("Updating")).toBeNull();
  });
});

test("a stored location key that names an inherited property is ignored", async () => {
  window.localStorage.setItem(
    "shallweswim.appPreferences",
    JSON.stringify({ version: 1, lastLocationCode: "constructor" }),
  );
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false, staleTime: Number.POSITIVE_INFINITY },
    },
  });
  queryClient.setQueryData(["app-bootstrap"], bootstrapPayload);
  queryClient.setQueryData(
    ["location-conditions", "nyc", null],
    conditionsPayload,
  );
  render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/"]}>
        <Routes>
          <Route path="/" element={<DefaultLocationPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );

  await waitFor(() =>
    expect(document.title).toBe(
      locationPageTitle("Grimaldo's Chair, Brighton Beach"),
    ),
  );
});
