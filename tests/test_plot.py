"""Tests for plotting validation helpers."""

import datetime
import io
import logging
import warnings

import numpy as np
import pandas as pd
import pytest
import pytz
from freezegun import freeze_time
from matplotlib.figure import Figure

from shallweswim import config as config_lib
from shallweswim import plot, plot_eligibility, types, util


def test_save_fig_rejects_non_static_paths() -> None:
    fig = Figure()

    with pytest.raises(ValueError, match="Plot path must start with 'static/'"):
        plot.save_fig(fig, "tmp/plot.svg")


def test_generate_live_temp_plot_requires_two_rows() -> None:
    live_temps = pd.DataFrame(
        {"water_temp": [55.0]},
        index=pd.DatetimeIndex([datetime.datetime(2025, 4, 22, 10, 0, 0)]),
    )

    with pytest.raises(ValueError, match="Insufficient temperature data"):
        plot.generate_live_temp_plot(live_temps, "tst", None)


def test_generate_historic_temp_plots_requires_ten_rows() -> None:
    hist_temps = pd.DataFrame(
        {"water_temp": [55.0]},
        index=pd.DatetimeIndex([datetime.datetime(2025, 4, 22, 10, 0, 0)]),
    )

    with pytest.raises(ValueError, match="Insufficient historical temperature data"):
        plot.generate_historic_temp_plots(hist_temps, "tst", None)


def test_historic_yearly_plot_breaks_long_missing_temperature_gaps() -> None:
    early_index = pd.date_range("2025-01-01", periods=48, freq="h")
    late_index = pd.date_range("2025-04-01", periods=48, freq="h")
    hist_temps = pd.DataFrame(
        {"water_temp": [58.0] * len(early_index) + [62.0] * len(late_index)},
        index=early_index.append(late_index),
    )

    fig = plot.create_historic_yearly_plot(hist_temps, "Test Station")
    ax = fig.axes[0]
    y_values = np.asarray(ax.lines[-1].get_ydata(), dtype=float)

    assert np.isnan(y_values).any()
    assert not np.isinf(y_values).any()


def test_multi_year_plot_styles_current_year_as_primary() -> None:
    index = pd.date_range("2020-01-01", periods=4, freq="h")
    current_year = util.utc_now().year
    df = pd.DataFrame(
        {
            current_year - 2: [50.0, 51.0, 52.0, 53.0],
            current_year - 1: [51.0, 52.0, 53.0, 54.0],
            current_year: [52.0, 53.0, 54.0, 55.0],
        },
        index=index,
    )

    ax = plot.multi_year_plot(df, plot.create_standard_figure(), "Title", "Subtitle")

    data_lines = ax.lines[:3]
    assert data_lines[0].get_linestyle() != "-"
    assert data_lines[1].get_linestyle() != "-"
    assert data_lines[0].get_linewidth() < data_lines[-1].get_linewidth()
    assert data_lines[1].get_alpha() < data_lines[-1].get_alpha()
    assert data_lines[-1].get_linestyle() == "-"
    assert data_lines[-1].get_linewidth() == 3
    assert data_lines[-1].get_color() == "r"
    legend = ax.get_legend()
    assert legend is not None
    assert legend._loc == 1


@pytest.mark.parametrize(
    ("age_years", "expected"),
    [(0, 1.0), (1, 0.915), (5, 0.575), (10, plot.FADE_FLOOR), (25, plot.FADE_FLOOR)],
)
def test_historic_year_alpha_fades_linearly_to_a_floor(
    age_years: int, expected: float
) -> None:
    assert plot.historic_year_alpha(age_years) == pytest.approx(expected)


def test_both_historic_plots_fade_older_years() -> None:
    """The twelve-month and two-month plots fade each year with its age alike."""
    current_year = util.utc_now().year
    index = pd.date_range(f"{current_year - 12}-01-01", periods=3 * 366 * 24, freq="h")
    hist_temps = pd.DataFrame(
        {"water_temp": np.linspace(50.0, 60.0, len(index))}, index=index
    )

    yearly = plot.create_historic_yearly_plot(hist_temps, "Test Station")
    monthly = plot.create_historic_monthly_plot(hist_temps, "Test Station")

    for figure in (yearly, monthly):
        alphas = [line.get_alpha() for line in figure.axes[0].lines[:3]]
        assert alphas == pytest.approx([plot.FADE_FLOOR] * 3)


def test_multi_year_plot_legend_names_only_the_years_still_fading() -> None:
    """Years at the floor are drawn but left out of the legend."""
    current_year = util.utc_now().year
    years = list(range(current_year - 14, current_year + 1))
    index = pd.date_range("2020-01-01", periods=4, freq="h")
    df = pd.DataFrame({year: [50.0, 51.0, 52.0, 53.0] for year in years}, index=index)

    ax = plot.multi_year_plot(df, plot.create_standard_figure(), "Title", "Subtitle")

    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels == [
        str(year)
        for year in range(current_year - plot.FADE_YEARS + 1, current_year + 1)
    ]
    assert len(ax.lines) == len(years)


@pytest.mark.parametrize(
    ("years", "expected"),
    [
        ([1997, 2026], "1997\u20132026, 24-hour mean"),
        ([2026], "2026, 24-hour mean"),
        ([], "24-hour mean"),
    ],
)
def test_year_range_subtitle_names_the_span(years: list[int], expected: str) -> None:
    df = pd.DataFrame(
        {year: [50.0] for year in years}, index=[pd.Timestamp("2020-01-01")]
    )
    assert plot.year_range_subtitle(df, "24-hour mean") == expected


def test_multi_year_plot_styles_same_year_consistently_when_columns_differ() -> None:
    index = pd.date_range("2020-01-01", periods=4, freq="h")
    current_year = util.utc_now().year
    full_df = pd.DataFrame(
        {
            current_year - 3: [50.0, 51.0, 52.0, 53.0],
            current_year - 2: [51.0, 52.0, 53.0, 54.0],
            current_year: [52.0, 53.0, 54.0, 55.0],
        },
        index=index,
    )
    subset_df = full_df[[current_year - 2, current_year]]

    full_ax = plot.multi_year_plot(
        full_df, plot.create_standard_figure(), "Title", "Subtitle"
    )
    subset_ax = plot.multi_year_plot(
        subset_df, plot.create_standard_figure(), "Title", "Subtitle"
    )

    full_historic_line = full_ax.lines[1]
    subset_historic_line = subset_ax.lines[0]
    assert full_historic_line.get_color() == subset_historic_line.get_color()
    assert full_historic_line.get_linestyle() == subset_historic_line.get_linestyle()


def test_historic_temperature_plot_frame_bridges_short_gaps() -> None:
    index = pd.date_range("2020-01-01", periods=10 * 24, freq="h")
    water_temp_by_year = pd.DataFrame({2025: [60.0] * len(index)}, index=index)
    short_gap = pd.date_range("2020-01-04", periods=24, freq="h")
    water_temp_by_year.loc[short_gap, 2025] = np.nan

    plot_frame = plot._historic_temperature_plot_frame(water_temp_by_year)

    assert not plot_frame.loc[short_gap, 2025].isna().any()


def test_historic_temperature_plot_frame_preserves_long_gaps() -> None:
    index = pd.date_range("2020-01-01", periods=120 * 24, freq="h")
    water_temp_by_year = pd.DataFrame({2025: [60.0] * len(index)}, index=index)
    long_gap = pd.date_range("2020-02-01", periods=60 * 24, freq="h")
    water_temp_by_year.loc[long_gap, 2025] = np.nan

    plot_frame = plot._historic_temperature_plot_frame(water_temp_by_year)

    assert plot_frame.loc[long_gap, 2025].isna().all()


def test_historic_temperature_plot_frame_ignores_empty_cross_year_rows() -> None:
    index = pd.date_range("2020-01-01", periods=30 * 24, freq="h")
    water_temp_by_year = pd.DataFrame(
        {
            2024: [np.nan] * len(index),
            2025: [60.0] * len(index),
        },
        index=index,
    )
    empty_rows = pd.date_range("2020-01-15", periods=96, freq="h")
    water_temp_by_year.loc[empty_rows, 2025] = np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        plot_frame = plot._historic_temperature_plot_frame(water_temp_by_year)

    assert plot_frame.loc[empty_rows].isna().all().all()


def test_historic_temperature_plot_frame_suppresses_isolated_spike_artifacts() -> None:
    index = pd.date_range("2020-01-01", periods=30 * 24, freq="h")
    water_temp_by_year = pd.DataFrame({2025: [50.0] * len(index)}, index=index)
    spike_time = pd.Timestamp("2020-01-15 12:00:00")
    water_temp_by_year.loc[spike_time, 2025] = 80.0

    plot_frame = plot._historic_temperature_plot_frame(water_temp_by_year)

    assert plot_frame.loc[spike_time, 2025] == pytest.approx(50.0)


def test_historic_temperature_plot_spike_artifact_counts_by_year() -> None:
    index = pd.date_range("2020-01-01", periods=30 * 24, freq="h")
    water_temp_by_year = pd.DataFrame(
        {
            2024: [50.0] * len(index),
            2025: [51.0] * len(index),
        },
        index=index,
    )
    water_temp_by_year.loc[pd.Timestamp("2020-01-15 12:00:00"), 2024] = 80.0
    water_temp_by_year.loc[pd.Timestamp("2020-01-16 12:00:00"), 2025] = 20.0
    water_temp_by_year.loc[pd.Timestamp("2020-01-17 12:00:00"), 2025] = 82.0

    counts = plot._historic_temperature_plot_spike_artifact_counts(water_temp_by_year)

    assert counts == {"2024": 1, "2025": 2}


def test_historic_temperature_plot_logs_visual_artifact_counts_by_year(
    caplog: pytest.LogCaptureFixture,
) -> None:
    index = pd.date_range("2020-01-01", periods=30 * 24, freq="h")
    water_temp_by_year = pd.DataFrame({2025: [50.0] * len(index)}, index=index)
    water_temp_by_year.loc[pd.Timestamp("2020-01-15 12:00:00"), 2025] = 80.0

    with caplog.at_level(logging.INFO):
        plot._log_historic_temperature_plot_artifact_counts("bos", water_temp_by_year)

    assert (
        "[bos] Historical temperature plot visual artifact suppression flagged "
        "1 raw points by year: {'2025': 1}; "
        "0 cross-year smoothed points by year: {}; "
        "0 volatile smoothed points by year: {}; "
        "0 short-segment smoothed points by year: {}"
    ) in caplog.text


def test_historic_temperature_plot_frame_suppresses_cross_year_artifacts() -> None:
    index = pd.date_range("2020-01-01", periods=30 * 24, freq="h")
    water_temp_by_year = pd.DataFrame(
        {
            2022: [50.0] * len(index),
            2023: [51.0] * len(index),
            2024: [49.0] * len(index),
            2025: [50.5] * len(index),
        },
        index=index,
    )
    artifact = pd.date_range("2020-01-15", periods=7 * 24, freq="h")
    water_temp_by_year.loc[artifact, 2025] = 65.0

    plot_frame = plot._historic_temperature_plot_frame(water_temp_by_year)

    assert plot_frame.loc[artifact, 2025].isna().all()
    assert not plot_frame.loc[artifact, 2022].isna().any()


def test_historic_temperature_plot_cross_year_artifact_counts() -> None:
    index = pd.date_range("2020-01-01", periods=30 * 24, freq="h")
    water_temp_by_year = pd.DataFrame(
        {
            2022: [50.0] * len(index),
            2023: [51.0] * len(index),
            2024: [49.0] * len(index),
            2025: [50.5] * len(index),
        },
        index=index,
    )
    artifact = pd.date_range("2020-01-15", periods=7 * 24, freq="h")
    water_temp_by_year.loc[artifact, 2025] = 65.0

    counts = plot._historic_temperature_plot_cross_year_artifact_counts(
        water_temp_by_year
    )

    assert counts == {"2025": 182}


def test_historic_temperature_plot_frame_suppresses_volatile_smoothed_segments() -> (
    None
):
    index = pd.date_range("2020-01-01", periods=30 * 24, freq="h")
    water_temp_by_year = pd.DataFrame(
        {
            2022: [50.0] * len(index),
            2023: [51.0] * len(index),
            2024: [49.0] * len(index),
            2025: [50.5] * len(index),
        },
        index=index,
    )
    volatile_segment = pd.date_range("2020-01-15", periods=48, freq="h")
    water_temp_by_year.loc[volatile_segment[:24], 2025] = 42.0
    water_temp_by_year.loc[volatile_segment[24:], 2025] = 58.0

    plot_frame = plot._historic_temperature_plot_frame(water_temp_by_year)

    assert plot_frame.loc[volatile_segment, 2025].isna().all()


def test_historic_temperature_plot_volatility_artifact_counts() -> None:
    index = pd.date_range("2020-01-01", periods=30 * 24, freq="h")
    water_temp_by_year = pd.DataFrame(
        {
            2022: [50.0] * len(index),
            2023: [51.0] * len(index),
            2024: [49.0] * len(index),
            2025: [50.5] * len(index),
        },
        index=index,
    )
    volatile_segment = pd.date_range("2020-01-15", periods=48, freq="h")
    water_temp_by_year.loc[volatile_segment[:24], 2025] = 42.0
    water_temp_by_year.loc[volatile_segment[24:], 2025] = 58.0

    counts = plot._historic_temperature_plot_volatility_artifact_counts(
        water_temp_by_year
    )

    assert counts == {"2025": 83}


def test_historic_temperature_plot_frame_removes_short_orphan_segments() -> None:
    index = pd.date_range("2020-01-01", periods=30 * 24, freq="h")
    water_temp_by_year = pd.DataFrame({2025: [60.0] * len(index)}, index=index)
    orphan = pd.date_range("2020-01-15", periods=4, freq="h")
    water_temp_by_year.loc[: orphan[0] - datetime.timedelta(hours=1), 2025] = np.nan
    water_temp_by_year.loc[orphan[-1] + datetime.timedelta(hours=1) :, 2025] = np.nan

    plot_frame = plot._historic_temperature_plot_frame(water_temp_by_year)

    assert plot_frame.loc[orphan, 2025].isna().all()


def test_historic_temperature_plot_policy_preserves_sparse_recent_segment() -> None:
    index = pd.date_range("2020-01-01", periods=10 * 24, freq="h")
    water_temp_by_year = pd.DataFrame({2026: [np.nan] * len(index)}, index=index)
    dense_segment = pd.date_range("2020-01-01", periods=72, freq="h")
    recent_points = pd.to_datetime(
        ["2020-01-09 00:00", "2020-01-09 06:00", "2020-01-09 12:00"]
    )
    water_temp_by_year.loc[dense_segment, 2026] = 58.0
    water_temp_by_year.loc[recent_points, 2026] = [59.0, 59.5, 60.0]

    default_frame = plot._historic_temperature_plot_frame(water_temp_by_year)
    sparse_frame = plot._historic_temperature_plot_frame(
        water_temp_by_year,
        plot.HistoricTempPlotPolicy(
            smoothing_min_periods=3,
            min_segment=datetime.timedelta(hours=6),
        ),
    )

    assert default_frame.loc["2020-01-09", 2026].isna().all()
    assert sparse_frame.loc["2020-01-09", 2026].notna().any()
    assert sparse_frame.loc["2020-01-05", 2026].isna().all()


def test_historic_temperature_short_segment_counts() -> None:
    index = pd.date_range("2020-01-01", periods=30 * 24, freq="h")
    plot_frame = pd.DataFrame({2025: [np.nan] * len(index)}, index=index)
    orphan = pd.date_range("2020-01-15", periods=4, freq="h")
    plot_frame.loc[orphan, 2025] = 60.0

    mask = plot._short_historic_temperature_plot_segment_mask(plot_frame)

    assert int(mask[2025].sum()) == 4


def test_historic_temperature_plot_frame_preserves_gradual_temperature_moves() -> None:
    index = pd.date_range("2020-01-01", periods=30 * 24, freq="h")
    values = np.linspace(40.0, 70.0, len(index))
    water_temp_by_year = pd.DataFrame({2025: values}, index=index)

    plot_frame = plot._historic_temperature_plot_frame(water_temp_by_year)

    assert plot_frame[2025].max() > 65.0
    assert plot_frame[2025].min() < 45.0


def test_create_tide_current_plot_requires_enough_tides() -> None:
    location_config = config_lib.LocationConfig(
        code="tst",
        name="Test Location",
        description="Test location for tests",
        latitude=40.7128,
        longitude=-74.0060,
        timezone=pytz.UTC,
        default_temperature_unit="F",
        swim_location="Test Beach",
        swim_location_link="https://example.com/test-beach",
    )
    tides = pd.DataFrame(
        {"prediction": [4.2]},
        index=pd.DatetimeIndex([datetime.datetime(2025, 4, 22, 10, 0, 0)]),
    )
    currents = pd.DataFrame(
        {"velocity": [0.5, 0.6]},
        index=pd.DatetimeIndex(
            [
                datetime.datetime(2025, 4, 22, 10, 0, 0),
                datetime.datetime(2025, 4, 22, 11, 0, 0),
            ]
        ),
    )

    with pytest.raises(ValueError, match="Insufficient tide data"):
        plot.create_tide_current_plot(
            tides,
            currents,
            datetime.datetime(2025, 4, 22, 10, 0, 0),
            location_config,
        )


def _test_location_config() -> config_lib.LocationConfig:
    return config_lib.LocationConfig(
        code="tst",
        name="Test Location",
        description="Test location for tests",
        latitude=40.7128,
        longitude=-74.0060,
        timezone=pytz.UTC,
        default_temperature_unit="F",
        swim_location="Test Beach",
        swim_location_link="https://example.com/test-beach",
    )


def test_create_tide_plot_requires_enough_tides() -> None:
    location_config = _test_location_config()
    tides = pd.DataFrame(
        {"prediction": [4.2]},
        index=pd.DatetimeIndex([datetime.datetime(2025, 4, 22, 10, 0, 0)]),
    )

    with pytest.raises(ValueError, match="Insufficient tide data"):
        plot.create_tide_plot(
            tides,
            datetime.datetime(2025, 4, 22, 10, 0, 0),
            location_config,
        )


@freeze_time("2026-05-24T12:00:00Z")
def test_create_tide_plot_uses_uncapped_height_range() -> None:
    location_config = _test_location_config()
    tides = pd.DataFrame(
        {
            "prediction": [-2.0, 9.5, -1.5],
            "type": [
                types.TideCategory.LOW.value,
                types.TideCategory.HIGH.value,
                types.TideCategory.LOW.value,
            ],
        },
        index=pd.DatetimeIndex(
            [
                datetime.datetime(2026, 5, 24, 6, 0, 0),
                datetime.datetime(2026, 5, 24, 15, 0, 0),
                datetime.datetime(2026, 5, 24, 21, 0, 0),
            ]
        ),
    )

    fig = plot.create_tide_plot(
        tides,
        datetime.datetime(2026, 5, 24, 12, 0, 0),
        location_config,
    )

    lower, upper = fig.axes[0].get_ylim()
    assert lower < -2.0
    assert upper > 9.5


def test_tide_plot_interpolation_does_not_create_false_extrema() -> None:
    tides = pd.DataFrame(
        {
            "prediction": [11.2, 8.0, 11.6, -3.9, 10.0],
            "type": [
                types.TideCategory.HIGH.value,
                types.TideCategory.LOW.value,
                types.TideCategory.HIGH.value,
                types.TideCategory.LOW.value,
                types.TideCategory.HIGH.value,
            ],
        },
        index=pd.DatetimeIndex(
            [
                datetime.datetime(2026, 6, 13, 17, 45, 0),
                datetime.datetime(2026, 6, 13, 22, 30, 0),
                datetime.datetime(2026, 6, 14, 3, 15, 0),
                datetime.datetime(2026, 6, 14, 10, 45, 0),
                datetime.datetime(2026, 6, 14, 16, 30, 0),
            ]
        ),
    )

    _, interpolated, _ = plot._prepare_tide_plot_data(
        tides,
        datetime.datetime(2026, 6, 13, 16, 0, 0),
        datetime.datetime(2026, 6, 14, 16, 0, 0),
    )

    visible_tides = tides[tides.index.isin(interpolated.index)]
    assert not visible_tides.empty
    for timestamp, row in visible_tides.iterrows():
        assert timestamp in interpolated.index
        assert interpolated.loc[timestamp, "prediction"] == pytest.approx(
            row.prediction
        )

    for start, end in zip(tides.index[:-1], tides.index[1:], strict=True):
        segment = interpolated.loc[
            (interpolated.index >= start) & (interpolated.index <= end),
            "prediction",
        ]
        lower = min(tides.loc[start, "prediction"], tides.loc[end, "prediction"])
        upper = max(tides.loc[start, "prediction"], tides.loc[end, "prediction"])
        assert segment.min() >= lower - 1e-9
        assert segment.max() <= upper + 1e-9


@freeze_time("2026-05-24T12:00:00Z")
def test_create_tide_current_plot_handles_window_without_tide_extrema() -> None:
    location_config = _test_location_config()
    tides = pd.DataFrame(
        {
            "prediction": [0.2, 5.0],
            "type": [types.TideCategory.LOW.value, types.TideCategory.HIGH.value],
        },
        index=pd.DatetimeIndex(
            [
                datetime.datetime(2026, 5, 24, 6, 0, 0),
                datetime.datetime(2026, 5, 24, 18, 0, 0),
            ]
        ),
    )
    current_index = pd.date_range("2026-05-24T06:00:00", periods=13, freq="h")
    currents = pd.DataFrame(
        {"velocity": np.sin(np.linspace(-np.pi, np.pi, len(current_index)))},
        index=current_index,
    )

    fig = plot.create_tide_current_plot(
        tides,
        currents,
        datetime.datetime(2026, 5, 24, 12, 0, 0),
        location_config,
    )

    fig_to_svg = io.StringIO()
    fig.savefig(fig_to_svg, format="svg")
    assert "<svg" in fig_to_svg.getvalue()


@freeze_time("2026-05-24T12:00:00Z")
def test_create_tide_current_plot_handles_non_minute_aligned_tides() -> None:
    location_config = _test_location_config()
    tides = pd.DataFrame(
        {
            "prediction": [0.2, 5.0, 0.9],
            "type": [
                types.TideCategory.LOW.value,
                types.TideCategory.HIGH.value,
                types.TideCategory.LOW.value,
            ],
        },
        index=pd.DatetimeIndex(
            [
                datetime.datetime(2026, 5, 24, 6, 0, 14, 123456),
                datetime.datetime(2026, 5, 24, 15, 0, 14, 123456),
                datetime.datetime(2026, 5, 24, 21, 0, 14, 123456),
            ]
        ),
    )
    current_index = pd.date_range("2026-05-24T06:00:00", periods=20, freq="h")
    currents = pd.DataFrame(
        {"velocity": np.sin(np.linspace(-np.pi, np.pi, len(current_index)))},
        index=current_index,
    )

    fig = plot.create_tide_current_plot(
        tides,
        currents,
        datetime.datetime(2026, 5, 24, 12, 0, 0),
        location_config,
    )

    fig_to_svg = io.StringIO()
    fig.savefig(fig_to_svg, format="svg")
    assert "<svg" in fig_to_svg.getvalue()


@freeze_time("2026-05-24T12:00:00Z")
def test_create_tide_current_plot_places_high_tide_labels_above_peaks() -> None:
    location_config = _test_location_config()
    tides = pd.DataFrame(
        {
            "prediction": [0.2, 5.0, 0.9],
            "type": [
                types.TideCategory.LOW.value,
                types.TideCategory.HIGH.value,
                types.TideCategory.LOW.value,
            ],
        },
        index=pd.DatetimeIndex(
            [
                datetime.datetime(2026, 5, 24, 6, 0, 0),
                datetime.datetime(2026, 5, 24, 15, 0, 0),
                datetime.datetime(2026, 5, 24, 21, 0, 0),
            ]
        ),
    )
    current_index = pd.date_range("2026-05-24T06:00:00", periods=20, freq="h")
    currents = pd.DataFrame(
        {"velocity": np.sin(np.linspace(-np.pi, np.pi, len(current_index)))},
        index=current_index,
    )

    fig = plot.create_tide_current_plot(
        tides,
        currents,
        datetime.datetime(2026, 5, 24, 12, 0, 0),
        location_config,
    )

    tide_annotations = {
        text.get_text(): text for text in fig.axes[1].texts if " ft " in text.get_text()
    }

    assert tide_annotations["5.0 ft high"].xyann == (0, 14)
    assert tide_annotations["5.0 ft high"].get_va() == "bottom"
    assert tide_annotations["0.9 ft low"].xyann == (0, -14)
    assert tide_annotations["0.9 ft low"].get_va() == "top"


def test_tide_current_plot_window_preserves_default_forward_horizon() -> None:
    now = datetime.datetime(2026, 5, 24, 9, 0, 0)
    marker_time = now + datetime.timedelta(hours=12)

    start_time, end_time = plot._tide_current_plot_window(now, marker_time)

    assert start_time == now - datetime.timedelta(hours=3)
    assert end_time == now + datetime.timedelta(hours=21)


def test_tide_current_plot_window_keeps_now_and_late_planner_time_visible() -> None:
    now = datetime.datetime(2026, 5, 24, 9, 0, 0)
    marker_time = now + datetime.timedelta(hours=24)

    start_time, end_time = plot._tide_current_plot_window(now, marker_time)

    assert start_time == now - datetime.timedelta(hours=3)
    assert end_time == marker_time + datetime.timedelta(hours=3)


@pytest.mark.parametrize(
    ("offset_hours", "expected_start_hours", "expected_end_hours"),
    [(-3, -6, 21), (21, -3, 24)],
)
def test_tide_current_plot_window_tracks_planner_edges_without_collapsing_horizon(
    offset_hours: int,
    expected_start_hours: int,
    expected_end_hours: int,
) -> None:
    now = datetime.datetime(2026, 5, 24, 9, 0, 0)
    marker_time = now + datetime.timedelta(hours=offset_hours)

    start_time, end_time = plot._tide_current_plot_window(now, marker_time)

    assert start_time == now + datetime.timedelta(hours=expected_start_hours)
    assert end_time == now + datetime.timedelta(hours=expected_end_hours)


@pytest.mark.parametrize(
    "offset",
    [
        datetime.timedelta(hours=-3, seconds=-30),
        datetime.timedelta(hours=21, seconds=30),
    ],
)
def test_tide_current_plot_window_tracks_request_time_drift_smoothly(
    offset: datetime.timedelta,
) -> None:
    now = datetime.datetime(2026, 5, 24, 9, 0, 0)
    marker_time = now + offset

    start_time, end_time = plot._tide_current_plot_window(now, marker_time)

    assert start_time == min(now, marker_time) - datetime.timedelta(hours=3)
    assert end_time == max(
        now + datetime.timedelta(hours=21),
        marker_time + datetime.timedelta(hours=3),
    )


def test_create_current_chart_rejects_out_of_range_magnitude() -> None:
    with pytest.raises(ValueError, match="magnitude_bin must be between"):
        plot.create_current_chart("flood", 101)


@pytest.mark.parametrize("rows", [0, 1])
def test_live_temp_plot_frame_requires_two_rows(rows: int) -> None:
    """The frame helper refuses data it cannot window."""
    live_temps = pd.DataFrame(
        {"water_temp": [55.0] * rows},
        index=pd.date_range("2025-04-22 10:00", periods=rows, freq="6min"),
    )

    with pytest.raises(ValueError, match="Insufficient temperature data"):
        plot.live_temp_plot_frame(live_temps)


def test_live_temp_plot_frame_requires_two_rows_inside_the_window() -> None:
    """Rows older than the window do not count toward the two-row minimum."""
    index = pd.DatetimeIndex(["2025-04-17 10:00", "2025-04-22 10:00"])
    live_temps = pd.DataFrame({"water_temp": [55.0, 56.0]}, index=index)

    with pytest.raises(ValueError, match="Insufficient temperature data"):
        plot.live_temp_plot_frame(live_temps)


def test_live_temp_plot_frame_counts_readings_not_blank_rows() -> None:
    """Blank rows do not count: a blank last 48 hours over sparse older
    readings, one per 48 hours, is too little to plot rather than a blank plot."""
    old = pd.DatetimeIndex(["2025-06-28 00:00", "2025-07-01 00:00"])
    blank = pd.date_range("2025-07-03 00:00", "2025-07-05 00:00", freq="6min")
    live_temps = pd.DataFrame(
        {"water_temp": [60.0] * len(old) + [np.nan] * len(blank)},
        index=old.append(blank),
    )

    with pytest.raises(ValueError, match="Insufficient temperature data"):
        plot.live_temp_plot_frame(live_temps)


def test_a_trailing_blank_hour_does_not_shift_the_live_window() -> None:
    """The window ends at the latest reading, not at the blank rows after it."""
    index = pd.date_range("2025-07-01 00:00", "2025-07-04 00:00", freq="6min")
    readings = pd.DataFrame(
        {"water_temp": np.linspace(60.0, 70.0, len(index))}, index=index
    )
    blank_hour = pd.DataFrame(
        {"water_temp": [np.nan] * 10},
        index=pd.date_range(
            index[-1] + pd.Timedelta(minutes=6), periods=10, freq="6min"
        ),
    )

    windowed = plot.live_temp_plot_frame(pd.concat([readings, blank_hour]))

    pd.testing.assert_frame_equal(windowed, plot.live_temp_plot_frame(readings))
    assert windowed.index[0] == index[-1] - plot_eligibility.LIVE_TEMP_PLOT_WINDOW
    assert windowed.index[-1] == index[-1]


def test_generate_live_temp_plot_does_not_log_insufficient_data_as_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Too little data is expected, so it is raised without an ERROR record."""
    live_temps = pd.DataFrame(
        {"water_temp": [55.0]}, index=pd.DatetimeIndex(["2025-04-22 10:00"])
    )

    with caplog.at_level(logging.ERROR), pytest.raises(ValueError):
        plot.generate_live_temp_plot(live_temps, "nyc", None)

    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.parametrize("cadence_minutes", [6, 30], ids=["six-minute", "half-hourly"])
def test_live_temp_plot_frame_windows_by_time(cadence_minutes: int) -> None:
    """The live plot covers 48 hours and a 2-hour trend at any cadence."""
    index = pd.date_range(
        "2025-07-01 00:00", "2025-07-04 00:00", freq=f"{cadence_minutes}min"
    )
    live_temps = pd.DataFrame(
        {"water_temp": np.linspace(60.0, 70.0, len(index))}, index=index
    )

    df = plot.live_temp_plot_frame(live_temps)

    last = index[-1]
    assert df.index[0] == last - plot_eligibility.LIVE_TEMP_PLOT_WINDOW
    assert df.index[-1] == last
    trend = df["2-hour MA"].dropna()
    half = plot.LIVE_TEMP_TREND_WINDOW / 2
    assert trend.index[0] == df.index[0] + half
    assert trend.index[-1] == last - half
    # A linear series averages to itself over a window centered on each point,
    # give or take the half-step a right-closed window leans forward.
    step = (70.0 - 60.0) / (len(index) - 1)
    residual = (trend - df.loc[trend.index, "Water Temp"]).abs()
    assert residual.max() <= step / 2 + 1e-9


@pytest.mark.parametrize(
    "today",
    [datetime.date(2026, 1, 5), datetime.date(2026, 12, 28)],
    ids=["early-january", "late-december"],
)
def test_historic_monthly_plot_frame_wraps_the_year(today: datetime.date) -> None:
    """Near the new year the two-month window holds data on both sides of it."""
    index = pd.date_range("2023-01-01", "2026-12-31 23:00", freq="h")
    hist_temps = pd.DataFrame(
        {"water_temp": 55.0 + 5.0 * np.sin(np.arange(len(index)) / 500.0)},
        index=index,
    )

    df = plot.historic_monthly_plot_frame(hist_temps, today)

    # Wrapping must not invent years the station never had.
    assert set(df.columns) <= {2023, 2024, 2025, 2026}

    new_year = pd.Timestamp("2020-01-01" if today.month == 1 else "2021-01-01")
    before = df.loc[: new_year - pd.Timedelta(days=1)]
    after = df.loc[new_year:]
    assert before.notna().any().any()
    assert after.notna().any().any()
    ref = pd.Timestamp(today.replace(year=2020))
    assert df.index[0] >= ref - plot.HISTORIC_MONTHLY_PLOT_HALF_WINDOW
    assert df.index[-1] <= ref + plot.HISTORIC_MONTHLY_PLOT_HALF_WINDOW
    # Late in the year the 2025 line runs from December 2025 into January
    # 2026; early in the year the 2026 line runs from December 2025 into it.
    line = df[2025] if today.month == 12 else df[2026]
    assert line.loc[: new_year - pd.Timedelta(days=1)].notna().any()
    assert line.loc[new_year:].notna().any()

    # A constant series smooths to itself straight across the new year: no
    # gap and no rolling warm-up at the seam between calendar years.
    constant = hist_temps.assign(water_temp=58.0)
    seam = plot.historic_monthly_plot_frame(constant, today)
    line = seam[2025] if today.month == 12 else seam[2026]
    around_new_year = line.loc[
        new_year - pd.Timedelta(days=1) : new_year + pd.Timedelta(hours=23)
    ]
    assert len(around_new_year) == 48
    assert around_new_year.notna().all()
    assert around_new_year.to_numpy() == pytest.approx(58.0)


def test_generate_live_temp_plot_windows_the_frame_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = pd.date_range("2025-07-01 00:00", "2025-07-03 00:00", freq="6min")
    live_temps = pd.DataFrame(
        {"water_temp": np.linspace(60.0, 70.0, len(index))}, index=index
    )
    calls: list[int] = []
    original = plot._live_temp_window

    def counting(frame: pd.DataFrame) -> pd.Series:
        calls.append(len(frame))
        return original(frame)

    monkeypatch.setattr(plot, "_live_temp_window", counting)

    assert b"<svg" in plot.generate_live_temp_plot(live_temps, "nyc", None)
    assert len(calls) == 1


def _live_frame(times: list[str], values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"water_temp": values}, index=pd.DatetimeIndex(times))


def test_live_eligibility_accepts_exactly_two_readings_inside_the_window() -> None:
    live_temps = _live_frame(["2025-04-20 10:00", "2025-04-22 10:00"], [55.0, 56.0])

    assert plot_eligibility.live_temp_eligibility(live_temps).ok
    plot.live_temp_plot_frame(live_temps)


def test_live_eligibility_rejects_one_reading_inside_and_one_outside() -> None:
    live_temps = _live_frame(["2025-04-20 09:59", "2025-04-22 10:00"], [55.0, 56.0])

    assert not plot_eligibility.live_temp_eligibility(live_temps).ok
    with pytest.raises(ValueError, match="Insufficient temperature data"):
        plot.live_temp_plot_frame(live_temps)


def test_live_eligibility_does_not_count_blank_rows() -> None:
    live_temps = _live_frame(
        ["2025-04-22 10:00", "2025-04-22 10:06", "2025-04-22 10:12"],
        [55.0, np.nan, np.nan],
    )

    assert not plot_eligibility.live_temp_eligibility(live_temps).ok


def test_live_eligibility_handles_an_empty_or_all_blank_frame() -> None:
    assert not plot_eligibility.live_temp_eligibility(_live_frame([], [])).ok
    assert not plot_eligibility.live_temp_eligibility(
        _live_frame(["2025-04-22 10:00", "2025-04-22 10:06"], [np.nan, np.nan])
    ).ok


def test_historic_eligibility_counts_readings_not_rows() -> None:
    minimum = plot_eligibility.HISTORIC_PLOT_MIN_READINGS
    index = pd.date_range("2025-01-01", periods=minimum + 3, freq="h")
    values = [50.0] * minimum + [np.nan] * 3

    assert plot_eligibility.historic_temp_eligibility(
        pd.DataFrame({"water_temp": values}, index=index)
    ).ok
    values[0] = np.nan
    short = pd.DataFrame({"water_temp": values}, index=index)
    assert not plot_eligibility.historic_temp_eligibility(short).ok
    with pytest.raises(ValueError, match="Insufficient historical temperature data"):
        plot.generate_historic_temp_plots(short, "tst", None)


def test_eligibility_is_total_over_frames_it_cannot_read() -> None:
    index = pd.date_range("2025-04-22 10:00", periods=12, freq="h")
    for frame in (
        pd.DataFrame({"air_temp": [55.0] * 12}, index=index),
        pd.DataFrame({"water_temp": ["x"] * 12}, index=index),
        pd.DataFrame({"water_temp": [55.0] * 12}),
        pd.DataFrame(
            [[55.0, 56.0]] * 12, columns=["water_temp", "water_temp"], index=index
        ),
    ):
        assert not plot_eligibility.live_temp_eligibility(frame).ok
        assert not plot_eligibility.historic_temp_eligibility(frame).ok


def test_eligibility_reports_what_was_found() -> None:
    live_temps = _live_frame(["2025-04-22 10:00", "2025-04-22 10:06"], [55.0, np.nan])

    found = plot_eligibility.live_temp_eligibility(live_temps)

    assert (found.readings, found.required) == (1, 2)
    assert found.window_end == pd.Timestamp("2025-04-22 10:00")
