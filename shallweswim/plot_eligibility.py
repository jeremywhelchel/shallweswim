"""Whether a temperature frame has enough readings to plot, without Matplotlib.

The manager decides in the serving process whether to submit a plot, and that
process does not import the plotting stack. These tests are the plot worker's
own requirements, shared with it, so a frame the worker would refuse as
having too little data is never submitted: that outcome is expected, not a
plot defect. They are total: a frame without a numeric `water_temp` column or
a datetime index has no readings, and is not plottable.
"""

from typing import NamedTuple, cast

import pandas as pd

LIVE_TEMP_PLOT_WINDOW = pd.Timedelta(hours=48)
LIVE_TEMP_MIN_READINGS = 2
HISTORIC_PLOT_MIN_READINGS = 10


class Eligibility(NamedTuple):
    """How many readings a plot would draw from, against how many it needs."""

    readings: int
    required: int
    window_end: pd.Timestamp | None = None

    @property
    def ok(self) -> bool:
        return self.readings >= self.required

    def describe(self) -> str:
        end = f", window ending {self.window_end}" if self.window_end else ""
        return f"{self.readings} readings, needs {self.required}{end}"


def _water_temps(frame: pd.DataFrame) -> pd.Series:
    """The frame's water temperatures, or an empty series if it has none.

    A missing or duplicated column, or a non-datetime index, is no readings.
    """
    column = frame["water_temp"] if "water_temp" in frame.columns else None
    if not isinstance(column, pd.Series) or not isinstance(
        frame.index, pd.DatetimeIndex
    ):
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    return pd.to_numeric(column, errors="coerce")


def live_temp_window(live_temps: pd.DataFrame) -> tuple[pd.Series, Eligibility]:
    """Return the water temperatures inside the live plot window, and the count.

    The window ends at the latest row holding a reading, not the latest row:
    providers leave blank rows at the tail, which must neither push real
    readings out of the window nor stretch it over empty hours. Blank rows
    inside the window stay, so the plot shows the gap.

    Args:
        live_temps: DataFrame with a DatetimeIndex and a water_temp column

    Returns:
        The windowed series, and the readings it holds against the minimum,
        with the window's end.
    """
    raw = _water_temps(live_temps).sort_index()
    readings = raw.dropna()
    end: pd.Timestamp | None = None
    if len(readings) >= 1:
        end = cast(pd.DatetimeIndex, readings.index)[-1]
        index = cast(pd.DatetimeIndex, raw.index)
        raw = raw[(index >= end - LIVE_TEMP_PLOT_WINDOW) & (index <= end)].copy()
    return raw, Eligibility(int(raw.notna().sum()), LIVE_TEMP_MIN_READINGS, end)


def live_temp_eligibility(live_temps: pd.DataFrame) -> Eligibility:
    """Count the readings inside the live plot window."""
    return live_temp_window(live_temps)[1]


def historic_temp_eligibility(hist_temps: pd.DataFrame) -> Eligibility:
    """Count the rows holding a water temperature."""
    count = int(_water_temps(hist_temps).notna().sum())
    return Eligibility(count, HISTORIC_PLOT_MIN_READINGS)
