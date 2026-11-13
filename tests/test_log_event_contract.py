"""Monitoring matches the application's structured events by exact name.

The log-based metrics and alert policies in infra/monitoring filter on
`jsonPayload` fields and on exact component, operation, outcome, and feed
values. The JSON formatter drops any field not in `STRUCTURED_FIELDS`, and a
renamed value matches nothing, so either drift silently empties a metric or
silences a policy. These tests read every such name out of the Terraform and
hold it to the Python side: fields to `STRUCTURED_FIELDS`, values to the
constants in `shallweswim.events`, feed names to `FeedName`; and they hold
every emit site to those constants, so an inline literal cannot drift from
them.
"""

import ast
import json
import logging
import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from shallweswim import events
from shallweswim.clients.base import BaseApiClient
from shallweswim.clients.coops import CoopsApi
from shallweswim.core.feeds import FeedName
from shallweswim.logging_utils import (
    LOG_FORMAT_ENV_VAR,
    STRUCTURED_FIELDS,
    setup_logging,
)
from tests.snapshot_fixtures import fresh_manager

ROOT = Path(__file__).resolve().parents[1]
MONITORING = ROOT / "infra" / "monitoring"
TERRAFORM = "\n".join(path.read_text() for path in sorted(MONITORING.glob("*.tf")))

# A log filter term on a field: jsonPayload.<field>, as HCL source writes it.
_FIELD = re.compile(r"jsonPayload\.(\w+)")
# A log filter comparing a field with a quoted value, `=` or `!=`. The quotes
# are escaped inside a quoted HCL string and bare inside a heredoc.
_QUOTED = r'\\?"(\w+)\\?"'
_FIELD_VALUE = re.compile(rf"jsonPayload\.(\w+)\s*!?=\s*{_QUOTED}")
# A Monitoring filter on a log-based metric's outcome label, one value or a
# one_of(...) list.
_OUTCOME_LABEL = re.compile(
    r'metric\.label\.outcome\s*=\s*(one_of\([^)]*\)|\\?"\w+\\?")'
)
# The structured event fields whose values monitoring matches.
_MATCHED_FIELDS = ("component", "operation", "outcome")


def _constants(prefix: str | tuple[str, ...]) -> set[str]:
    return {
        value
        for name, value in vars(events).items()
        if name.startswith(prefix) and isinstance(value, str)
    }


def _terraform_fields() -> set[str]:
    return set(_FIELD.findall(TERRAFORM))


def _terraform_values(field: str) -> set[str]:
    values = {value for name, value in _FIELD_VALUE.findall(TERRAFORM) if name == field}
    if field == "outcome":
        for match in _OUTCOME_LABEL.findall(TERRAFORM):
            values.update(re.findall(_QUOTED, match))
    return values


def test_the_parser_finds_the_known_terms() -> None:
    """Guard the regexes: a syntax change in the Terraform must not empty them."""
    assert {"component", "operation", "outcome", "duration_ms"} <= _terraform_fields()
    assert "publish" in _terraform_values("operation")
    assert {"failed", "partial", "stale"} <= _terraform_values("outcome")
    assert "live_temps" in _terraform_values("feed")
    # No heredoc carries a jsonPayload term today; one written there has bare
    # quotes, and must be read like an escaped one.
    heredoc = 'jsonPayload.outcome="failed"\nmetric.label.outcome = one_of("held")'
    assert _FIELD_VALUE.findall(heredoc) == [("outcome", "failed")]
    assert _OUTCOME_LABEL.findall(heredoc) == ['one_of("held")']


def test_every_terraform_field_survives_the_json_formatter() -> None:
    missing = _terraform_fields() - set(STRUCTURED_FIELDS)
    assert not missing, (
        f"Terraform reads jsonPayload fields {sorted(missing)} that "
        "logging_utils.STRUCTURED_FIELDS drops"
    )


@pytest.mark.parametrize(
    ("field", "prefix"),
    [
        ("component", "COMPONENT_"),
        ("operation", "OPERATION_"),
        ("outcome", ("OUTCOME_", "FRESHNESS_")),
    ],
)
def test_every_terraform_value_is_an_event_constant(
    field: str, prefix: str | tuple[str, ...]
) -> None:
    values = _terraform_values(field)
    assert values
    missing = values - _constants(prefix)
    assert not missing, (
        f"Terraform matches {field} values {sorted(missing)} that no "
        f"shallweswim.events {prefix}* constant emits"
    )


def test_every_terraform_feed_value_is_a_feed_name() -> None:
    assert _terraform_values("feed") <= {feed.value for feed in FeedName}


def test_no_other_jsonpayload_value_is_matched() -> None:
    """A new matched field needs its own Python source above, not silence."""
    assert {name for name, _ in _FIELD_VALUE.findall(TERRAFORM)} <= {
        "component",
        "operation",
        "outcome",
        "feed",
    }


def _inline_event_literals() -> list[str]:
    """Event values written as literals where `events.py` has the constant.

    Looks at every dict literal under shallweswim/ with a `component`,
    `operation`, or `outcome` key, which covers the inline `extra={...}`
    dicts and the helpers that build them.
    """
    constants = _constants(("COMPONENT_", "OPERATION_", "OUTCOME_", "FRESHNESS_"))
    found = []
    for path in sorted((ROOT / "shallweswim").rglob("*.py")):
        if path.name == "events.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if not isinstance(node, ast.Dict):
                continue
            for key, value in zip(node.keys, node.values, strict=True):
                if (
                    isinstance(key, ast.Constant)
                    and key.value in _MATCHED_FIELDS
                    and isinstance(value, ast.Constant)
                    and value.value in constants
                ):
                    relative = path.relative_to(ROOT)
                    found.append(
                        f"{relative}:{value.lineno} {key.value}={value.value!r}"
                    )
    return found


def test_emit_sites_use_the_event_constants() -> None:
    literals = _inline_event_literals()
    assert not literals, (
        "Use the shallweswim.events constant instead of the literal at "
        + ", ".join(literals)
    )


@pytest.mark.usefixtures("restored_root_logger")
def test_the_manifests_log_format_emits_every_field_terraform_reads(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The deployed `SHALLWESWIM_LOG_FORMAT=json` carries every matched field."""
    monkeypatch.setenv(LOG_FORMAT_ENV_VAR, "json")
    assert setup_logging() == "json"
    capsys.readouterr()
    fields = {field: f"value-{field}" for field in _terraform_fields()}

    logging.getLogger("shallweswim.test").info("event", extra=fields)

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["message"] == "event"
    assert {field: payload.get(field) for field in fields} == fields


# The application error policy's exclusion of a feed's failure: an ERROR with
# these fields is reported by the repeated feed failures policy instead.
_FEED_FAILURE_EXCLUSION = (
    'NOT (jsonPayload.outcome=\\"failed\\" AND ((jsonPayload.component=\\"updater\\"'
    ' AND jsonPayload.feed:*) OR jsonPayload.component=\\"client\\"))'
)


# The application error policy's exclusion of a failed plot, which the plot
# generation failure policy reports instead.
_PLOT_FAILURE_EXCLUSION = (
    f'NOT (jsonPayload.component=\\"{events.COMPONENT_PLOT}\\"'
    f' AND jsonPayload.operation=\\"{events.OPERATION_PLOT_GENERATION}\\"'
    f' AND jsonPayload.outcome=\\"{events.OUTCOME_FAILED}\\")'
)


def _excluded_from_application_errors(fields: dict[str, object]) -> bool:
    """The exclusion above, restated over one record's structured fields."""
    return fields.get("outcome") == events.OUTCOME_FAILED and (
        (fields.get("component") == events.COMPONENT_UPDATER and "feed" in fields)
        or fields.get("component") == events.COMPONENT_CLIENT
    )


def _is_error_level(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr in {"ERROR", "CRITICAL"}
        and isinstance(node.value, ast.Name)
        and node.value.id == "logging"
    )


def _is_error_log_call(call: ast.Call) -> bool:
    """A logging call at ERROR or above: `error(`, `exception(`, `critical(`,
    or a `log(` call naming `logging.ERROR` or `logging.CRITICAL`."""
    if not isinstance(call.func, ast.Attribute):
        return False
    if call.func.attr in {"error", "exception", "critical"}:
        # A log call has a message; `future.exception()` has none.
        return bool(call.args)
    if call.func.attr == "log":
        return any(
            _is_error_level(value)
            for value in (*call.args, *(keyword.value for keyword in call.keywords))
        )
    return False


def _is_shared_log_method(call: ast.Call) -> bool:
    """`self.log(...)`: `BaseApiClient.log` in a client, `Feed.log` in a feed."""
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "log"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "self"
    )


def _fetch_path_error_calls() -> list[tuple[str, ast.Call]]:
    """Every ERROR log call in the clients and the feeds."""
    paths = [
        *sorted((ROOT / "shallweswim" / "clients").glob("*.py")),
        ROOT / "shallweswim" / "core" / "feeds.py",
    ]
    found = []
    for path in paths:
        relative = str(path.relative_to(ROOT))
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Call) and _is_error_log_call(node):
                found.append((relative, node))
    return found


def test_the_parser_finds_the_fetch_path_errors() -> None:
    calls = _fetch_path_error_calls()
    assert len(calls) >= 15
    assert {
        "shallweswim/clients/base.py",
        "shallweswim/clients/coops.py",
        "shallweswim/clients/ndbc.py",
        "shallweswim/clients/nwis.py",
        "shallweswim/core/feeds.py",
    } <= {path for path, _ in calls}
    # A raw logging call is recognised, so the check below can fail.
    raw = ast.parse('logging.error("boom")\nlogger.exception("boom")')
    assert all(
        _is_error_log_call(node) and not _is_shared_log_method(node)
        for node in ast.walk(raw)
        if isinstance(node, ast.Call)
    )


def test_every_fetch_path_error_goes_through_the_shared_log_method() -> None:
    """No ERROR in the clients or the feeds bypasses the tagging `log` method.

    `BaseApiClient.log` and `Feed.log` tag every ERROR that names no
    component of its own as a feed's failure, which the application error
    policy excludes; a raw `logging.error` would skip that.
    """
    bypassing = sorted(
        f"{path}:{call.lineno}"
        for path, call in _fetch_path_error_calls()
        if not _is_shared_log_method(call)
    )
    assert not bypassing, "ERROR logged without the shared log method: " + ", ".join(
        bypassing
    )


def _logged_extra(caplog: pytest.LogCaptureFixture) -> dict[str, object]:
    (record,) = caplog.records
    return {
        field: getattr(record, field)
        for field in ("component", "location", "feed", "outcome", "source_identity")
        if hasattr(record, field)
    }


@pytest.mark.parametrize(
    ("level", "extra", "expected"),
    [
        (
            logging.ERROR,
            None,
            {"component": "client", "location": "nyc", "outcome": "failed"},
        ),
        (
            logging.CRITICAL,
            {"source_identity": "coops:1"},
            {
                "component": "client",
                "location": "nyc",
                "outcome": "failed",
                "source_identity": "coops:1",
            },
        ),
        (
            logging.ERROR,
            {"component": "archive", "outcome": "failed"},
            {"component": "archive", "outcome": "failed"},
        ),
        (logging.WARNING, None, {}),
    ],
)
def test_the_client_log_method_tags_errors(
    caplog: pytest.LogCaptureFixture,
    level: int,
    extra: dict[str, object] | None,
    expected: dict[str, object],
) -> None:
    client = CoopsApi(session=MagicMock())
    with caplog.at_level(logging.DEBUG):
        client.log("message", level=level, location_code="nyc", extra=extra)
    assert _logged_extra(caplog) == expected


@pytest.mark.parametrize(
    ("level", "extra", "expected"),
    [
        (
            # Outside an update no feed name is known, so none is invented.
            logging.ERROR,
            None,
            {"component": "updater", "location": "tst", "outcome": "failed"},
        ),
        (
            logging.ERROR,
            {"feed": "tides"},
            {
                "component": "updater",
                "location": "tst",
                "feed": "tides",
                "outcome": "failed",
            },
        ),
        (
            logging.ERROR,
            {"component": "archive", "outcome": "failed"},
            {"component": "archive", "outcome": "failed"},
        ),
        (logging.INFO, None, {}),
    ],
)
def test_the_feed_log_method_tags_errors(
    caplog: pytest.LogCaptureFixture,
    level: int,
    extra: dict[str, object] | None,
    expected: dict[str, object],
) -> None:
    feed = fresh_manager()._feeds[FeedName.TIDES]
    assert feed is not None
    with caplog.at_level(logging.DEBUG):
        feed.log("message", level, extra=extra)
    if "location" in expected:
        expected = {**expected, "location": feed.location_config.code}
    assert _logged_extra(caplog) == expected


@pytest.mark.asyncio
async def test_an_error_during_an_update_carries_the_update_events_feed_label(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The auto-tagged line and the feed_update event group as one feed."""
    feed = fresh_manager()._feeds[FeedName.TIDES]
    assert feed is not None

    async def failing_fetch(self: object, clients: object) -> object:
        feed.log("provider answer did not validate", logging.ERROR)
        raise ValueError("provider answer did not validate")

    monkeypatch.setattr(type(feed), "_fetch", failing_fetch)
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError):
        await feed.update({}, FeedName.TIDES)

    errors = [record for record in caplog.records if record.levelno >= logging.ERROR]
    assert len(errors) == 2
    assert {getattr(record, "feed", None) for record in errors} == {"tides"}
    assert [getattr(record, "operation", None) for record in errors] == [
        None,
        events.OPERATION_FEED_UPDATE,
    ]
    # The update is over, so a later line names no feed.
    assert "feed" not in feed._failure_fields()


def test_client_failure_fields_omit_an_unknown_location(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert "location" not in BaseApiClient.failure_fields(None)
    with caplog.at_level(logging.ERROR):
        CoopsApi(session=MagicMock()).log("message", level=logging.ERROR)
    (record,) = caplog.records
    assert not hasattr(record, "location")
    assert record.component == "client"


def test_the_failure_fields_match_the_application_error_exclusion() -> None:
    assert _FEED_FAILURE_EXCLUSION in TERRAFORM
    feed = fresh_manager()._feeds[FeedName.TIDES]
    assert feed is not None
    helper_fields = [
        BaseApiClient.failure_fields("nyc"),
        BaseApiClient.failure_fields(None),
        feed._failure_fields(FeedName.CURRENTS),
    ]
    for fields in helper_fields:
        assert _excluded_from_application_errors(fields), fields
        # The restating lines name no operation, so no metric counts them.
        assert "operation" not in fields
    assert _excluded_from_application_errors(
        feed._update_event_fields(FeedName.TIDES, events.OUTCOME_FAILED, 0.0)
    )


def test_the_plot_failure_exclusion_names_the_plot_event() -> None:
    """The exclusion is spelled from the event constants the manager logs."""
    assert _PLOT_FAILURE_EXCLUSION in TERRAFORM
