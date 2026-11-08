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

import pytest

from shallweswim import events
from shallweswim.core.feeds import FeedName
from shallweswim.logging_utils import (
    LOG_FORMAT_ENV_VAR,
    STRUCTURED_FIELDS,
    setup_logging,
)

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
