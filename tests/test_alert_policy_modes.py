"""Every alert policy is either promoted or in shadow, and says which.

A promoted policy notifies the configured channels and carries the paging
labels; a policy not yet promoted notifies nobody, carries the shadow labels,
and has `[Shadow]` in its display name (infra/monitoring/README.md "Promoting
an alert policy"). The Terraform test lists the promoted policies by hand and
cannot iterate resources, so this reads every policy block from the module.
"""

import re
from pathlib import Path

import pytest

MONITORING = Path(__file__).resolve().parents[1] / "infra" / "monitoring"
_POLICY = re.compile(r'^resource "google_monitoring_alert_policy" "(\w+)" \{$', re.M)

PROMOTED = ("var.notification_channel_ids", "local.paging_alert_labels", False)
SHADOW = ("[]", "local.shadow_alert_labels", True)


def _policy_blocks() -> dict[str, str]:
    """Return each alert policy's resource block by its resource name."""
    blocks: dict[str, str] = {}
    for path in sorted(MONITORING.glob("*.tf")):
        text = path.read_text()
        for match in _POLICY.finditer(text):
            end = text.find("\n}\n", match.end())
            assert end != -1, f"{path.name}: unterminated {match.group(1)}"
            blocks[match.group(1)] = text[match.end() : end]
    return blocks


def _attribute(block: str, name: str) -> str:
    match = re.search(rf"^  {name}\s*=\s*(.+)$", block, re.M)
    assert match is not None, name
    return match.group(1).strip()


def test_the_parser_finds_both_modes() -> None:
    blocks = _policy_blocks()
    assert "capture_job_heartbeat" in blocks
    assert "homepage_uptime_failure" in blocks
    assert "snapshot_publish_heartbeat" in blocks


@pytest.mark.parametrize("name", sorted(_policy_blocks()))
def test_policy_is_promoted_or_in_shadow(name: str) -> None:
    block = _policy_blocks()[name]
    mode = (
        _attribute(block, "notification_channels"),
        _attribute(block, "user_labels"),
        "[Shadow]" in _attribute(block, "display_name"),
    )
    assert mode in (PROMOTED, SHADOW), (
        f"{name} must notify var.notification_channel_ids with "
        "local.paging_alert_labels, or notify [] with local.shadow_alert_labels "
        f"and [Shadow] in its display name; it has {mode}"
    )
