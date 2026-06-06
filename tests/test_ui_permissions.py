from __future__ import annotations

from pycc_agent.events import ToolCall
from pycc_agent.ui.permissions import _parse_permission_response, _permission_details


def test_permission_details_include_risk_path_and_diff_summary() -> None:
    details = _permission_details(
        ToolCall(
            name="Patch",
            input={
                "path": "src/app.py",
                "dry_run": True,
                "patch": "--- a/src/app.py\n+++ b/src/app.py\n@@ -1 +1 @@\n-old\n+new\n",
            },
        )
    )

    assert "risk: readonly" in details
    assert "path: src/app.py" in details
    assert "patch: +1 -1 dry_run=True" in details
    assert "files: src/app.py" in details
    assert "hunks:" in details


def test_permission_details_use_specific_command_risk() -> None:
    details = _permission_details(ToolCall(name="Bash", input={"command": "python -m pip install pytest"}))

    assert "risk: package_install" in details
    assert "command: python -m pip install pytest" in details
    assert "prefixes=python -m pip" in details


def test_permission_details_show_shell_write_paths() -> None:
    details = _permission_details(ToolCall(name="Bash", input={"command": "echo hi > ../outside.txt"}))

    assert "risk: write" in details
    assert "write_paths=../outside.txt" in details


def test_permission_details_show_write_and_edit_previews() -> None:
    write = _permission_details(ToolCall(name="Write", input={"path": "x.txt", "content": "one\ntwo\nthree\nfour\n"}))
    edit = _permission_details(ToolCall(name="Edit", input={"path": "x.txt", "old": "one", "new": "uno\ndos"}))

    assert "new content preview:" in write
    assert "[... 1 more lines ...]" in write
    assert "old preview:" in edit
    assert "new preview:" in edit


def test_permission_details_show_multiedit_preview() -> None:
    details = _permission_details(
        ToolCall(
            name="MultiEdit",
            input={
                "path": "x.txt",
                "edits": [
                    {"old": "alpha", "new": "ALPHA"},
                    {"old": "beta", "new": "BETA", "replace_all": True},
                ],
            },
        )
    )

    assert "edits: 2" in details
    assert "1. -5 +5 replace_all=False" in details
    assert "2. -4 +4 replace_all=True" in details


def test_permission_response_parser_supports_once_always_deny_never() -> None:
    assert _parse_permission_response("") == "allow"
    assert _parse_permission_response("approve once") == "allow"
    assert _parse_permission_response("session") == "allow_session"
    assert _parse_permission_response("always") == "allow_always"
    assert _parse_permission_response("deny") == "deny"
    assert _parse_permission_response("deny session") == "deny_session"
    assert _parse_permission_response("never") == "deny_always"
    assert _parse_permission_response("wat") == "deny"
