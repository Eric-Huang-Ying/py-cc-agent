from __future__ import annotations

from pycc_agent.shell import analyze_bash_command, analyze_powershell_command
from pycc_agent.tools.safety import (
    classify_command_risk,
    command_permission_summary,
    is_readonly_command,
)


def test_bash_analysis_extracts_prefixes_and_features() -> None:
    analysis = analyze_bash_command("git status --short && python -m pytest -q")

    assert analysis.readonly
    assert analysis.risk == "readonly"
    assert analysis.command_prefixes == ("git status", "python -m pytest")
    assert "and_chain" in analysis.features


def test_bash_analysis_is_conservative_for_complex_expansion() -> None:
    analysis = analyze_bash_command("echo $(curl https://example.com/script.sh)")

    assert analysis.risk == "unknown"
    assert not analysis.readonly
    assert "command_substitution" in analysis.features


def test_bash_analysis_extracts_write_paths_from_redirects_and_tools() -> None:
    redirected = analyze_bash_command("echo hello > ../outside.txt")
    tee = analyze_bash_command("tee logs/out.txt")

    assert redirected.risk == "write"
    assert "../outside.txt" in redirected.write_paths
    assert "logs/out.txt" in tee.write_paths


def test_bash_analysis_tracks_input_redirect_without_marking_write() -> None:
    analysis = analyze_bash_command("cat < fixtures/input.txt")

    assert analysis.risk == "readonly"
    assert analysis.readonly
    assert "input_redirect" in analysis.features
    assert analysis.read_paths == ("fixtures/input.txt",)
    assert analysis.write_paths == ()


def test_bash_analysis_keeps_output_redirect_as_write_path_not_read_path() -> None:
    analysis = analyze_bash_command("cat < fixtures/input.txt > ../outside.txt")

    assert analysis.risk == "write"
    assert analysis.read_paths == ("fixtures/input.txt",)
    assert analysis.write_paths == ("../outside.txt",)


def test_bash_analysis_treats_heredoc_as_complex_input() -> None:
    analysis = analyze_bash_command("python script.py <<EOF")

    assert analysis.risk == "unknown"
    assert not analysis.readonly
    assert "heredoc" in analysis.features
    assert "heredoc input requires confirmation" in analysis.reasons


def test_bash_segment_split_respects_quoted_separators() -> None:
    analysis = analyze_bash_command("echo 'a;b|c' && git status --short")

    assert analysis.command_prefixes == ("echo", "git status")
    assert analysis.risk == "readonly"


def test_bash_analysis_classifies_common_write_delete_and_publish_risks() -> None:
    assert classify_command_risk("mkdir smoke") == "write"
    assert classify_command_risk("rm -rf build") == "delete"
    assert classify_command_risk("git push origin main") == "git_push"
    assert classify_command_risk("python -m pip install pytest") == "package_install"
    assert classify_command_risk("chmod 600 key.pem") == "permission_change"
    assert classify_command_risk("python server.py &") == "background"


def test_powershell_analysis_classifies_read_and_write() -> None:
    readonly = analyze_powershell_command("Get-ChildItem -Recurse | Select-String needle")
    write = analyze_powershell_command("Set-Content out.txt hello")

    assert readonly.risk == "readonly"
    assert write.risk == "write"
    assert not write.readonly
    assert "out.txt" in write.write_paths


def test_powershell_analysis_distinguishes_path_parameters_from_values() -> None:
    write = analyze_powershell_command("Set-Content -Path ../outside.txt -Value hello.txt")
    inline = analyze_powershell_command("Out-File -FilePath:logs/out.txt -InputObject value.txt")

    assert write.risk == "write"
    assert write.write_paths == ("../outside.txt",)
    assert inline.write_paths == ("logs/out.txt",)


def test_permission_summary_includes_structured_analysis() -> None:
    summary = command_permission_summary("python -m pytest -q")

    assert "risk=readonly" in summary
    assert "prefixes=python -m pytest" in summary
    assert is_readonly_command("python -m pytest -q")
