"""Nothing waits on stdin: the CLIs and the EDGAR setup run with stdin closed.

Run in a subprocess (stdin is the null device and then closed), with a timeout, so a prompt
would fail the test instead of hanging it. No network: the paths exercised stop before any
request.
"""

import os
import subprocess
import sys

TIMEOUT_S = 60


def run(code: str, **env: str) -> subprocess.CompletedProcess[str]:
    prelude = "import os, sys; os.close(0); sys.stdin = None\n"  # no stdin at all
    return subprocess.run(
        [sys.executable, "-c", prelude + code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        env={**os.environ, **env},
    )


def test_edgar_setup_never_prompts_for_an_identity():
    # the environment has no identity of its own; ours comes from the settings
    code = (
        "os.environ.pop('EDGAR_IDENTITY', None)\n"
        "from stockdesk import config, edgar_source\n"
        "config.get_settings.cache_clear()\n"
        "s = config.get_settings().model_copy(update={'edgar_identity': 'Test test@example.com'})\n"
        "edgar_source.get_settings = lambda: s\n"
        "edgar = edgar_source._edgar()\n"
        "print(edgar.get_identity())\n"
    )
    out = run(code)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "Test test@example.com"


def test_edgar_setup_without_identity_raises_instead_of_prompting():
    code = (
        "from stockdesk import edgar_source\n"
        "try:\n"
        "    edgar_source._edgar()\n"
        "except edgar_source.EdgarNotConfigured:\n"
        "    print('not configured')\n"
    )
    out = run(code, EDGAR_IDENTITY="")
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "not configured"


def test_cli_runs_with_stdin_closed():
    code = (
        "from stockdesk import ask\n"
        "sys.exit(ask.main(['What was AMD revenue?', '--doc', 'AMD_2022_10K']))\n"
    )
    out = run(code, LLM_MODEL="")  # stops at the settings check, before any request
    assert out.returncode == 1 and "LLM_MODEL is not set" in out.stderr
    smoke = run("from stockdesk.evals import smoke\nsys.exit(smoke.main(['--help']))\n")
    assert smoke.returncode == 0 and "--file" in smoke.stdout
