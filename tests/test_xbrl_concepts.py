"""The XBRL concept list behind get_financial_facts (stockdesk.xbrl_concepts)."""

import hashlib
import json

from stockdesk.agent import graph
from stockdesk.prompts import AGENT_PROMPT_XBRL
from stockdesk.xbrl_concepts import CONCEPTS

# experiment 026's tool schemas and prompt, as they ran (commit 032f937)
XBRL_TOOLS_026_SHA256 = "3b32055ffe9fa39b1bcb7fa42b40dfebe90ecd3bae7c4e84ccbbccb7a9571f8f"
XBRL_PROMPT_026_SHA256 = "b891647337ab4f345c68056be2027200a4bbc4905af4aa712096b91cc2245b8e"


def test_snapshot_matches_the_installed_edgartools_registry():
    from edgar.standardization import get_synonym_groups  # offline: a packaged registry

    groups = get_synonym_groups()
    live = {name: groups.get_group(name).description for name in groups.list_groups()}
    assert CONCEPTS == live, "edgartools' concepts changed: re-snapshot xbrl_concepts.py"


def test_the_live_tool_lists_every_concept_with_its_meaning():
    text = graph.FACTS_TOOL["function"]["parameters"]["properties"]["concept"]["description"]
    for name, meaning in CONCEPTS.items():
        assert f"{name} ({meaning})" in text


def test_the_026_config_is_unchanged():
    tools = json.dumps(graph.XBRL_TOOLS, sort_keys=True)
    assert hashlib.sha256(tools.encode()).hexdigest() == XBRL_TOOLS_026_SHA256
    assert hashlib.sha256(AGENT_PROMPT_XBRL.encode()).hexdigest() == XBRL_PROMPT_026_SHA256
