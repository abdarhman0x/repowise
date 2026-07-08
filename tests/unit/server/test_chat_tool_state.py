"""Chat tool state wiring — workspace registry must be visible to MCP tools."""

from __future__ import annotations

from types import SimpleNamespace

import repowise.server.mcp_server as mcp_mod
from repowise.server.chat_tools import init_tool_state


def test_init_tool_state_wires_workspace_registry() -> None:
    prev = {
        "session_factory": mcp_mod._session_factory,
        "fts": mcp_mod._fts,
        "vector_store": mcp_mod._vector_store,
        "registry": mcp_mod._registry,
        "workspace_root": mcp_mod._workspace_root,
        "cross_repo_enricher": mcp_mod._cross_repo_enricher,
        "repo_path": mcp_mod._repo_path,
    }
    registry = SimpleNamespace(get_all_aliases=lambda: ["backend", "frontend"])
    enricher = object()
    try:
        init_tool_state(
            session_factory=object(),
            fts=object(),
            vector_store=object(),
            repo_path="/tmp/ws/backend",
            registry=registry,
            workspace_root="/tmp/ws",
            cross_repo_enricher=enricher,
        )
        assert mcp_mod._registry is registry
        assert mcp_mod._workspace_root == "/tmp/ws"
        assert mcp_mod._cross_repo_enricher is enricher
        assert mcp_mod._repo_path == "/tmp/ws/backend"
    finally:
        mcp_mod._session_factory = prev["session_factory"]
        mcp_mod._fts = prev["fts"]
        mcp_mod._vector_store = prev["vector_store"]
        mcp_mod._registry = prev["registry"]
        mcp_mod._workspace_root = prev["workspace_root"]
        mcp_mod._cross_repo_enricher = prev["cross_repo_enricher"]
        mcp_mod._repo_path = prev["repo_path"]


def test_init_tool_state_clears_registry_when_none() -> None:
    prev_registry = mcp_mod._registry
    mcp_mod._registry = object()
    try:
        init_tool_state(
            session_factory=object(),
            fts=object(),
            vector_store=object(),
            registry=None,
        )
        assert mcp_mod._registry is None
    finally:
        mcp_mod._registry = prev_registry
