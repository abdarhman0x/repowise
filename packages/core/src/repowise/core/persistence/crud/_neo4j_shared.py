"""Shared Neo4j driver, session, and schema helpers for graph CRUD."""

from __future__ import annotations

import asyncio
from typing import Any

from ..graph_database import get_neo4j_config
from ..models import GraphNode

NEO4J_BATCH = 200

_driver: Any = None
_driver_loop: asyncio.AbstractEventLoop | None = None
_schema_ready = False


async def _abandon_driver() -> None:
    """Drop the cached driver when it is tied to a different or closed loop.

    The Neo4j async driver binds sockets/futures to the event loop that created
    it. The CLI bridges Click sync code with repeated ``asyncio.run()`` calls,
    so a driver created in one run must not be reused in the next.
    Closing across loops (or on a closed loop) is unsafe — discard instead.
    """
    global _driver, _driver_loop
    old_driver = _driver
    old_loop = _driver_loop
    _driver = None
    _driver_loop = None
    if old_driver is None:
        return
    try:
        current = asyncio.get_running_loop()
    except RuntimeError:
        return
    # Only close when we are still on the driver's original loop.
    if old_loop is current and not current.is_closed():
        try:
            await old_driver.close()
        except Exception:
            pass


async def get_neo4j_driver() -> Any:
    global _driver, _driver_loop
    loop = asyncio.get_running_loop()
    if _driver is not None:
        if _driver_loop is loop:
            return _driver
        await _abandon_driver()
    try:
        from neo4j import AsyncGraphDatabase
    except ImportError as exc:
        raise ImportError(
            "Neo4j graph backend requires the optional 'neo4j' extra. "
            "Install with: pip install 'repowise[neo4j]'"
        ) from exc
    config = get_neo4j_config()
    _driver = AsyncGraphDatabase.driver(
        config.uri,
        auth=(config.user, config.password),
    )
    _driver_loop = loop
    return _driver


async def neo4j_session() -> Any:
    driver = await get_neo4j_driver()
    return driver.session(database=get_neo4j_config().database)


async def ensure_neo4j_schema() -> None:
    global _schema_ready
    if _schema_ready:
        return
    async with await neo4j_session() as session:
        await session.run(
            "CREATE CONSTRAINT repowise_graph_node IF NOT EXISTS "
            "FOR (n:RepoWiseGraphNode) REQUIRE (n.repository_id, n.node_id) IS UNIQUE"
        )
        await session.run(
            "CREATE CONSTRAINT repowise_graph_metric IF NOT EXISTS "
            "FOR (m:RepoWiseGraphMetric) REQUIRE (m.repository_id, m.node_id) IS UNIQUE"
        )
        await session.run(
            "CREATE CONSTRAINT repowise_kg_layer IF NOT EXISTS "
            "FOR (l:RepoWiseKGLayer) REQUIRE (l.repository_id, l.layer_id) IS UNIQUE"
        )
        await session.run(
            "CREATE CONSTRAINT repowise_kg_tour IF NOT EXISTS "
            "FOR (t:RepoWiseKGTourStep) REQUIRE (t.repository_id, t.step_order) IS UNIQUE"
        )
        await session.run(
            "CREATE CONSTRAINT repowise_kg_project IF NOT EXISTS "
            "FOR (p:RepoWiseKGProjectMeta) REQUIRE p.repository_id IS UNIQUE"
        )
        await session.run(
            "CREATE CONSTRAINT repowise_kg_node_meta IF NOT EXISTS "
            "FOR (m:RepoWiseKGNodeMeta) REQUIRE (m.repository_id, m.node_id) IS UNIQUE"
        )
    _schema_ready = True


async def close_neo4j_driver() -> None:
    global _driver, _driver_loop, _schema_ready
    if _driver is None:
        _schema_ready = False
        return
    old_driver = _driver
    old_loop = _driver_loop
    _driver = None
    _driver_loop = None
    _schema_ready = False
    try:
        current = asyncio.get_running_loop()
    except RuntimeError:
        return
    if old_loop is current and not current.is_closed():
        try:
            await old_driver.close()
        except Exception:
            pass


def reset_neo4j_for_tests() -> None:
    """Reset cached driver state without awaiting close (tests only)."""
    global _driver, _driver_loop, _schema_ready
    _driver = None
    _driver_loop = None
    _schema_ready = False


def neo4j_node_props(repository_id: str, node_data: dict[str, Any]) -> dict[str, Any]:
    props = GraphNode.upsert_to_storage(node_data)
    props["repository_id"] = repository_id
    props.setdefault("node_id", "")
    return props
