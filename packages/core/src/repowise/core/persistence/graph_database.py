"""Graph persistence connection — optional Neo4j backend alongside the SQL wiki DB.

When ``REPOWISE_GRAPH_BACKEND=sql`` (default), graph rows live in the main SQL
database. When set to ``neo4j``, graph-domain CRUD uses Cypher via the shared
Neo4j driver in :mod:`crud._neo4j_shared`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

GraphBackend = Literal["sql", "neo4j"]

GRAPH_BACKEND_ENV = "REPOWISE_GRAPH_BACKEND"
NEO4J_URI_ENV = "REPOWISE_NEO4J_URI"
NEO4J_USER_ENV = "REPOWISE_NEO4J_USER"
NEO4J_PASSWORD_ENV = "REPOWISE_NEO4J_PASSWORD"
NEO4J_DATABASE_ENV = "REPOWISE_NEO4J_DATABASE"

_DEFAULT_NEO4J_URI = "bolt://localhost:7687"
_DEFAULT_NEO4J_USER = "neo4j"
_DEFAULT_NEO4J_DATABASE = "neo4j"


@dataclass(frozen=True)
class Neo4jConfig:
    uri: str
    user: str
    password: str
    database: str


def get_graph_backend() -> GraphBackend:
    """Return the configured graph backend (``sql`` by default)."""
    raw = os.environ.get(GRAPH_BACKEND_ENV, "sql").strip().lower()
    if raw in ("neo4j", "graph-neo4j"):
        return "neo4j"
    return "sql"


def use_neo4j_graph() -> bool:
    """True when graph persistence should use Neo4j instead of SQL tables."""
    return get_graph_backend() == "neo4j"


def get_neo4j_config() -> Neo4jConfig:
    """Return Neo4j connection settings from environment variables."""
    return Neo4jConfig(
        uri=os.environ.get(NEO4J_URI_ENV, _DEFAULT_NEO4J_URI).strip(),
        user=os.environ.get(NEO4J_USER_ENV, _DEFAULT_NEO4J_USER).strip(),
        password=os.environ.get(NEO4J_PASSWORD_ENV, "").strip(),
        database=os.environ.get(NEO4J_DATABASE_ENV, _DEFAULT_NEO4J_DATABASE).strip(),
    )


async def close_graph_engine() -> None:
    """Close the shared Neo4j driver."""
    from .crud._neo4j_shared import close_neo4j_driver

    await close_neo4j_driver()


def reset_graph_engine_for_tests() -> None:
    """Reset cached Neo4j driver state without awaiting close (tests only)."""
    from .crud._neo4j_shared import reset_neo4j_for_tests

    reset_neo4j_for_tests()


__all__ = [
    "GRAPH_BACKEND_ENV",
    "NEO4J_DATABASE_ENV",
    "NEO4J_PASSWORD_ENV",
    "NEO4J_URI_ENV",
    "NEO4J_USER_ENV",
    "GraphBackend",
    "Neo4jConfig",
    "close_graph_engine",
    "get_graph_backend",
    "get_neo4j_config",
    "reset_graph_engine_for_tests",
    "use_neo4j_graph",
]
