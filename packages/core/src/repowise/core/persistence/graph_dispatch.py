"""Route graph CRUD to SQL implementations or Neo4j CRUD helpers."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from sqlalchemy.ext.asyncio import AsyncSession

from .graph_database import use_neo4j_graph

T = TypeVar("T")


async def dispatch_graph(
    session: AsyncSession,
    sql_fn: Callable[..., Awaitable[T]],
    neo4j_fn: Callable[..., Awaitable[T]],
    *args: Any,
    **kwargs: Any,
) -> T:
    """Call *sql_fn* in SQL mode, otherwise delegate to the Neo4j CRUD helper."""
    if use_neo4j_graph():
        return await neo4j_fn(session, *args, **kwargs)
    return await sql_fn(session, *args, **kwargs)
