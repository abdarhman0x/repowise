"""CRUD operations for the graph domain (repowise persistence layer).

Split out of the former monolithic ``crud.py``; ``crud/__init__.py`` re-exports
every public name, so existing imports are unaffected.

Public functions dispatch through :func:`dispatch_graph` so graph data can
live in SQL (default) or Neo4j without changing callers.
"""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..graph_dispatch import dispatch_graph
from ..models import (
    GraphEdge,
    GraphMetric,
    GraphNode,
    GraphNodeMembership,
    _new_uuid,
)
from ._neo4j_shared import (
    NEO4J_BATCH,
    ensure_neo4j_schema,
    neo4j_node_props,
    neo4j_session,
)
from ._shared import _BATCH_SIZE, _batch_upsert_keyed

# ---------------------------------------------------------------------------
# Graph CRUD (batch) — SQL implementations
# ---------------------------------------------------------------------------

_METRIC_FIELDS = ("pagerank", "betweenness", "community_id", "in_degree", "out_degree")


def _update_graph_node(existing: GraphNode, node_data: dict) -> None:
    for key, val in node_data.items():
        if key not in ("id", "repository_id", "created_at") and hasattr(existing, key):
            setattr(existing, key, val)


def _update_graph_edge(existing: GraphEdge, edge_data: dict) -> None:
    imported = edge_data.get("imported_names_json")
    if imported is not None:
        existing.imported_names_json = imported
    confidence = edge_data.get("confidence")
    if confidence is not None:
        existing.confidence = confidence


def _update_graph_metric(existing: GraphMetric, m: dict) -> None:
    for key in _METRIC_FIELDS:
        if key in m:
            setattr(existing, key, m[key])


_MEMBERSHIP_FIELDS = ("node_type", "scc_id", "scc_size", "symbol_community_id")


def _update_graph_node_membership(existing: GraphNodeMembership, m: dict) -> None:
    for key in _MEMBERSHIP_FIELDS:
        if key in m:
            setattr(existing, key, m[key])


async def _sql_batch_upsert_graph_nodes(
    session: AsyncSession,
    repository_id: str,
    nodes: list[dict],
) -> None:
    await _batch_upsert_keyed(
        session,
        GraphNode,
        nodes,
        prefilter=(GraphNode.repository_id == repository_id,),
        item_key_fn=lambda n: n.get("node_id", ""),
        row_key_fn=lambda row: row.node_id,
        update_fn=_update_graph_node,
        insert_fn=lambda n: GraphNode(
            id=_new_uuid(),
            repository_id=repository_id,
            **{k: v for k, v in n.items() if k not in ("id", "repository_id")},
        ),
    )


async def batch_upsert_graph_nodes(
    session: AsyncSession,
    repository_id: str,
    nodes: list[dict],
) -> None:
    """Upsert graph nodes for a repository in batches of up to 500."""
    await dispatch_graph(session, _sql_batch_upsert_graph_nodes, _neo4j_batch_upsert_graph_nodes, repository_id, nodes)


async def _sql_batch_upsert_graph_edges(
    session: AsyncSession,
    repository_id: str,
    edges: list[dict],
) -> None:
    await _batch_upsert_keyed(
        session,
        GraphEdge,
        edges,
        prefilter=(GraphEdge.repository_id == repository_id,),
        item_key_fn=lambda e: (
            e.get("source_node_id", ""),
            e.get("target_node_id", ""),
            e.get("edge_type", "imports"),
        ),
        row_key_fn=lambda row: (row.source_node_id, row.target_node_id, row.edge_type),
        update_fn=_update_graph_edge,
        insert_fn=lambda e: GraphEdge(
            id=_new_uuid(),
            repository_id=repository_id,
            source_node_id=e.get("source_node_id", ""),
            target_node_id=e.get("target_node_id", ""),
            imported_names_json=e.get("imported_names_json", "[]"),
            edge_type=e.get("edge_type", "imports"),
            confidence=e.get("confidence", 1.0),
        ),
    )


async def batch_upsert_graph_edges(
    session: AsyncSession,
    repository_id: str,
    edges: list[dict],
) -> None:
    """Upsert graph edges for a repository."""
    await dispatch_graph(session, _sql_batch_upsert_graph_edges, _neo4j_batch_upsert_graph_edges, repository_id, edges)


async def _sql_batch_upsert_graph_metrics(
    session: AsyncSession,
    repository_id: str,
    metrics: dict[str, dict],
) -> None:
    await _batch_upsert_keyed(
        session,
        GraphMetric,
        list(metrics.items()),
        prefilter=(GraphMetric.repository_id == repository_id,),
        item_key_fn=lambda kv: kv[0],
        row_key_fn=lambda row: row.node_id,
        update_fn=lambda existing, kv: _update_graph_metric(existing, kv[1]),
        insert_fn=lambda kv: GraphMetric(
            id=_new_uuid(),
            repository_id=repository_id,
            node_id=kv[0],
            pagerank=float(kv[1].get("pagerank", 0.0)),
            betweenness=float(kv[1].get("betweenness", 0.0)),
            community_id=int(kv[1].get("community_id", 0)),
            in_degree=int(kv[1].get("in_degree", 0)),
            out_degree=int(kv[1].get("out_degree", 0)),
        ),
    )


async def batch_upsert_graph_metrics(
    session: AsyncSession,
    repository_id: str,
    metrics: dict[str, dict],
) -> None:
    """Materialize the file-level metrics snapshot into ``graph_metrics``."""
    await dispatch_graph(session, _sql_batch_upsert_graph_metrics, _neo4j_batch_upsert_graph_metrics, repository_id, metrics)


async def _sql_batch_upsert_graph_node_membership(
    session: AsyncSession,
    repository_id: str,
    membership: dict[str, dict],
) -> None:
    await _batch_upsert_keyed(
        session,
        GraphNodeMembership,
        list(membership.items()),
        prefilter=(GraphNodeMembership.repository_id == repository_id,),
        item_key_fn=lambda kv: kv[0],
        row_key_fn=lambda row: row.node_id,
        update_fn=lambda existing, kv: _update_graph_node_membership(existing, kv[1]),
        insert_fn=lambda kv: GraphNodeMembership(
            id=_new_uuid(),
            repository_id=repository_id,
            node_id=kv[0],
            node_type=str(kv[1].get("node_type", "file")),
            scc_id=(None if kv[1].get("scc_id") is None else int(kv[1]["scc_id"])),
            scc_size=int(kv[1].get("scc_size", 0)),
            symbol_community_id=(
                None
                if kv[1].get("symbol_community_id") is None
                else int(kv[1]["symbol_community_id"])
            ),
        ),
    )


async def batch_upsert_graph_node_membership(
    session: AsyncSession,
    repository_id: str,
    membership: dict[str, dict],
) -> None:
    """Materialize the SCC + symbol-community snapshot into ``graph_node_membership``."""
    await dispatch_graph(session, _sql_batch_upsert_graph_node_membership, _neo4j_batch_upsert_graph_node_membership, repository_id, membership)


async def _sql_get_scc_members(
    session: AsyncSession,
    repository_id: str,
) -> dict[int, list[str]]:
    result = await session.execute(
        select(GraphNodeMembership).where(
            GraphNodeMembership.repository_id == repository_id,
            GraphNodeMembership.scc_id.isnot(None),
        )
    )
    out: dict[int, list[str]] = {}
    for row in result.scalars().all():
        out.setdefault(int(row.scc_id), []).append(row.node_id)
    for members in out.values():
        members.sort()
    return out


async def get_scc_members(
    session: AsyncSession,
    repository_id: str,
) -> dict[int, list[str]]:
    """Read the persisted file-level cycles as ``scc_id → [node_id, ...]``."""
    return await dispatch_graph(session, _sql_get_scc_members, _neo4j_get_scc_members, repository_id)


async def _sql_get_graph_metrics(
    session: AsyncSession,
    repository_id: str,
) -> dict[str, dict]:
    result = await session.execute(
        select(GraphMetric).where(GraphMetric.repository_id == repository_id)
    )
    return {
        row.node_id: {
            "pagerank": row.pagerank,
            "betweenness": row.betweenness,
            "community_id": row.community_id,
            "in_degree": row.in_degree,
            "out_degree": row.out_degree,
        }
        for row in result.scalars().all()
    }


async def get_graph_metrics(
    session: AsyncSession,
    repository_id: str,
) -> dict[str, dict]:
    """Read the materialized ``graph_metrics`` snapshot as ``node_id → metrics``."""
    return await dispatch_graph(session, _sql_get_graph_metrics, _neo4j_get_graph_metrics, repository_id)


async def _sql_get_all_graph_nodes(
    session: AsyncSession,
    repository_id: str,
) -> list[dict]:
    result = await session.execute(
        select(GraphNode).where(GraphNode.repository_id == repository_id)
    )
    return [
        {
            "node_id": row.node_id,
            "node_type": row.node_type,
            "language": row.language,
            "symbol_count": row.symbol_count,
            "has_error": row.has_error,
            "is_test": row.is_test,
            "is_entry_point": row.is_entry_point,
            "kind": row.kind,
            "name": row.name,
            "qualified_name": row.qualified_name,
            "file_path": row.file_path,
            "start_line": row.start_line,
            "end_line": row.end_line,
            "visibility": row.visibility,
            "signature": row.signature,
            "parent_symbol_id": row.parent_symbol_id,
        }
        for row in result.scalars().all()
    ]


async def get_all_graph_nodes(
    session: AsyncSession,
    repository_id: str,
) -> list[dict]:
    """Read every persisted graph node as a list of plain dicts."""
    return await dispatch_graph(session, _sql_get_all_graph_nodes, _neo4j_get_all_graph_nodes, repository_id)


async def _sql_get_all_graph_edges(
    session: AsyncSession,
    repository_id: str,
) -> list[dict]:
    result = await session.execute(
        select(GraphEdge).where(GraphEdge.repository_id == repository_id)
    )
    edges: list[dict] = []
    for row in result.scalars().all():
        try:
            imported_names = json.loads(row.imported_names_json or "[]")
        except (ValueError, TypeError):
            imported_names = []
        edges.append(
            {
                "source_node_id": row.source_node_id,
                "target_node_id": row.target_node_id,
                "edge_type": row.edge_type,
                "confidence": row.confidence,
                "imported_names": imported_names,
            }
        )
    return edges


async def get_all_graph_edges(
    session: AsyncSession,
    repository_id: str,
) -> list[dict]:
    """Read every persisted graph edge as a list of plain dicts."""
    return await dispatch_graph(session, _sql_get_all_graph_edges, _neo4j_get_all_graph_edges, repository_id)


async def _sql_list_graph_nodes(
    session: AsyncSession,
    repository_id: str,
    *,
    node_type: str | None = None,
) -> list[GraphNode]:
    q = select(GraphNode).where(GraphNode.repository_id == repository_id)
    if node_type is not None:
        q = q.where(GraphNode.node_type == node_type)
    result = await session.execute(q)
    return list(result.scalars().all())


async def list_graph_nodes(
    session: AsyncSession,
    repository_id: str,
    *,
    node_type: str | None = None,
) -> list[GraphNode]:
    """Return graph nodes for a repository as ORM instances."""
    return await dispatch_graph(session, _sql_list_graph_nodes, _neo4j_list_graph_nodes, repository_id, node_type=node_type)


async def _sql_search_graph_nodes(
    session: AsyncSession,
    repository_id: str,
    query: str,
    *,
    limit: int = 10,
) -> list[GraphNode]:
    escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    result = await session.execute(
        select(GraphNode)
        .where(
            GraphNode.repository_id == repository_id,
            GraphNode.node_id.ilike(f"%{escaped}%"),
        )
        .order_by(GraphNode.symbol_count.desc(), GraphNode.pagerank.desc())
        .limit(limit)
    )
    return list(result.scalars().all())


async def search_graph_nodes(
    session: AsyncSession,
    repository_id: str,
    query: str,
    *,
    limit: int = 10,
) -> list[GraphNode]:
    """Search graph nodes by ``node_id`` substring (case-insensitive)."""
    return await dispatch_graph(
        session,
        _sql_search_graph_nodes,
        _neo4j_search_graph_nodes,
        repository_id,
        query,
        limit=limit,
    )


async def _sql_list_graph_edges(
    session: AsyncSession,
    repository_id: str,
) -> list[GraphEdge]:
    result = await session.execute(
        select(GraphEdge).where(GraphEdge.repository_id == repository_id)
    )
    return list(result.scalars().all())


async def list_graph_edges(
    session: AsyncSession,
    repository_id: str,
) -> list[GraphEdge]:
    """Return all graph edges for a repository as ORM instances."""
    return await dispatch_graph(session, _sql_list_graph_edges, _neo4j_list_graph_edges, repository_id)


# ---------------------------------------------------------------------------
# Graph read-side queries (Phase 5 — MCP graph tools)
# ---------------------------------------------------------------------------


async def _sql_get_graph_node(
    session: AsyncSession,
    repository_id: str,
    node_id: str,
) -> GraphNode | None:
    result = await session.execute(
        select(GraphNode).where(
            GraphNode.repository_id == repository_id,
            GraphNode.node_id == node_id,
        )
    )
    return result.scalar_one_or_none()


async def get_graph_node(
    session: AsyncSession,
    repository_id: str,
    node_id: str,
) -> GraphNode | None:
    """Look up a single GraphNode by its ``node_id`` (file path or symbol ID)."""
    return await dispatch_graph(session, _sql_get_graph_node, _neo4j_get_graph_node, repository_id, node_id)


async def _sql_get_graph_edges_for_node(
    session: AsyncSession,
    repository_id: str,
    node_id: str,
    *,
    direction: str = "both",
    edge_types: list[str] | None = None,
    limit: int = 50,
) -> list[GraphEdge]:
    results: list[GraphEdge] = []

    if direction in ("callers", "both"):
        q = select(GraphEdge).where(
            GraphEdge.repository_id == repository_id,
            GraphEdge.target_node_id == node_id,
        )
        if edge_types:
            q = q.where(GraphEdge.edge_type.in_(edge_types))
        q = q.limit(limit)
        res = await session.execute(q)
        results.extend(res.scalars().all())

    if direction in ("callees", "both"):
        q = select(GraphEdge).where(
            GraphEdge.repository_id == repository_id,
            GraphEdge.source_node_id == node_id,
        )
        if edge_types:
            q = q.where(GraphEdge.edge_type.in_(edge_types))
        q = q.limit(limit)
        res = await session.execute(q)
        results.extend(res.scalars().all())

    return results


async def get_graph_edges_for_node(
    session: AsyncSession,
    repository_id: str,
    node_id: str,
    *,
    direction: str = "both",
    edge_types: list[str] | None = None,
    limit: int = 50,
) -> list[GraphEdge]:
    """Return edges adjacent to *node_id*."""
    return await dispatch_graph(
        session,
        _sql_get_graph_edges_for_node,
        _neo4j_get_graph_edges_for_node,
        repository_id,
        node_id,
        direction=direction,
        edge_types=edge_types,
        limit=limit,
    )


async def _sql_get_graph_nodes_by_ids(
    session: AsyncSession,
    repository_id: str,
    node_ids: list[str],
) -> dict[str, GraphNode]:
    if not node_ids:
        return {}
    out: dict[str, GraphNode] = {}
    for i in range(0, len(node_ids), _BATCH_SIZE):
        batch = node_ids[i : i + _BATCH_SIZE]
        result = await session.execute(
            select(GraphNode).where(
                GraphNode.repository_id == repository_id,
                GraphNode.node_id.in_(batch),
            )
        )
        for node in result.scalars().all():
            out[node.node_id] = node
    return out


async def get_graph_nodes_by_ids(
    session: AsyncSession,
    repository_id: str,
    node_ids: list[str],
) -> dict[str, GraphNode]:
    """Batch-lookup GraphNodes by node_id. Returns ``{node_id: GraphNode}``."""
    return await dispatch_graph(session, _sql_get_graph_nodes_by_ids, _neo4j_get_graph_nodes_by_ids, repository_id, node_ids)


async def _sql_get_community_members(
    session: AsyncSession,
    repository_id: str,
    community_id: int,
    *,
    node_type: str = "file",
    limit: int = 50,
) -> list[GraphNode]:
    result = await session.execute(
        select(GraphNode)
        .where(
            GraphNode.repository_id == repository_id,
            GraphNode.node_type == node_type,
            GraphNode.community_id == community_id,
        )
        .order_by(GraphNode.pagerank.desc())
        .limit(limit)
    )
    return list(result.scalars().all())


async def get_community_members(
    session: AsyncSession,
    repository_id: str,
    community_id: int,
    *,
    node_type: str = "file",
    limit: int = 50,
) -> list[GraphNode]:
    """Return all nodes in a community, ordered by PageRank descending."""
    return await dispatch_graph(
        session,
        _sql_get_community_members,
        _neo4j_get_community_members,
        repository_id,
        community_id,
        node_type=node_type,
        limit=limit,
    )


async def _sql_get_all_file_metrics(
    session: AsyncSession,
    repository_id: str,
) -> list[GraphNode]:
    result = await session.execute(
        select(GraphNode).where(
            GraphNode.repository_id == repository_id,
            GraphNode.node_type == "file",
        )
    )
    return list(result.scalars().all())


async def get_all_file_metrics(
    session: AsyncSession,
    repository_id: str,
) -> list[GraphNode]:
    """Return all file-type GraphNodes (for percentile computation)."""
    return await dispatch_graph(session, _sql_get_all_file_metrics, _neo4j_get_all_file_metrics, repository_id)


async def _sql_get_cross_community_edges(
    session: AsyncSession,
    repository_id: str,
    community_id: int,
) -> list[dict]:
    target_node = GraphNode.__table__.alias("tn")
    source_node = GraphNode.__table__.alias("sn")

    q = (
        select(
            target_node.c.community_id.label("target_community_id"),
            func.count().label("edge_count"),
        )
        .select_from(GraphEdge.__table__)
        .join(
            source_node,
            (GraphEdge.__table__.c.source_node_id == source_node.c.node_id)
            & (GraphEdge.__table__.c.repository_id == source_node.c.repository_id),
        )
        .join(
            target_node,
            (GraphEdge.__table__.c.target_node_id == target_node.c.node_id)
            & (GraphEdge.__table__.c.repository_id == target_node.c.repository_id),
        )
        .where(
            GraphEdge.__table__.c.repository_id == repository_id,
            source_node.c.community_id == community_id,
            target_node.c.community_id != community_id,
            source_node.c.node_type == "file",
            target_node.c.node_type == "file",
        )
        .group_by(target_node.c.community_id)
        .order_by(func.count().desc())
    )
    result = await session.execute(q)
    return [
        {"target_community_id": row.target_community_id, "edge_count": row.edge_count}
        for row in result.all()
    ]


async def get_cross_community_edges(
    session: AsyncSession,
    repository_id: str,
    community_id: int,
) -> list[dict]:
    """Count edges crossing from *community_id* to other communities."""
    return await dispatch_graph(session, _sql_get_cross_community_edges, _neo4j_get_cross_community_edges, repository_id, community_id)


async def _sql_get_top_entry_points(
    session: AsyncSession,
    repository_id: str,
    *,
    min_score: float = 0.3,
    limit: int = 20,
) -> list[GraphNode]:
    result = await session.execute(
        select(GraphNode).where(
            GraphNode.repository_id == repository_id,
            GraphNode.node_type == "symbol",
        )
    )
    all_symbols = result.scalars().all()

    scored: list[tuple[float, GraphNode]] = []
    for node in all_symbols:
        try:
            meta = json.loads(node.community_meta_json or "{}")
        except (json.JSONDecodeError, TypeError):
            continue
        score = meta.get("entry_point_score")
        if score is not None and score >= min_score:
            scored.append((score, node))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [node for _, node in scored[:limit]]


async def get_top_entry_points(
    session: AsyncSession,
    repository_id: str,
    *,
    min_score: float = 0.3,
    limit: int = 20,
) -> list[GraphNode]:
    """Return symbol nodes with stored entry_point_score >= *min_score*."""
    return await dispatch_graph(
        session,
        _sql_get_top_entry_points,
        _neo4j_get_top_entry_points,
        repository_id,
        min_score=min_score,
        limit=limit,
    )


async def _sql_get_node_degree_counts(
    session: AsyncSession,
    repository_id: str,
    node_id: str,
) -> dict[str, int]:
    in_result = await session.execute(
        select(func.count())
        .select_from(GraphEdge)
        .where(
            GraphEdge.repository_id == repository_id,
            GraphEdge.target_node_id == node_id,
        )
    )
    out_result = await session.execute(
        select(func.count())
        .select_from(GraphEdge)
        .where(
            GraphEdge.repository_id == repository_id,
            GraphEdge.source_node_id == node_id,
        )
    )
    return {
        "in_degree": in_result.scalar() or 0,
        "out_degree": out_result.scalar() or 0,
    }


async def get_node_degree_counts(
    session: AsyncSession,
    repository_id: str,
    node_id: str,
) -> dict[str, int]:
    """Return in-degree and out-degree for a node from edge counts."""
    return await dispatch_graph(session, _sql_get_node_degree_counts, _neo4j_get_node_degree_counts, repository_id, node_id)


# ---------------------------------------------------------------------------
# Graph CRUD — Neo4j implementations
# ---------------------------------------------------------------------------

async def _neo4j_batch_upsert_graph_nodes(
    session: AsyncSession,
    repository_id: str,
    nodes: list[dict],
) -> None:
    await ensure_neo4j_schema()
    if not nodes:
        return
    async with await neo4j_session() as neo_session:
        for i in range(0, len(nodes), NEO4J_BATCH):
            batch = nodes[i : i + NEO4J_BATCH]
            await neo_session.run(
                """
                UNWIND $nodes AS row
                MERGE (n:RepoWiseGraphNode {
                    repository_id: $repository_id,
                    node_id: row.node_id
                })
                SET n += row
                """,
                repository_id=repository_id,
                nodes=[neo4j_node_props(repository_id, n) for n in batch],
            )

async def _neo4j_batch_upsert_graph_edges(
    session: AsyncSession,
    repository_id: str,
    edges: list[dict],
) -> None:
    await ensure_neo4j_schema()
    if not edges:
        return
    async with await neo4j_session() as neo_session:
        for i in range(0, len(edges), NEO4J_BATCH):
            batch = edges[i : i + NEO4J_BATCH]
            await neo_session.run(
                """
                UNWIND $edges AS row
                MERGE (s:RepoWiseGraphNode {
                    repository_id: $repository_id,
                    node_id: row.source_node_id
                })
                MERGE (t:RepoWiseGraphNode {
                    repository_id: $repository_id,
                    node_id: row.target_node_id
                })
                MERGE (s)-[r:GRAPH_EDGE {
                    repository_id: $repository_id,
                    edge_type: row.edge_type
                }]->(t)
                SET r.source_node_id = row.source_node_id,
                    r.target_node_id = row.target_node_id,
                    r.imported_names_json = coalesce(row.imported_names_json, '[]'),
                    r.confidence = coalesce(row.confidence, 1.0)
                """,
                repository_id=repository_id,
                edges=[
                    {
                        "source_node_id": e.get("source_node_id", ""),
                        "target_node_id": e.get("target_node_id", ""),
                        "edge_type": e.get("edge_type", "imports"),
                        "imported_names_json": e.get("imported_names_json", "[]"),
                        "confidence": float(e.get("confidence", 1.0)),
                    }
                    for e in batch
                ],
            )

async def _neo4j_batch_upsert_graph_metrics(
    session: AsyncSession,
    repository_id: str,
    metrics: dict[str, dict],
) -> None:
    await ensure_neo4j_schema()
    if not metrics:
        return
    rows = [
        {
            "node_id": node_id,
            "pagerank": float(data.get("pagerank", 0.0)),
            "betweenness": float(data.get("betweenness", 0.0)),
            "community_id": int(data.get("community_id", 0)),
            "in_degree": int(data.get("in_degree", 0)),
            "out_degree": int(data.get("out_degree", 0)),
        }
        for node_id, data in metrics.items()
    ]
    async with await neo4j_session() as neo_session:
        await neo_session.run(
            """
            UNWIND $rows AS row
            MERGE (m:RepoWiseGraphMetric {
                repository_id: $repository_id,
                node_id: row.node_id
            })
            SET m += row
            """,
            repository_id=repository_id,
            rows=rows,
        )

async def _neo4j_batch_upsert_graph_node_membership(
    session: AsyncSession,
    repository_id: str,
    membership: dict[str, dict],
) -> None:
    await ensure_neo4j_schema()
    if not membership:
        return
    rows = [
        {
            "node_id": node_id,
            "node_type": str(data.get("node_type", "file")),
            "scc_id": data.get("scc_id"),
            "scc_size": int(data.get("scc_size", 0)),
            "symbol_community_id": data.get("symbol_community_id"),
        }
        for node_id, data in membership.items()
    ]
    async with await neo4j_session() as neo_session:
        await neo_session.run(
            """
            UNWIND $rows AS row
            MERGE (n:RepoWiseGraphNode {
                repository_id: $repository_id,
                node_id: row.node_id
            })
            SET n.membership_node_type = row.node_type,
                n.scc_id = row.scc_id,
                n.scc_size = row.scc_size,
                n.symbol_community_id = row.symbol_community_id
            """,
            repository_id=repository_id,
            rows=rows,
        )

async def _neo4j_get_scc_members(
    session: AsyncSession,
    repository_id: str,
) -> dict[int, list[str]]:
    await ensure_neo4j_schema()
    async with await neo4j_session() as neo_session:
        result = await neo_session.run(
            """
            MATCH (n:RepoWiseGraphNode {repository_id: $repository_id})
            WHERE n.scc_id IS NOT NULL
            RETURN n.scc_id AS scc_id, n.node_id AS node_id
            ORDER BY scc_id, node_id
            """,
            repository_id=repository_id,
        )
        out: dict[int, list[str]] = {}
        async for record in result:
            out.setdefault(int(record["scc_id"]), []).append(record["node_id"])
        return out

async def _neo4j_get_graph_metrics(
    session: AsyncSession,
    repository_id: str,
) -> dict[str, dict]:
    await ensure_neo4j_schema()
    async with await neo4j_session() as neo_session:
        result = await neo_session.run(
            """
            MATCH (m:RepoWiseGraphMetric {repository_id: $repository_id})
            RETURN m.node_id AS node_id, m.pagerank AS pagerank,
                   m.betweenness AS betweenness, m.community_id AS community_id,
                   m.in_degree AS in_degree, m.out_degree AS out_degree
            """,
            repository_id=repository_id,
        )
        return {
            record["node_id"]: {
                "pagerank": float(record["pagerank"] or 0.0),
                "betweenness": float(record["betweenness"] or 0.0),
                "community_id": int(record["community_id"] or 0),
                "in_degree": int(record["in_degree"] or 0),
                "out_degree": int(record["out_degree"] or 0),
            }
            async for record in result
        }

async def _neo4j_fetch_nodes(
    repository_id: str,
    where: str = "",
    params: dict[str, Any] | None = None,
) -> list[GraphNode]:
    await ensure_neo4j_schema()
    params = {"repository_id": repository_id, **(params or {})}
    filter_clause = where.strip()
    if filter_clause.upper().startswith("AND "):
        filter_clause = filter_clause[4:].strip()
    query = "MATCH (n:RepoWiseGraphNode {repository_id: $repository_id})"
    if filter_clause:
        query += f" WHERE {filter_clause}"
    query += " RETURN properties(n) AS props"
    async with await neo4j_session() as neo_session:
        result = await neo_session.run(query, **params)
        nodes: list[GraphNode] = []
        async for record in result:
            props = dict(record["props"])
            nodes.append(GraphNode.from_storage(repository_id, props))
        return nodes

async def _neo4j_get_all_graph_nodes(
    session: AsyncSession,
    repository_id: str,
) -> list[dict]:
    nodes = await _neo4j_fetch_nodes(repository_id)
    return [
        {
            "node_id": n.node_id,
            "node_type": n.node_type,
            "language": n.language,
            "symbol_count": n.symbol_count,
            "has_error": n.has_error,
            "is_test": n.is_test,
            "is_entry_point": n.is_entry_point,
            "kind": n.kind,
            "name": n.name,
            "qualified_name": n.qualified_name,
            "file_path": n.file_path,
            "start_line": n.start_line,
            "end_line": n.end_line,
            "visibility": n.visibility,
            "signature": n.signature,
            "parent_symbol_id": n.parent_symbol_id,
        }
        for n in nodes
    ]

async def _neo4j_get_all_graph_edges(
    session: AsyncSession,
    repository_id: str,
) -> list[dict]:
    await ensure_neo4j_schema()
    async with await neo4j_session() as neo_session:
        result = await neo_session.run(
            """
            MATCH (:RepoWiseGraphNode {repository_id: $repository_id})
                  -[r:GRAPH_EDGE {repository_id: $repository_id}]->
                  (:RepoWiseGraphNode {repository_id: $repository_id})
            RETURN r.source_node_id AS source_node_id,
                   r.target_node_id AS target_node_id,
                   r.edge_type AS edge_type,
                   r.confidence AS confidence,
                   r.imported_names_json AS imported_names_json
            """,
            repository_id=repository_id,
        )
        edges: list[dict] = []
        async for record in result:
            try:
                imported_names = json.loads(record["imported_names_json"] or "[]")
            except (ValueError, TypeError):
                imported_names = []
            edges.append(
                {
                    "source_node_id": record["source_node_id"],
                    "target_node_id": record["target_node_id"],
                    "edge_type": record["edge_type"],
                    "confidence": float(record["confidence"] or 1.0),
                    "imported_names": imported_names,
                }
            )
        return edges

async def _neo4j_list_graph_nodes(
    session: AsyncSession,
    repository_id: str,
    *,
    node_type: str | None = None,
) -> list[GraphNode]:
    where = ""
    params: dict[str, Any] = {}
    if node_type is not None:
        where = "AND n.node_type = $node_type "
        params["node_type"] = node_type
    return await _neo4j_fetch_nodes(repository_id, where, params)

async def _neo4j_search_graph_nodes(
    session: AsyncSession,
    repository_id: str,
    query: str,
    *,
    limit: int = 10,
) -> list[GraphNode]:
    await ensure_neo4j_schema()
    async with await neo4j_session() as neo_session:
        result = await neo_session.run(
            """
            MATCH (n:RepoWiseGraphNode {repository_id: $repository_id})
            WHERE toLower(n.node_id) CONTAINS toLower($query)
            RETURN properties(n) AS props
            ORDER BY coalesce(n.symbol_count, 0) DESC, coalesce(n.pagerank, 0.0) DESC
            LIMIT $limit
            """,
            repository_id=repository_id,
            query=query,
            limit=limit,
        )
        return [
            GraphNode.from_storage(repository_id, dict(record["props"]))
            async for record in result
        ]

async def _neo4j_list_graph_edges(
    session: AsyncSession,
    repository_id: str,
) -> list[GraphEdge]:
    await ensure_neo4j_schema()
    async with await neo4j_session() as neo_session:
        result = await neo_session.run(
            """
            MATCH (:RepoWiseGraphNode {repository_id: $repository_id})
                  -[r:GRAPH_EDGE {repository_id: $repository_id}]->
                  (:RepoWiseGraphNode {repository_id: $repository_id})
            RETURN properties(r) AS props
            """,
            repository_id=repository_id,
        )
        edges: list[GraphEdge] = []
        async for record in result:
            edges.append(GraphEdge.from_storage(repository_id, dict(record["props"])))
        return edges

async def _neo4j_get_graph_node(
    session: AsyncSession,
    repository_id: str,
    node_id: str,
) -> GraphNode | None:
    nodes = await _neo4j_fetch_nodes(
        repository_id, "AND n.node_id = $node_id ", {"node_id": node_id}
    )
    return nodes[0] if nodes else None

async def _neo4j_get_graph_edges_for_node(
    session: AsyncSession,
    repository_id: str,
    node_id: str,
    *,
    direction: str = "both",
    edge_types: list[str] | None = None,
    limit: int = 50,
) -> list[GraphEdge]:
    await ensure_neo4j_schema()
    results: list[GraphEdge] = []
    async with await neo4j_session() as neo_session:
        if direction in ("callers", "both"):
            q = """
            MATCH (:RepoWiseGraphNode {repository_id: $repository_id, node_id: $node_id})
                  <-[r:GRAPH_EDGE {repository_id: $repository_id}]-
                  (:RepoWiseGraphNode {repository_id: $repository_id})
            """
            if edge_types:
                q += " WHERE r.edge_type IN $edge_types"
            q += " RETURN properties(r) AS props LIMIT $limit"
            result = await neo_session.run(
                q,
                repository_id=repository_id,
                node_id=node_id,
                edge_types=edge_types or [],
                limit=limit,
            )
            async for record in result:
                results.append(GraphEdge.from_storage(repository_id, dict(record["props"])))
        if direction in ("callees", "both"):
            q = """
            MATCH (:RepoWiseGraphNode {repository_id: $repository_id, node_id: $node_id})
                  -[r:GRAPH_EDGE {repository_id: $repository_id}]->
                  (:RepoWiseGraphNode {repository_id: $repository_id})
            """
            if edge_types:
                q += " WHERE r.edge_type IN $edge_types"
            q += " RETURN properties(r) AS props LIMIT $limit"
            result = await neo_session.run(
                q,
                repository_id=repository_id,
                node_id=node_id,
                edge_types=edge_types or [],
                limit=limit,
            )
            async for record in result:
                results.append(GraphEdge.from_storage(repository_id, dict(record["props"])))
    return results

async def _neo4j_get_graph_nodes_by_ids(
    session: AsyncSession,
    repository_id: str,
    node_ids: list[str],
) -> dict[str, GraphNode]:
    if not node_ids:
        return {}
    await ensure_neo4j_schema()
    out: dict[str, GraphNode] = {}
    async with await neo4j_session() as neo_session:
        for i in range(0, len(node_ids), NEO4J_BATCH):
            batch = node_ids[i : i + NEO4J_BATCH]
            result = await neo_session.run(
                """
                MATCH (n:RepoWiseGraphNode {repository_id: $repository_id})
                WHERE n.node_id IN $node_ids
                RETURN properties(n) AS props
                """,
                repository_id=repository_id,
                node_ids=batch,
            )
            async for record in result:
                node = GraphNode.from_storage(repository_id, dict(record["props"]))
                out[node.node_id] = node
    return out

async def _neo4j_get_community_members(
    session: AsyncSession,
    repository_id: str,
    community_id: int,
    *,
    node_type: str = "file",
    limit: int = 50,
) -> list[GraphNode]:
    nodes = await _neo4j_fetch_nodes(
        repository_id,
        "AND n.node_type = $node_type AND n.community_id = $community_id ",
        {"node_type": node_type, "community_id": community_id},
    )
    nodes.sort(key=lambda n: n.pagerank, reverse=True)
    return nodes[:limit]

async def _neo4j_get_all_file_metrics(
    session: AsyncSession,
    repository_id: str,
) -> list[GraphNode]:
    return await _neo4j_fetch_nodes(
        repository_id, "AND n.node_type = 'file' ", {}
    )

async def _neo4j_get_cross_community_edges(
    session: AsyncSession,
    repository_id: str,
    community_id: int,
) -> list[dict]:
    await ensure_neo4j_schema()
    async with await neo4j_session() as neo_session:
        result = await neo_session.run(
            """
            MATCH (s:RepoWiseGraphNode {repository_id: $repository_id})
                  -[r:GRAPH_EDGE {repository_id: $repository_id}]->
                  (t:RepoWiseGraphNode {repository_id: $repository_id})
            WHERE s.node_type = 'file' AND t.node_type = 'file'
              AND s.community_id = $community_id
              AND t.community_id <> $community_id
            RETURN t.community_id AS target_community_id, count(*) AS edge_count
            ORDER BY edge_count DESC
            """,
            repository_id=repository_id,
            community_id=community_id,
        )
        return [
            {
                "target_community_id": int(record["target_community_id"]),
                "edge_count": int(record["edge_count"]),
            }
            async for record in result
        ]

async def _neo4j_get_top_entry_points(
    session: AsyncSession,
    repository_id: str,
    *,
    min_score: float = 0.3,
    limit: int = 20,
) -> list[GraphNode]:
    symbols = await _neo4j_fetch_nodes(
        repository_id, "AND n.node_type = 'symbol' ", {}
    )
    scored: list[tuple[float, GraphNode]] = []
    for node in symbols:
        try:
            meta = json.loads(node.community_meta_json or "{}")
        except (json.JSONDecodeError, TypeError):
            continue
        score = meta.get("entry_point_score")
        if score is not None and score >= min_score:
            scored.append((float(score), node))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [node for _, node in scored[:limit]]

async def _neo4j_get_node_degree_counts(
    session: AsyncSession,
    repository_id: str,
    node_id: str,
) -> dict[str, int]:
    await ensure_neo4j_schema()
    async with await neo4j_session() as neo_session:
        in_result = await neo_session.run(
            """
            MATCH (:RepoWiseGraphNode {repository_id: $repository_id})
                  -[r:GRAPH_EDGE {repository_id: $repository_id}]->
                  (:RepoWiseGraphNode {repository_id: $repository_id, node_id: $node_id})
            RETURN count(r) AS c
            """,
            repository_id=repository_id,
            node_id=node_id,
        )
        out_result = await neo_session.run(
            """
            MATCH (:RepoWiseGraphNode {repository_id: $repository_id, node_id: $node_id})
                  -[r:GRAPH_EDGE {repository_id: $repository_id}]->
                  (:RepoWiseGraphNode {repository_id: $repository_id})
            RETURN count(r) AS c
            """,
            repository_id=repository_id,
            node_id=node_id,
        )
        in_rec = await in_result.single()
        out_rec = await out_result.single()
        return {
            "in_degree": int(in_rec["c"] if in_rec else 0),
            "out_degree": int(out_rec["c"] if out_rec else 0),
        }
