"""Neighborhood-style graph views: ego, entry-points, dead-code, hot-files."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from repowise.core.persistence.crud.graph import (
    get_graph_node,
    get_graph_nodes_by_ids,
    list_graph_edges,
    list_graph_nodes,
)
from repowise.core.persistence.models import DeadCodeFinding, GitMetadata, GraphNode
from repowise.server.deps import get_db_session
from repowise.server.routers.graph._common import with_repo
from repowise.server.schemas import (
    DeadCodeGraphNodeResponse,
    DeadCodeGraphResponse,
    EgoGraphResponse,
    GitMetadataResponse,
    GraphEdgeResponse,
    GraphExportResponse,
    HotFilesGraphResponse,
    HotFilesNodeResponse,
)
from repowise.server.services.graph_views import edge_response
from repowise.server.services.node_signals import (
    EMPTY_SIGNALS,
    collect_node_signals,
    node_to_response,
    to_graph_node,
)

router = APIRouter()


@router.get("/{repo_id}/ego", response_model=EgoGraphResponse)
async def ego_graph(
    repo_id: str,
    node_id: str = Query(..., description="Center node ID"),
    hops: int = Query(2, ge=1, le=3),
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
    _repo: object = Depends(with_repo),
) -> EgoGraphResponse:
    """Return the N-hop neighborhood of a given node."""
    try:
        import networkx as nx
    except ImportError:
        raise HTTPException(status_code=501, detail="networkx not available") from None

    edges = await list_graph_edges(session, repo_id)

    graph: nx.DiGraph = nx.DiGraph()
    for e in edges:
        graph.add_edge(e.source_node_id, e.target_node_id)

    if node_id not in graph:
        if await get_graph_node(session, repo_id, node_id) is None:
            raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
        graph.add_node(node_id)

    inbound_count = graph.in_degree(node_id)
    outbound_count = graph.out_degree(node_id)

    ego: nx.DiGraph = nx.ego_graph(graph, node_id, radius=hops, undirected=True)
    ego_node_ids = set(ego.nodes())

    node_rows = list(
        (await get_graph_nodes_by_ids(session, repo_id, list(ego_node_ids))).values()
    )

    ego_edge_responses = [
        edge_response(e)
        for e in edges
        if e.source_node_id in ego_node_ids and e.target_node_id in ego_node_ids
    ]

    git_result = await session.execute(
        select(GitMetadata).where(
            GitMetadata.repository_id == repo_id,
            GitMetadata.file_path == node_id,
        )
    )
    git_row = git_result.scalar_one_or_none()
    git_meta = GitMetadataResponse.from_orm(git_row) if git_row else None

    signals = await collect_node_signals(session, repo_id, list(ego_node_ids))

    node_responses = [to_graph_node(n, signals.get(n.node_id, EMPTY_SIGNALS)) for n in node_rows]

    return EgoGraphResponse(
        nodes=node_responses,
        links=ego_edge_responses,
        center_node_id=node_id,
        center_git_meta=git_meta,
        inbound_count=inbound_count,
        outbound_count=outbound_count,
    )


@router.get("/{repo_id}/entry-points", response_model=GraphExportResponse)
async def entry_points_graph(
    repo_id: str,
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
    _repo: object = Depends(with_repo),
) -> GraphExportResponse:
    """Return the subgraph reachable within 3 hops from entry-point nodes."""
    try:
        import networkx as nx
    except ImportError:
        raise HTTPException(status_code=501, detail="networkx not available") from None

    edges = await list_graph_edges(session, repo_id)

    graph: nx.DiGraph = nx.DiGraph()
    for e in edges:
        graph.add_edge(e.source_node_id, e.target_node_id)

    entry_nodes = [n for n in await list_graph_nodes(session, repo_id) if n.is_entry_point]

    reachable: set[str] = set()
    for ep in entry_nodes:
        reachable.add(ep.node_id)
        if ep.node_id in graph:
            paths = nx.single_source_shortest_path_length(graph, ep.node_id, cutoff=3)
            reachable.update(paths.keys())

    if not reachable:
        return GraphExportResponse(nodes=[], links=[])

    nodes = list((await get_graph_nodes_by_ids(session, repo_id, list(reachable))).values())

    signals = await collect_node_signals(session, repo_id, list(reachable))

    node_responses = [to_graph_node(n, signals.get(n.node_id, EMPTY_SIGNALS)) for n in nodes]

    link_responses = [
        edge_response(e)
        for e in edges
        if e.source_node_id in reachable and e.target_node_id in reachable
    ]

    return GraphExportResponse(
        nodes=node_responses,
        links=link_responses,
        total_node_count=len(node_responses),
    )


@router.get("/{repo_id}/dead-nodes", response_model=DeadCodeGraphResponse)
async def dead_code_graph(
    repo_id: str,
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
    _repo: object = Depends(with_repo),
) -> DeadCodeGraphResponse:
    """Return dead-code nodes plus their 1-hop neighbors."""
    finding_result = await session.execute(
        select(DeadCodeFinding).where(
            DeadCodeFinding.repository_id == repo_id,
            DeadCodeFinding.status == "open",
            DeadCodeFinding.kind == "unreachable_file",
        )
    )
    findings = finding_result.scalars().all()

    if not findings:
        return DeadCodeGraphResponse(nodes=[], links=[])

    # Only consider high-confidence findings
    findings = [f for f in findings if f.confidence >= 0.85]
    if not findings:
        return DeadCodeGraphResponse(nodes=[], links=[])

    dead_paths = {f.file_path for f in findings}
    finding_map: dict[str, DeadCodeFinding] = {f.file_path: f for f in findings}

    all_candidates = list(
        (await get_graph_nodes_by_ids(session, repo_id, list(dead_paths))).values()
    )

    # Filter out false positives:
    # - Entry points and test files are never truly dead
    # - Files with incoming edges (in_degree > 0) are used
    # - Framework files (Next.js pages/layouts, alembic, routers, etc.)
    _framework_patterns = (
        "alembic/versions/",
        "__init__.py",
        "conftest.py",
        "fixtures/",
        "/app/",  # Next.js app router pages
        "/pages/",  # Next.js pages router
        "/routers/",  # FastAPI routers
        "/commands/",  # CLI commands
        "/components/ui/",  # UI component library
    )
    dead_nodes = [
        n
        for n in all_candidates
        if not n.is_entry_point
        and not n.is_test
        and not any(pat in n.node_id for pat in _framework_patterns)
    ]
    dead_node_ids = {n.node_id for n in dead_nodes}

    if not dead_node_ids:
        return DeadCodeGraphResponse(nodes=[], links=[])

    repo_edges = await list_graph_edges(session, repo_id)
    dead_id_list = list(dead_node_ids)
    dead_set = set(dead_id_list)
    all_edges = [
        e
        for e in repo_edges
        if e.source_node_id in dead_set or e.target_node_id in dead_set
    ]

    neighbor_ids: set[str] = set()
    for e in all_edges:
        neighbor_ids.add(e.source_node_id)
        neighbor_ids.add(e.target_node_id)
    neighbor_ids -= dead_node_ids

    if neighbor_ids:
        neighbor_nodes = list(
            (await get_graph_nodes_by_ids(session, repo_id, list(neighbor_ids))).values()
        )
    else:
        neighbor_nodes = []

    all_node_ids = dead_node_ids | neighbor_ids
    signals = await collect_node_signals(session, repo_id, list(all_node_ids))

    def _to_dead_node(n: GraphNode, confidence_group: str) -> DeadCodeGraphNodeResponse:
        return node_to_response(
            n,
            signals.get(n.node_id, EMPTY_SIGNALS),
            DeadCodeGraphNodeResponse,
            confidence_group=confidence_group,
        )

    node_responses: list[DeadCodeGraphNodeResponse] = []
    for n in dead_nodes:
        finding = finding_map.get(n.node_id)
        confidence = finding.confidence if finding else 0.0
        node_responses.append(_to_dead_node(n, "certain" if confidence >= 0.85 else "likely"))
    for n in neighbor_nodes:
        node_responses.append(_to_dead_node(n, "neighbor"))

    seen: set[tuple[str, str]] = set()
    link_responses: list[GraphEdgeResponse] = []
    for e in all_edges:
        key = (e.source_node_id, e.target_node_id)
        if (
            key not in seen
            and e.source_node_id in all_node_ids
            and e.target_node_id in all_node_ids
        ):
            seen.add(key)
            link_responses.append(edge_response(e))

    return DeadCodeGraphResponse(nodes=node_responses, links=link_responses)


@router.get("/{repo_id}/hot-files", response_model=HotFilesGraphResponse)
async def hot_files_graph(
    repo_id: str,
    days: int = Query(30, description="Time window in days: 7, 30, or 90"),
    limit: int = Query(25, ge=1, le=100),
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
    _repo: object = Depends(with_repo),
) -> HotFilesGraphResponse:
    """Return the most-committed files plus their 1-hop outgoing neighbors."""
    commit_col = GitMetadata.commit_count_90d if days > 30 else GitMetadata.commit_count_30d

    git_result = await session.execute(
        select(GitMetadata)
        .where(GitMetadata.repository_id == repo_id)
        .order_by(commit_col.desc())
        .limit(limit)
    )
    hot_files = git_result.scalars().all()

    if not hot_files:
        return HotFilesGraphResponse(nodes=[], links=[])

    hot_paths = {gm.file_path for gm in hot_files}
    commit_map: dict[str, int] = {
        gm.file_path: (gm.commit_count_90d if days > 30 else gm.commit_count_30d)
        for gm in hot_files
    }

    hot_nodes = list((await get_graph_nodes_by_ids(session, repo_id, list(hot_paths))).values())
    hot_node_ids = {n.node_id for n in hot_nodes}

    out_edges = [
        e
        for e in await list_graph_edges(session, repo_id)
        if e.source_node_id in hot_node_ids
    ]

    neighbor_ids = {e.target_node_id for e in out_edges} - hot_node_ids
    if neighbor_ids:
        neighbor_nodes = list(
            (await get_graph_nodes_by_ids(session, repo_id, list(neighbor_ids))).values()
        )
    else:
        neighbor_nodes = []

    all_node_ids = hot_node_ids | neighbor_ids
    signals = await collect_node_signals(session, repo_id, list(all_node_ids))

    def _to_hot_node(n: GraphNode, commit_count: int) -> HotFilesNodeResponse:
        return node_to_response(
            n,
            signals.get(n.node_id, EMPTY_SIGNALS),
            HotFilesNodeResponse,
            commit_count=commit_count,
        )

    node_responses = [_to_hot_node(n, commit_map.get(n.node_id, 0)) for n in hot_nodes] + [
        _to_hot_node(n, 0) for n in neighbor_nodes
    ]

    link_responses = [edge_response(e) for e in out_edges if e.target_node_id in all_node_ids]

    return HotFilesGraphResponse(nodes=node_responses, links=link_responses)
