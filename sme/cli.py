"""SME command-line interface.

First pass: a single `analyze` subcommand that loads a graph from an
adapter and prints a structural report. This is the smoke test for
the adapter + topology layer. Full `run`, `compare`, `calibrate`, etc
come later when the category scoring is implemented.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import io
import json
import logging
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from sme.adapters.base import SMEAdapter
from sme.topology import TopologyAnalyzer

log = logging.getLogger("sme")


@dataclass(frozen=True)
class _AdapterSpec:
    """Allowlist registration for one adapter.

    `accepts` enumerates the constructor kwargs the adapter understands.
    Any CLI-level kwarg not in this set is silently dropped — this makes
    drop-list drift (the PR #7 class of regression) structurally
    impossible: a new CLI flag can't break an old adapter just by being
    present in the bag of kwargs.

    `rename` translates CLI-side names to constructor-side names (e.g.
    the CLI's --api-url maps to FamiliarAdapter's `base_url`).
    """

    aliases: tuple[str, ...]
    loader: Callable[[], type[SMEAdapter]]
    accepts: frozenset[str]
    rename: dict[str, str] = field(default_factory=dict)


def _ladybugdb_loader() -> type[SMEAdapter]:
    from sme.adapters.ladybugdb import LadybugDBAdapter

    return LadybugDBAdapter


def _mempalace_daemon_loader() -> type[SMEAdapter]:
    from sme.adapters.mempalace_daemon import MemPalaceDaemonAdapter

    return MemPalaceDaemonAdapter


def _mempalace_server_loader() -> type[SMEAdapter]:
    from sme.adapters.mempalace_server_adapter import MemPalaceServerAdapter

    return MemPalaceServerAdapter


def _engram_loader() -> type[SMEAdapter]:
    from sme.adapters.engram_adapter import EngramAdapter

    return EngramAdapter


def _rlm_loader() -> type[SMEAdapter]:
    from sme.adapters.rlm_adapter import RlmAdapter

    return RlmAdapter


def _longhand_loader() -> type[SMEAdapter]:
    from sme.adapters.longhand import LonghandAdapter

    return LonghandAdapter


def _mcp_memory_service_loader() -> type[SMEAdapter]:
    from sme.adapters.mcp_memory_service import McpMemoryServiceAdapter

    return McpMemoryServiceAdapter


def _postgres_ingest_loader() -> type[SMEAdapter]:
    from sme.adapters.postgres_ingest import PostgresIngestAdapter

    return PostgresIngestAdapter


def _familiar_loader() -> type[SMEAdapter]:
    from sme.adapters.familiar import FamiliarAdapter

    return FamiliarAdapter


def _mempalace_loader() -> type[SMEAdapter]:
    from sme.adapters.mempalace import MemPalaceAdapter

    return MemPalaceAdapter


def _flat_loader() -> type[SMEAdapter]:
    from sme.adapters.flat_baseline import FlatBaselineAdapter

    return FlatBaselineAdapter


def _full_context_loader() -> type[SMEAdapter]:
    from sme.conditions.full_context import FullContextAdapter

    return FullContextAdapter


def _omega_loader() -> type[SMEAdapter]:
    from sme.adapters.omega import OmegaAdapter

    return OmegaAdapter


def _hindsight_loader() -> type[SMEAdapter]:
    from sme.adapters.hindsight import HindsightAdapter

    return HindsightAdapter


def _mem0_loader() -> type[SMEAdapter]:
    from sme.adapters.mem0 import Mem0Adapter

    return Mem0Adapter


def _karpathy_compiled_loader() -> type[SMEAdapter]:
    from sme.conditions.karpathy_compiled import KarpathyCompiledAdapter

    return KarpathyCompiledAdapter


def _random_retrieval_loader() -> type[SMEAdapter]:
    from sme.adapters.random_retrieval import RandomRetrievalAdapter

    return RandomRetrievalAdapter


def _oracle_retrieval_loader() -> type[SMEAdapter]:
    from sme.adapters.oracle_retrieval import OracleRetrievalAdapter

    return OracleRetrievalAdapter


def _good_dog_graph_loader() -> type[SMEAdapter]:
    from sme.adapters.good_dog_graph import GoodDogGraphAdapter

    return GoodDogGraphAdapter


def _ai_memory_loader() -> type[SMEAdapter]:
    from sme.adapters.ai_memory import AiMemoryAdapter

    return AiMemoryAdapter


def _agentmemory_loader() -> type[SMEAdapter]:
    from sme.adapters.agentmemory import AgentMemoryAdapter

    return AgentMemoryAdapter


_ADAPTER_REGISTRY: tuple[_AdapterSpec, ...] = (
    _AdapterSpec(
        aliases=("ladybugdb", "ladybug"),
        loader=_ladybugdb_loader,
        accepts=frozenset(
            {
                "db_path",
                "read_only",
                "buffer_pool_size",
                "include_node_tables",
                "include_edge_tables",
                "auto_discover",
                "skip_infrastructure",
                "api_url",
                "default_query_mode",
                "api_timeout",
            }
        ),
    ),
    _AdapterSpec(
        aliases=("mempalace-daemon", "mempalace_daemon"),
        loader=_mempalace_daemon_loader,
        accepts=frozenset(
            {
                "api_url",
                "api_key",
                "env_file",
                "kind",
                "api_timeout",
                "prefer_graph_endpoint",
                "read_only",
                # #140 — age-fused endpoint selection + candidate-pool strategy
                "search_endpoint",
                "candidate_strategy",
                # #147 — real-KG structural measurement (Cat 4/5/8)
                "graph_kg_only",
                "graph_limit",
            }
        ),
    ),
    _AdapterSpec(
        aliases=("mempalace-server", "mempalace_server", "mp-server"),
        loader=_mempalace_server_loader,
        accepts=frozenset(
            {
                "api_url",
                "api_key",
                "tenant",
                "wing",
                "room",
                "n_results",
                "max_distance",
                "api_timeout",
                "reset_before_ingest",
                "kg_entity_limit",
                "read_only",
            }
        ),
    ),
    _AdapterSpec(
        aliases=("engram", "engram-ts"),
        loader=_engram_loader,
        accepts=frozenset(
            {
                "engram_path",
                "node_bin",
                "db_path",
                "n_results",
                "include_graph",
                "importance",
                "reset_before_ingest",
                "startup_timeout",
                "call_timeout",
                "read_only",
            }
        ),
    ),
    _AdapterSpec(
        aliases=("rlm",),
        loader=_rlm_loader,
        accepts=frozenset(
            {
                "api_url",
                "api_key",
                "backend",
                "backend_kwargs",
                "environment",
                "verbose",
                "kind",
                "timeout_s",
            }
        ),
    ),
    _AdapterSpec(
        aliases=("mcp-memory-service", "mcp_memory_service"),
        loader=_mcp_memory_service_loader,
        accepts=frozenset({"api_url", "api_key", "n_results", "timeout_s"}),
    ),
    _AdapterSpec(
        aliases=("longhand",),
        loader=_longhand_loader,
        accepts=frozenset(
            {
                "bin_path",
                "home_dir",
                "n_results",
                "timeout_s",
                "project",
            }
        ),
    ),
    _AdapterSpec(
        aliases=("postgres-ingest", "postgres_ingest", "postgres"),
        loader=_postgres_ingest_loader,
        accepts=frozenset(
            {
                "dsn",
                "table_name",
                "n_results",
                "mempalace_path",
                "read_only",
            }
        ),
    ),
    _AdapterSpec(
        aliases=("familiar",),
        loader=_familiar_loader,
        accepts=frozenset(
            {
                "base_url",
                "timeout_s",
                "mock_inference",
                "opener",
            }
        ),
        rename={"api_url": "base_url"},
    ),
    _AdapterSpec(
        aliases=("mempalace",),
        loader=_mempalace_loader,
        accepts=frozenset(
            {
                "db_path",
                "read_only",
                "kg_path",
                "collection_name",
                "include_kg",
                "include_drawers",
                "max_drawer_nodes",
            }
        ),
    ),
    _AdapterSpec(
        aliases=("flat", "flat_baseline"),
        loader=_flat_loader,
        accepts=frozenset(
            {
                "db_path",
                "read_only",
                "collection_name",
                "n_results",
            }
        ),
    ),
    _AdapterSpec(
        aliases=("full-context", "full_context"),
        loader=_full_context_loader,
        accepts=frozenset({"vault_dir", "read_only"}),
        rename={"db_path": "vault_dir"},
    ),
    _AdapterSpec(
        aliases=("omega",),
        loader=_omega_loader,
        accepts=frozenset(
            {
                "omega_home",
                "db_path",
                "default_memory_type",
                "n_results",
                "read_only",
            }
        ),
    ),
    _AdapterSpec(
        aliases=("hindsight",),
        loader=_hindsight_loader,
        accepts=frozenset(
            {
                "base_url",
                "bank_id",
                "api_key",
                "n_results",
                "use_reflect",
                "api_timeout",
                "read_only",
            }
        ),
        rename={"api_url": "base_url"},
    ),
    _AdapterSpec(
        aliases=("mem0", "mem0_oss"),
        loader=_mem0_loader,
        accepts=frozenset(
            {
                "config",
                "user_id",
                "n_results",
                "memory",
                "read_only",
            }
        ),
    ),
    _AdapterSpec(
        aliases=("karpathy-compiled", "karpathy_compiled"),
        loader=_karpathy_compiled_loader,
        accepts=frozenset({"compiled_dir", "include_wiki"}),
        rename={"db_path": "compiled_dir"},
    ),
    _AdapterSpec(
        aliases=("random", "random-retrieval", "random_retrieval"),
        loader=_random_retrieval_loader,
        accepts=frozenset({"seed", "n_results"}),
    ),
    _AdapterSpec(
        aliases=("oracle", "oracle-retrieval", "oracle_retrieval"),
        loader=_oracle_retrieval_loader,
        accepts=frozenset({"questions"}),
    ),
    _AdapterSpec(
        aliases=("good-dog-graph", "good_dog_graph", "good-dog"),
        loader=_good_dog_graph_loader,
        accepts=frozenset({"vault_dir", "n_results", "read_only"}),
        rename={"db_path": "vault_dir"},
    ),
    _AdapterSpec(
        aliases=("ai-memory", "ai_memory", "aimemory"),
        loader=_ai_memory_loader,
        accepts=frozenset(
            {
                "api_url",
                "namespace",
                "tier",
                "n_results",
                "api_timeout",
                "read_only",
            }
        ),
    ),
    _AdapterSpec(
        aliases=("agentmemory", "agent-memory", "agent_memory"),
        loader=_agentmemory_loader,
        accepts=frozenset(
            {
                "api_url",
                "project",
                "n_results",
                "api_timeout",
                "include_lessons",
                "read_only",
            }
        ),
    ),
)


def _registry_by_alias() -> dict[str, _AdapterSpec]:
    out: dict[str, _AdapterSpec] = {}
    for spec in _ADAPTER_REGISTRY:
        for alias in spec.aliases:
            out[alias] = spec
    return out


def _load_adapter(name: str, **kwargs) -> SMEAdapter:
    """Build an adapter by name from the registry.

    Drops None-valued kwargs (so adapter defaults take over), applies
    each spec's rename map (CLI-side → constructor-side), then keeps
    only kwargs the adapter actually accepts. Unknown kwargs are
    silently dropped — this is the structural fix for the PR #7 class
    of drop-list drift (M0nkeyFl0wer/multipass-structural-memory-eval#20).
    """
    name = name.lower()
    spec = _registry_by_alias().get(name)
    if spec is None:
        raise SystemExit(f"unknown adapter: {name}")

    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    for src, dst in spec.rename.items():
        if src in kwargs:
            kwargs[dst] = kwargs.pop(src)
    filtered = {k: v for k, v in kwargs.items() if k in spec.accepts}

    return spec.loader()(**filtered)


def _fmt_int(n: int) -> str:
    return f"{n:,}"


def _print_report(
    health: dict,
    community: Any,
    edge_type_components: dict[str, int],
    ontology: dict,
    elapsed: dict[str, float],
    betti: Any = None,
    brokerage: Any = None,
) -> None:
    print()
    print("=" * 70)
    print(" Structural Memory Evaluation — structural analysis")
    print("=" * 70)

    print("\nGraph size")
    print(f"  nodes:                {_fmt_int(health['nodes'])}")
    print(f"  edges:                {_fmt_int(health['edges'])}")
    print(f"  components:           {_fmt_int(health['components'])}")
    print(
        f"  largest component:    {_fmt_int(health['largest_component_size'])}"
        f"  ({health['largest_component_ratio'] * 100:.1f}% of nodes)"
    )
    print(f"  isolated nodes:       {_fmt_int(health['isolated_nodes'])}")
    print(f"  avg degree:           {health['avg_degree']:.2f}")
    print(f"  max degree:           {_fmt_int(health['max_degree'])}")

    print("\nEntity type distribution")
    for et, c in list(health["entity_type_distribution"].items())[:15]:
        print(f"  {et:35s} {c:>8,}")

    print("\nEdge type distribution")
    total_edges = sum(health["edge_type_distribution"].values()) or 1
    for et, c in health["edge_type_distribution"].items():
        pct = 100 * c / total_edges
        print(f"  {et:35s} {c:>8,}   ({pct:5.1f}%)")
    print(f"\n  edge type entropy:    {health['edge_type_entropy_bits']:.2f} bits")
    print(
        "                        (higher = more diverse vocabulary; low bits indicate monoculture)"
    )

    print("\nCommunity structure (Louvain)")
    print(f"  communities:          {_fmt_int(community.count)}")
    print(f"  modularity:           {community.modularity:.3f}")
    print(
        f"  inter-community:      {_fmt_int(community.inter_community_edges)} edges  "
        f"({community.inter_community_ratio * 100:.1f}%)"
    )
    print(f"  top sizes:            {community.sizes[:10]}")

    print("\nPer-edge-type component count  (Cat 4c monoculture signal)")
    for et, n_comp in sorted(edge_type_components.items(), key=lambda kv: -kv[1])[:15]:
        print(f"  {et:35s} {n_comp:>8,}  components")

    if betti is not None:
        print("\nPersistent homology  (Cat 5 gap detection)")
        print(
            f"  component size:       {_fmt_int(betti.component_size)} nodes"
            f"  (largest connected component)"
        )
        if betti.skipped:
            print(f"  SKIPPED: {betti.skip_reason}")
        else:
            print(
                f"  Betti-0:              {betti.betti_0}"
                "   (should be 1 for a single component)"
            )
            print(
                f"  Betti-1:              {betti.betti_1}"
                "   (topological holes / H1 cycles)"
            )
            if betti.h1_bars:
                print(f"  max H1 persistence:   {betti.max_h1_persistence:.2f} hops")
                print("  top H1 bars (birth, death, persistence):")
                for b, d, p in betti.h1_bars[:10]:
                    print(f"    birth={b:5.2f}  death={d:5.2f}  persistence={p:5.2f}")
            else:
                print("  no H1 features found — graph is acyclic / tree-like")

    if brokerage is not None:
        print("\nBrokerage  (Burt structural holes — cross-community)")
        if brokerage.skipped:
            print(f"  SKIPPED: {brokerage.skip_reason}")
        else:
            print(
                f"  scope:                {brokerage.component_scope} component "
                f"({_fmt_int(brokerage.component_nodes)} nodes, "
                f"{_fmt_int(brokerage.n_communities)} communities)"
            )
            print(
                f"  cross-community nodes:{_fmt_int(brokerage.n_cross_community_brokers)}"
                "   (frontier scored; rim of every inter-community span, "
                "ranked apex is the broker)"
            )
            if brokerage.n_cross_community_brokers == 0:
                print(
                    "  no cross-community brokerage to assess — the component is a "
                    "single community (fully interwoven, or only one topic)."
                )
            else:
                # top-1 share of k even brokers is 1/k, so a genuinely dominant
                # single broker sits well above the 2-broker midpoint (0.5).
                band = (
                    "concentrated" if brokerage.concentration >= 0.66
                    else "moderate" if brokerage.concentration >= 0.4
                    else "distributed"
                )
                print(
                    f"  concentration:        {brokerage.concentration*100:.1f}% "
                    f"top-1 share  [{band}]  (Gini {brokerage.gini:.2f})"
                )
                if band == "concentrated":
                    print(
                        "                        one broker carries the graph's "
                        "cross-domain reasoning — single point of structural failure."
                    )
                print("  top brokers (low constraint = more brokerage):")
                for b in brokerage.top_brokers[:5]:
                    spans = ", ".join(b.spans_labels) or "+".join(
                        str(c) for c in b.spans_communities
                    )
                    print(
                        f"    {b.name[:30]:30s} {b.entity_type:12s} "
                        f"constraint={b.constraint:.3f}  bridges {{{spans}}}"
                    )

    if ontology.get("schema") or ontology.get("documentation"):
        print(f"\nDeclared ontology (source: {ontology.get('type', '?')})")
        for entry in ontology.get("schema") or []:
            kind = entry.get("kind", "?")
            # Known LadybugDB shapes
            if kind == "node":
                print(f"  node tables:          {', '.join(entry['tables'])}")
            elif kind == "rel":
                print(f"  rel tables:           {', '.join(entry['tables'])}")
            elif kind == "entity_edge_types":
                print("  entity_type vocab:    " + (", ".join(entry["values"]) or "<none>"))
            else:
                # Generic shape: print whatever list-valued keys are there
                for key, val in entry.items():
                    if key == "kind":
                        continue
                    if isinstance(val, list):
                        print(f"  {kind}.{key}:".ljust(24) + ", ".join(str(v) for v in val))
                    else:
                        print(f"  {kind}.{key}:".ljust(24) + str(val))

        doc = ontology.get("documentation")
        if doc:
            # Wrap to 66 cols under a "documentation:" label
            import textwrap

            print("  documentation:")
            for line in textwrap.wrap(doc, width=66):
                print(f"    {line}")

    print("\nTiming")
    for step, t in elapsed.items():
        print(f"  {step:20s} {t:>7.2f}s")
    print()


def cmd_analyze(args: argparse.Namespace) -> int:
    elapsed: dict[str, float] = {}

    adapter_kwargs: dict[str, Any] = {
        "db_path": args.db,
        "read_only": True,
        "auto_discover": args.auto_discover,
    }
    if args.node_tables:
        adapter_kwargs["include_node_tables"] = args.node_tables
    if args.edge_tables:
        adapter_kwargs["include_edge_tables"] = args.edge_tables
    if args.kg_path:
        adapter_kwargs["kg_path"] = args.kg_path
    if args.collection_name:
        adapter_kwargs["collection_name"] = args.collection_name

    t0 = time.time()
    adapter = _load_adapter(args.adapter, **adapter_kwargs)
    elapsed["open"] = time.time() - t0

    t0 = time.time()
    entities, edges = adapter.get_graph_snapshot()
    elapsed["snapshot"] = time.time() - t0
    log.info("snapshot: %d entities, %d edges", len(entities), len(edges))

    t0 = time.time()
    topo = TopologyAnalyzer(entities, edges)
    health = topo.structural_health()
    elapsed["structural_health"] = time.time() - t0

    t0 = time.time()
    community = topo.community_structure()
    elapsed["community_louvain"] = time.time() - t0

    t0 = time.time()
    etc = topo.edge_type_components()
    elapsed["edge_type_components"] = time.time() - t0

    betti = None
    if args.betti:
        t0 = time.time()
        try:
            betti = topo.betti_numbers(
                component="largest",
                max_dim=1,
                max_nodes=args.betti_max_nodes,
                subsample=args.betti_subsample,
            )
            elapsed["betti_numbers"] = time.time() - t0
        except ImportError:
            log.warning("ripser not installed — skipping Betti numbers")
            elapsed["betti_numbers"] = time.time() - t0

    brokerage = None
    if args.brokerage:
        t0 = time.time()
        brokerage = topo.brokerage(max_nodes=args.brokerage_max_nodes)
        elapsed["brokerage"] = time.time() - t0

    t0 = time.time()
    ontology = adapter.get_ontology_source()
    elapsed["ontology_source"] = time.time() - t0

    _print_report(
        health, community, etc, ontology, elapsed,
        betti=betti, brokerage=brokerage,
    )

    if args.json:
        out = {
            "health": health,
            "community": {
                "count": community.count,
                "modularity": community.modularity,
                "sizes": community.sizes,
                "inter_community_edges": community.inter_community_edges,
                "inter_community_ratio": community.inter_community_ratio,
            },
            "edge_type_components": etc,
            "ontology": ontology,
            "elapsed_seconds": elapsed,
        }
        if betti is not None:
            out["betti"] = {
                "component_size": betti.component_size,
                "betti_0": betti.betti_0,
                "betti_1": betti.betti_1,
                "max_h1_persistence": betti.max_h1_persistence,
                "h1_bars": betti.h1_bars[:50],
            }
        if brokerage is not None:
            out["brokerage"] = {
                "component_scope": brokerage.component_scope,
                "component_nodes": brokerage.component_nodes,
                "n_nodes_scored": brokerage.n_nodes_scored,
                "n_communities": brokerage.n_communities,
                "n_cross_community_brokers": brokerage.n_cross_community_brokers,
                "concentration": brokerage.concentration,
                "gini": brokerage.gini,
                "skipped": brokerage.skipped,
                "skip_reason": brokerage.skip_reason,
                "top_brokers": [
                    {
                        "node": b.node,
                        "name": b.name,
                        "entity_type": b.entity_type,
                        "constraint": b.constraint,
                        "effective_size": b.effective_size,
                        "spans_communities": b.spans_communities,
                        "spans_labels": b.spans_labels,
                        "degree": b.degree,
                    }
                    for b in brokerage.top_brokers
                ],
            }
        Path(args.json).write_text(json.dumps(out, indent=2, default=str))
        print(f"JSON report written to {args.json}")

    adapter.close()
    return 0


def cmd_cat8(args: argparse.Namespace) -> int:
    """Run Category 8 ontology coherence against a system."""

    from sme.categories.ontology_coherence import (
        ImpliedOntology,
        load_claim_library,
        score_cat8,
    )
    from sme.topology import TopologyAnalyzer

    # Load implied ontology
    implied = ImpliedOntology.load(args.implied_ontology)

    # Load adapter and pull snapshot
    adapter_kwargs: dict[str, Any] = {"read_only": True}
    if getattr(args, "db", None):
        adapter_kwargs["db_path"] = args.db
    if getattr(args, "api_url", None):
        adapter_kwargs["api_url"] = args.api_url
    if getattr(args, "api_key", None):
        adapter_kwargs["api_key"] = args.api_key
    if args.collection_name:
        adapter_kwargs["collection_name"] = args.collection_name
    if args.kg_path:
        adapter_kwargs["kg_path"] = args.kg_path
    # Cat 8 keeps the PRIMARY snapshot structural — 8a/8b vocabulary coverage
    # describes the wing/room scaffold, so it must be measured there (else 8a
    # reads a misleading 0/6 over the untyped KG). The semantic graph:kg claims
    # (hierarchical → modularity) are scored over a separately-fetched KG
    # snapshot below (#212 routing). The legacy --real-kg forces a KG-only
    # primary for back-compat; --structural-projection is the explicit scaffold
    # opt-in (and simply means "don't bother fetching the KG snapshot").
    if getattr(args, "real_kg", False):
        adapter_kwargs["graph_kg_only"] = True
        adapter_kwargs["graph_limit"] = _resolved_graph_limit(args)
    elif getattr(args, "graph_limit", None) is not None:
        adapter_kwargs["graph_limit"] = args.graph_limit
    adapter = _load_adapter(args.adapter, **adapter_kwargs)
    entities, edges = adapter.get_graph_snapshot()

    # Structural health (needed for entropy / concentration)
    topo = TopologyAnalyzer(entities, edges)
    health = topo.structural_health()

    # Optional cross-category evidence
    cat7 = None
    if args.cat7_flat or args.cat7_graph:
        cat7 = {}
        if args.cat7_flat:
            with open(args.cat7_flat) as f:
                d = json.load(f)
            cat7["flat_mean_recall"] = d.get("summary", {}).get("mean_recall")
        if args.cat7_graph:
            with open(args.cat7_graph) as f:
                d = json.load(f)
            cat7["graph_mean_recall"] = d.get("summary", {}).get("mean_recall")

    # Introspection: ask the adapter whether the system can self-report its
    # own ontology drift. Most adapters return None (no self-report surface),
    # which keeps introspection at 0.0. The MemPalace daemon adapter fetches
    # palace-daemon's GET /ontology here.
    introspection_report = None
    if not args.no_introspection:
        try:
            introspection_report = adapter.get_introspection_report()
        except Exception as e:  # pragma: no cover - defensive
            log.warning("introspection report fetch failed: %s", e)

    # Two-graph routing (#147 follow-up): claims tagged `graph: kg` (e.g.
    # hierarchical organization → modularity) must be scored over the real
    # entity→entity KG, not the structural scaffold the primary snapshot
    # carries. If any claim asks for the KG and we didn't already pull a
    # KG-only primary snapshot, fetch a second KG snapshot. Only the
    # mempalace-daemon adapter exposes graph_kg_only; others fall back to the
    # structural snapshot (and _score_claim notes the fallback).
    kg_entities = kg_edges = None
    wants_kg = any(
        (c.get("graph") or "").lower() == "kg"
        for c in (implied.structural_claims + implied.retrieval_claims)
    )
    # Skip the KG fetch when the caller explicitly opted into the scaffold-only
    # view (--structural-projection) — then graph:kg claims degrade to the
    # structural primary with a note, which is what that opt-in asked for.
    if (
        wants_kg
        and not getattr(args, "real_kg", False)
        and not getattr(args, "structural_projection", False)
    ):
        kg_kwargs = dict(adapter_kwargs)
        kg_kwargs["graph_kg_only"] = True
        kg_kwargs["graph_limit"] = _resolved_graph_limit(args)
        try:
            kg_adapter = _load_adapter(args.adapter, **kg_kwargs)
            # Only adapters that actually accept graph_kg_only give a KG view;
            # for others this returns the same structural snapshot, so guard on
            # the adapter advertising the knob.
            if getattr(kg_adapter, "graph_kg_only", False):
                kg_entities, kg_edges = kg_adapter.get_graph_snapshot()
                log.info(
                    "Cat 8 KG snapshot for graph=kg claims: %d entities, %d edges",
                    len(kg_entities),
                    len(kg_edges),
                )
            kg_adapter.close()
        except Exception as e:  # pragma: no cover - defensive
            log.warning("KG snapshot fetch failed: %s", e)
    elif getattr(args, "real_kg", False):
        # Primary snapshot is already KG-only; reuse it for graph=kg claims.
        kg_entities, kg_edges = entities, edges

    library = load_claim_library()
    report = score_cat8(
        implied,
        entities,
        edges,
        health,
        cat7_results=cat7,
        claim_library=library,
        introspection_report=introspection_report,
        kg_entities=kg_entities,
        kg_edges=kg_edges,
    )

    # Render
    print()
    print("=" * 78)
    print(f" Category 8: Ontology Coherence — {args.adapter} ({args.db})")
    print("=" * 78)
    print(f"\nImplied ontology source: {implied.source}")
    print(f"  version:                {implied.version}")
    print(f"  entity types declared:  {', '.join(implied.entity_types) or '(none)'}")
    print(f"  edge types declared:    {', '.join(implied.edge_types) or '(none)'}")
    print(f"  structural claims:      {len(implied.structural_claims)}")
    print(f"  vocabulary claims:      {len(implied.vocabulary_claims)}")
    print(f"  retrieval claims:       {len(implied.retrieval_claims)}")

    print("\n8a Type coverage")
    print(f"   declared:   {len(report.types_declared)}")
    print(f"   found:      {len(report.types_found)}  ({', '.join(report.types_found) or '—'})")
    print(f"   missing:    {len(report.types_missing)}  ({', '.join(report.types_missing) or '—'})")
    if report.types_undeclared:
        print(f"   undeclared: {len(report.types_undeclared)}  (in graph but not in ontology)")
        for t in report.types_undeclared[:10]:
            print(f"     - {t}")
    print(f"   coverage:   {report.type_coverage:.1%}")

    print("\n8b Edge vocabulary")
    print(f"   declared:   {len(report.edges_declared)}")
    print(f"   found:      {len(report.edges_found)}  ({', '.join(report.edges_found) or '—'})")
    print(f"   missing:    {len(report.edges_missing)}  ({', '.join(report.edges_missing) or '—'})")
    if report.edges_undeclared:
        print(
            f"   undeclared: {len(report.edges_undeclared)}  ({', '.join(report.edges_undeclared[:8])}{'...' if len(report.edges_undeclared) > 8 else ''})"
        )
    print(f"   coverage:   {report.edge_vocabulary_coverage:.1%}")

    print("\n8c Schema-data alignment")
    if report.entity_type_concentration:
        c = report.entity_type_concentration
        print(
            f"   top entity type:  {c['top_type']}  "
            f"({c['count']}/{c['total']} = {c['fraction']:.1%})"
        )
    print(f"   edge type entropy: {report.edge_type_entropy_bits:.2f} bits")
    if report.concentration_warning:
        print(f"   ⚠ {report.concentration_warning}")

    print("\n8d Ontology drift")
    print(f"   drift score:      {report.drift_score:.1%}")
    print(f"   declared union:   {len(report.declared_union)}")
    print(f"   effective union:  {len(report.effective_union)}")
    if report.hall_usage:
        hu = report.hall_usage
        print("\n   Hall usage (MemPalace-specific):")
        print(f"     total drawers:         {hu['total_drawers']}")
        print(
            f"     drawers with hall set: {hu['populated_count']}  ({hu['fraction_populated']:.1%})"
        )
        print(f"     declared vocabulary:   {', '.join(hu['declared_vocabulary'])}")
        if hu["distribution"]:
            print("     actual distribution:")
            for hv, c in list(hu["distribution"].items())[:10]:
                print(f"       {hv:20s} {c}")
        else:
            print("     actual distribution:   (empty — no drawers have hall set)")

    print("\n8e Claim verification")
    print(f"   tested:      {report.claims_tested}")
    print(f"   passed:      {report.claims_passed}")
    print(f"   untestable:  {report.claims_untestable}")
    print(f"   pass rate:   {report.claims_pass_rate:.1%}")
    print()
    for c in report.claims:
        marker = {
            "pass": "✓",
            "fail": "✗",
            "untestable": "?",
            "skipped": "-",
        }.get(c.status, "?")
        print(f"   {marker} [{c.status:10s}] {c.claim_id}")
        print(f'        "{c.claim_text}"')
        if c.operational_definition:
            op_short = " ".join(c.operational_definition.split())[:100]
            print(f"        op:    {op_short}")
        if c.notes:
            print(f"        note:  {c.notes}")
        if c.metrics:
            short_metrics = {
                k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.metrics.items()
            }
            print(f"        data:  {short_metrics}")
        print()

    if report.external_fit:
        ef = report.external_fit
        results = ef["audit"]["sh:result"]
        violations = [r for r in results if r["sh:resultSeverity"] == "sh:Violation"]
        infos = [r for r in results if r["sh:resultSeverity"] != "sh:Violation"]
        print("\n8f External-standard fit (auto-generated audit)")
        print(f"   reference set:    {', '.join(ef['reference_set'])}")
        print(
            f"   aligned coverage: {ef['aligned_coverage']:.1%}  "
            f"({ef['mappable_count']} cleanly mappable of "
            f"{ef['considered_terms']} declared)"
        )
        under = sorted(
            {
                a["corpus_term"]
                for a in ef["alignments"]
                if a["outcome"] == "under-specified"
            }
        )
        if under:
            print(
                f"   under-specified:  {', '.join(under)}  "
                "(one term → several standard terms)"
            )
        if ef["unaligned_types"]:
            shown = ef["unaligned_types"][:10]
            more = "..." if len(ef["unaligned_types"]) > 10 else ""
            print(
                f"   idiosyncratic:    {len(ef['unaligned_types'])}  "
                f"({', '.join(shown)}{more})"
            )
        print(
            f"   audit:            "
            f"{'CONFORMS' if ef['audit']['sh:conforms'] else 'VIOLATIONS'}  "
            f"({len(violations)} violation(s), {len(infos)} informational)"
        )
        for r in violations + infos:
            tag = "✗" if r["sh:resultSeverity"] == "sh:Violation" else "·"
            print(f"   {tag} {r['sh:resultPath']}: {r['sh:resultMessage']}")
            print(f"       [{r['provenance']}]")

    print("\nIntrospection")
    print(f"   available checks: {len(report.introspection_available)}")
    print(f"   score:            {report.introspection_score:.1%}")
    if report.introspection_available:
        for dim in report.introspection_available:
            print(f"     ✓ {dim}")
        if introspection_report:
            drift = introspection_report.get("drift") or {}
            if "drift_score" in drift:
                print(f"   self-reported drift_score: {drift['drift_score']:.1%}")
            absent = drift.get("declared_edge_types_absent")
            if absent:
                print("   declared edge types absent at KG layer: " + ", ".join(absent))
    else:
        print(
            "   (most systems have no self-report API for type drift, "
            "schema alignment, or self-testing — this is expected)"
        )

    # #147/#152 — the 8e hierarchical modularity above is computed over a
    # SAMPLED KG snapshot (limit-dependent). When the daemon has the EXACT
    # full-graph modularity cached, surface it as the publishable Cat 8 figure.
    full_stats = None
    if hasattr(adapter, "get_structural_stats"):
        try:
            full_stats = adapter.get_structural_stats()
        except Exception as e:  # pragma: no cover - defensive
            log.warning("full-graph structural stats fetch failed: %s", e)
    if full_stats and full_stats.get("modularity") is not None:
        mod = full_stats["modularity"]
        print("\nEXACT full-graph modularity (Cat 8 hierarchical — publishable)")
        print(f"   modularity:            {mod:.3f} (over the whole RELATION graph)")
        print(f"   verdict:               {'PASS' if mod > 0.5 else 'FAIL'} (threshold 0.5)")
        print(
            "   ↑ exact daemon-side Louvain over all RELATION edges; "
            "supersedes the\n   sampled 8e modularity above for publication."
        )

    if args.json:
        out = report.to_dict()
        out["full_graph_stats"] = full_stats
        Path(args.json).write_text(json.dumps(out, indent=2, default=str))
        print(f"\nJSON report written to {args.json}")

    adapter.close()
    return 0


def _load_adapter_from_args(args: argparse.Namespace) -> SMEAdapter:
    """Shared adapter construction for cat4/cat5/check."""
    db = getattr(args, "db", None)
    api_url = getattr(args, "api_url", None)
    adapter_kwargs: dict[str, Any] = {"read_only": True}
    if db:
        adapter_kwargs["db_path"] = db
    if api_url:
        adapter_kwargs["api_url"] = api_url
    for attr, key in (
        ("auto_discover", "auto_discover"),
        ("node_tables", "include_node_tables"),
        ("edge_tables", "include_edge_tables"),
        ("kg_path", "kg_path"),
        ("collection_name", "collection_name"),
        ("api_key", "api_key"),
        ("kind", "kind"),
    ):
        val = getattr(args, attr, None)
        if val:
            adapter_kwargs[key] = val
    # mock_inference is bool — explicit None means "use adapter default"
    mock = getattr(args, "mock_inference", None)
    if mock is not None:
        adapter_kwargs["mock_inference"] = mock
    timeout = getattr(args, "familiar_timeout", None)
    if timeout is not None:
        adapter_kwargs["timeout_s"] = timeout
    # #147 default flip — Cat 4/5 measure the real KG BY DEFAULT (the honest
    # graph). Only --structural-projection opts back into the wing/room/tunnel
    # scaffold. Both knobs are no-ops for non-daemon adapters (dropped by
    # _load_adapter), which expose a single graph regardless.
    if _use_real_kg(args):
        adapter_kwargs["graph_kg_only"] = True
        gl = _resolved_graph_limit(args)
        if gl is not None:
            adapter_kwargs["graph_limit"] = gl
    else:
        graph_limit = getattr(args, "graph_limit", None)
        if graph_limit is not None:
            adapter_kwargs["graph_limit"] = graph_limit
    return _load_adapter(args.adapter, **adapter_kwargs)


def _source_label(args: argparse.Namespace) -> str:
    """Display label for the data source (db path or API URL)."""
    return getattr(args, "db", None) or getattr(args, "api_url", None) or "?"


def _add_db_or_api_args(parser: argparse.ArgumentParser) -> None:
    """Add --db and --api-url to a subparser (at least one required)."""
    parser.add_argument(
        "--db",
        default=None,
        help="path to the adapter's db file (file mode). Optional when --api-url is supplied.",
    )
    parser.add_argument(
        "--api-url",
        default=None,
        metavar="URL",
        help="HTTP base URL for the graph's API (e.g. http://localhost:7740 "
        "for ladybugdb, or http://your-daemon-host:8085 for the mempalace "
        "daemon). Enables graph-snapshot queries through the API instead "
        "of opening the file — works against locked or daemon-fronted DBs.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        metavar="KEY",
        help="(mempalace-daemon) X-API-Key for the palace-daemon. "
        "Defaults to PALACE_API_KEY in ~/.config/palace-daemon/env, "
        "then to the process env var of the same name.",
    )
    parser.add_argument(
        "--kind",
        default=None,
        metavar="KIND",
        help="(mempalace-daemon) /search kind filter. Defaults to "
        "'content' (excludes Stop-hook auto-save checkpoints). Use "
        "'all' to disable, or 'checkpoint' for snapshot-only lookups.",
    )
    mock_group = parser.add_mutually_exclusive_group()
    mock_group.add_argument(
        "--mock",
        dest="mock_inference",
        action="store_true",
        default=None,
        help="(familiar) skip LLM inference, score retrieval only "
        "(default: True for Cat 1 substring-scoring determinism).",
    )
    mock_group.add_argument(
        "--no-mock",
        dest="mock_inference",
        action="store_false",
        help="(familiar) run inference; for future Cat 9 work where the model writes the answer.",
    )
    parser.add_argument(
        "--familiar-timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help="(familiar) HTTP timeout for /api/familiar/eval and /api/familiar/graph. Default 30s.",
    )
    _add_real_kg_args(parser)


# Default /graph KG sample cap for the real-KG path. The daemon-side default
# (500 entities / 1000 triples) is too small to be representative of the
# 1.92M-edge RELATION graph; 5000 is the validated working size (survives the
# CTE-bounded read without OOM).
_DEFAULT_GRAPH_LIMIT = 5000


def _add_real_kg_args(parser: argparse.ArgumentParser) -> None:
    """Cat 4/5/8 graph-substrate selection (mempalace-daemon).

    #147 made the real-KG read opt-in via --real-kg, which left a footgun: a
    PLAIN cat4/5/8 run silently measured the wing/room/tunnel structural
    scaffold (98.98% of edges on the live palace) and reported the ~0.020
    tunnel-artifact instead of the real 1.92M-edge RELATION graph — i.e. the
    default lied. This follow-up FLIPS the default: the honest real-KG
    measurement is now the default, and the old structural-projection view is
    an explicit opt-in (--structural-projection) for callers who genuinely want
    to inspect the navigation scaffold.

    Both knobs are no-ops for non-daemon adapters (they expose a single graph;
    _load_adapter drops graph_kg_only)."""
    parser.add_argument(
        "--structural-projection",
        action="store_true",
        help="(mempalace-daemon) OPT IN to the OLD behaviour — measure the "
        "wing/room/tunnel structural projection instead of the real KG. "
        "Cat 4/5/8 then describe the navigation scaffold, NOT the "
        "entity→entity RELATION graph. Default is the real KG (#147).",
    )
    parser.add_argument(
        "--real-kg",
        action="store_true",
        help="(mempalace-daemon) deprecated no-op — the real KG is now the "
        "default. Kept so existing invocations don't break; "
        "--structural-projection is the new escape hatch.",
    )
    parser.add_argument(
        "--graph-limit",
        type=int,
        default=None,
        metavar="N",
        help=f"(mempalace-daemon) /graph KG sample cap for the real-KG read "
        f"(default {_DEFAULT_GRAPH_LIMIT}). Raise for a larger RELATION-edge "
        f"sample; the daemon's CTE-bounded read survives well past this.",
    )


def _use_real_kg(args: argparse.Namespace) -> bool:
    """Resolve the graph substrate: real KG by default, structural only when
    the caller explicitly opts in via --structural-projection (#147 default
    flip). The legacy --real-kg flag is honoured but redundant."""
    return not getattr(args, "structural_projection", False)


def _resolved_graph_limit(args: argparse.Namespace) -> Optional[int]:
    """Graph-limit for the real-KG read: explicit --graph-limit wins, else the
    representative default. None under --structural-projection (the scaffold
    read doesn't need the KG sample raised)."""
    if getattr(args, "structural_projection", False):
        return getattr(args, "graph_limit", None)
    return getattr(args, "graph_limit", None) or _DEFAULT_GRAPH_LIMIT


def cmd_cat4(args: argparse.Namespace) -> int:
    """Run Category 4 (ingestion integrity) against a system."""
    from sme.categories.ingestion_integrity import (
        format_report,
        score_alias_resolution_against_gold,
        score_ingestion_integrity,
    )

    adapter = _load_adapter_from_args(args)
    entities, edges = adapter.get_graph_snapshot()
    log.info("snapshot: %d entities, %d edges", len(entities), len(edges))

    # #147 follow-up — in the real-KG path (now the DEFAULT), Cat 4's
    # monoculture metric reads the EXACT RELATION distribution (full
    # server-side aggregation), not the capped graph sample (which
    # under-counts the `other` sink + long tail, inflating entropy). Adapters
    # without the capability return None and Cat 4 counts the sampled edges.
    # Skipped under --structural-projection (the scaffold opt-out).
    edge_type_override = None
    if _use_real_kg(args) and hasattr(adapter, "get_edge_type_distribution"):
        try:
            edge_type_override = adapter.get_edge_type_distribution()
            if edge_type_override:
                log.info(
                    "Cat 4 using exact RELATION distribution: %d types, %d edges",
                    len(edge_type_override),
                    sum(edge_type_override.values()),
                )
        except Exception as e:  # pragma: no cover - defensive
            log.warning("exact edge-type distribution fetch failed: %s", e)

    report = score_ingestion_integrity(
        entities, edges, edge_type_counts_override=edge_type_override
    )

    print()
    print("=" * 70)
    print(f" {args.adapter} ({_source_label(args)})")
    print("=" * 70)
    print(format_report(report))

    bcubed = None
    if args.gold_aliases:
        bcubed = score_alias_resolution_against_gold(report, entities, args.gold_aliases)
        print()
        print("Cat 4a — Alias resolution vs gold registry (B-Cubed)")
        print("─" * 60)
        if bcubed is None:
            print(
                "  No overlap between gold-alias registry and graph "
                "entity names — nothing to score."
            )
        else:
            print(f"  Gold-aliases file:       {args.gold_aliases}")
            print(f"  Items scored:            {bcubed.n_items}")
            print(f"  B-Cubed precision:       {bcubed.precision:.3f}")
            print(f"  B-Cubed recall:          {bcubed.recall:.3f}")
            print(f"  B-Cubed F1:              {bcubed.f1:.3f}")

    if args.json:
        out = {
            "adapter": args.adapter,
            "source": _source_label(args),
            "entities": report.entities,
            "edges": report.edges,
            "unique_canonical_keys": report.unique_canonical_keys,
            "canonical_collisions": report.canonical_collisions,
            "collision_groups": [
                {
                    "canonical_key": g.canonical_key,
                    "entity_type": g.entity_type,
                    "ids": g.ids,
                    "names": g.names,
                }
                for g in report.collision_groups
            ],
            "required_field_gaps": report.required_field_gaps,
            "required_field_coverage": report.required_field_coverage,
            "gap_examples": report.gap_examples,
            "edge_type_counts": report.edge_type_counts,
            "edge_type_entropy_bits": report.edge_type_entropy_bits,
            "edge_type_entropy_normalized": report.edge_type_entropy_normalized,
            "dominant_edge_type": report.dominant_edge_type,
            "dominant_edge_type_fraction": report.dominant_edge_type_fraction,
            "per_edge_type_components": report.per_edge_type_components,
        }
        if bcubed is not None:
            out["bcubed_alias_resolution"] = {
                "gold_aliases_path": args.gold_aliases,
                "n_items": bcubed.n_items,
                "precision": bcubed.precision,
                "recall": bcubed.recall,
                "f1": bcubed.f1,
            }
        elif args.gold_aliases:
            out["bcubed_alias_resolution"] = {
                "gold_aliases_path": args.gold_aliases,
                "scored": False,
                "reason": "no overlap between gold registry and graph entity names",
            }
        Path(args.json).write_text(json.dumps(out, indent=2, default=str))
        print(f"\nJSON report written to {args.json}")

    adapter.close()
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """Run the default test suite (Cat 4 + Cat 5 + structural analyze).

    One command, three readings, unified card. Designed for daily /
    nightly use against your own graphs rather than benchmark runs.
    """
    from sme.categories.gap_detection import (
        format_report as format_cat5,
        score_gap_detection,
    )
    from sme.categories.ingestion_integrity import (
        format_report as format_cat4,
        score_ingestion_integrity,
    )

    adapter = _load_adapter_from_args(args)
    entities, edges = adapter.get_graph_snapshot()
    log.info("snapshot: %d entities, %d edges", len(entities), len(edges))

    cat4 = score_ingestion_integrity(entities, edges)
    cat5 = score_gap_detection(
        entities,
        edges,
        run_homology=not args.no_homology,
        betti_max_nodes=args.betti_max_nodes,
    )

    print()
    print("=" * 70)
    print(f" sme-eval check — {args.adapter} ({_source_label(args)})")
    print("=" * 70)
    print()
    print(format_cat4(cat4))
    print()
    print(format_cat5(cat5))

    if args.json:
        out = {
            "adapter": args.adapter,
            "source": _source_label(args),
            "cat4": {
                "entities": cat4.entities,
                "edges": cat4.edges,
                "canonical_collisions": cat4.canonical_collisions,
                "unique_canonical_keys": cat4.unique_canonical_keys,
                "required_field_gaps": cat4.required_field_gaps,
                "required_field_coverage": cat4.required_field_coverage,
                "edge_type_counts": cat4.edge_type_counts,
                "edge_type_entropy_bits": cat4.edge_type_entropy_bits,
                "edge_type_entropy_normalized": cat4.edge_type_entropy_normalized,
                "dominant_edge_type": cat4.dominant_edge_type,
                "dominant_edge_type_fraction": cat4.dominant_edge_type_fraction,
                "per_edge_type_components": cat4.per_edge_type_components,
            },
            "cat5": {
                "components": cat5.components,
                "largest_component_size": cat5.largest_component_size,
                "isolated_nodes": cat5.isolated_nodes,
                "bridges": len(cat5.bridges),
                "betti_0_largest": cat5.betti_0_largest,
                "betti_1_largest": cat5.betti_1_largest,
                "h1_max_persistence": cat5.h1_max_persistence,
                "h1_skipped": cat5.h1_skipped,
                "candidate_gaps_shown": len(cat5.candidate_gaps),
                "candidate_gaps_considered": cat5.candidate_gaps_considered,
                "flat_rarity_mode": cat5.flat_rarity_mode,
            },
        }
        Path(args.json).write_text(json.dumps(out, indent=2, default=str))
        print(f"\nJSON report written to {args.json}")

    adapter.close()
    return 0


def cmd_cat5(args: argparse.Namespace) -> int:
    """Run Category 5 (gap detection) against a system."""
    from sme.categories.gap_detection import format_report, score_gap_detection

    seeded: list[tuple[str, str]] | None = None
    if args.seeded_gaps:
        import yaml

        with open(args.seeded_gaps) as f:
            doc = yaml.safe_load(f) or {}
        raw = doc.get("missing_edges") or doc.get("seeded_missing_edges") or []
        seeded = [(pair[0], pair[1]) for pair in raw if len(pair) == 2]

    adapter_kwargs: dict[str, Any] = {
        "read_only": True,
        "auto_discover": args.auto_discover,
    }
    if getattr(args, "db", None):
        adapter_kwargs["db_path"] = args.db
    if getattr(args, "api_url", None):
        adapter_kwargs["api_url"] = args.api_url
    if getattr(args, "api_key", None):
        adapter_kwargs["api_key"] = args.api_key
    if args.node_tables:
        adapter_kwargs["include_node_tables"] = args.node_tables
    if args.edge_tables:
        adapter_kwargs["include_edge_tables"] = args.edge_tables
    if args.kg_path:
        adapter_kwargs["kg_path"] = args.kg_path
    if args.collection_name:
        adapter_kwargs["collection_name"] = args.collection_name
    # #147 default flip — Cat 5 measures the real KG (RELATION-only) BY
    # DEFAULT; --structural-projection opts back into the scaffold. Daemon
    # adapter only; dropped for others.
    if _use_real_kg(args):
        adapter_kwargs["graph_kg_only"] = True
        gl = _resolved_graph_limit(args)
        if gl is not None:
            adapter_kwargs["graph_limit"] = gl
    elif getattr(args, "graph_limit", None) is not None:
        adapter_kwargs["graph_limit"] = args.graph_limit

    adapter = _load_adapter(args.adapter, **adapter_kwargs)
    entities, edges = adapter.get_graph_snapshot()
    log.info("snapshot: %d entities, %d edges", len(entities), len(edges))

    report = score_gap_detection(
        entities,
        edges,
        seeded_missing_edges=seeded,
        run_homology=not args.no_homology,
        betti_max_nodes=args.betti_max_nodes,
        min_component_size=args.min_component_size,
        max_type_prevalence=args.max_type_prevalence,
        top_k=args.top_k,
    )

    print()
    print("=" * 70)
    print(f" {args.adapter} ({_source_label(args)})")
    print("=" * 70)
    print(format_report(report))

    # #147 — Cat 5 measures the RELATION-only graph; surface the MENTIONS
    # scaffold scale as SEPARATE context (not folded into the component/isolate
    # counts), so the operator sees what was set aside. Daemon adapter only.
    mentions_ctx = None
    if _use_real_kg(args) and hasattr(adapter, "get_mentions_context"):
        try:
            mentions_ctx = adapter.get_mentions_context()
        except Exception as e:  # pragma: no cover - defensive
            log.warning("MENTIONS context fetch failed: %s", e)
    if mentions_ctx:
        rel = mentions_ctx.get("relation_edges")
        men = mentions_ctx.get("mentions_edges")
        ents = mentions_ctx.get("entities")
        print("\nMENTIONS scaffold (context — excluded from the Cat 5 graph)")
        print("─" * 60)
        print(f"  KG entities (total):         {_fmt_int(ents) if ents is not None else '?'}")
        print(f"  RELATION edges (measured):   {_fmt_int(rel) if rel is not None else '?'}")
        print(f"  MENTIONS edges (set aside):  {_fmt_int(men) if men is not None else '?'}")
        print(
            "  MENTIONS is the Drawer→Entity inverted-index scaffold; "
            "entities reachable\n  only via MENTIONS are honest semantic-layer "
            "isolates, excluded from the\n  RELATION-only connectivity reading "
            "above (folding them in would re-swamp\n  the topology like tunnels did)."
        )

    # #147/#152 — the connectivity reading above is over a SAMPLED snapshot
    # (the /graph KG slice is biased + limit-dependent). When the daemon has
    # the EXACT full-graph stats cached (POST /graph/structural-stats, a gated
    # off-peak run), surface them — these are the publishable Cat 5 figures.
    full_stats = None
    if _use_real_kg(args) and hasattr(adapter, "get_structural_stats"):
        try:
            full_stats = adapter.get_structural_stats()
        except Exception as e:  # pragma: no cover - defensive
            log.warning("full-graph structural stats fetch failed: %s", e)
    if full_stats:
        lc = full_stats.get("largest_component_size")
        lcf = full_stats.get("largest_component_fraction")
        print("\nEXACT full-graph connectivity (Cat 5 — publishable)")
        print("─" * 60)
        print(f"  entities:              {_fmt_int(full_stats.get('entities', 0))}")
        print(f"  RELATION edges:        {_fmt_int(full_stats.get('edges', 0))}")
        print(f"  components:            {_fmt_int(full_stats.get('component_count', 0))}")
        print(
            f"  largest component:     {_fmt_int(lc or 0)}"
            + (f"  ({lcf * 100:.1f}% of entities)" if isinstance(lcf, (int, float)) else "")
        )
        print(f"  isolates:              {_fmt_int(full_stats.get('isolate_count', 0))}")
        print(
            "  ↑ exact over the whole RELATION graph (daemon-side WCC), "
            "supersedes the\n  sampled reading above for publication."
        )
    elif _use_real_kg(args) and hasattr(adapter, "get_structural_stats"):
        print(
            "\n  (exact full-graph Cat 5 stats not yet computed daemon-side — "
            "the\n  connectivity reading above is SAMPLE-ONLY, not publishable. "
            "Run the\n  gated POST /graph/structural-stats off-peak to populate.)"
        )

    if args.json:
        out = {
            "adapter": args.adapter,
            "source": _source_label(args),
            "nodes": report.nodes,
            "edges": report.edges,
            "components": report.components,
            "largest_component_size": report.largest_component_size,
            "isolated_nodes": report.isolated_nodes,
            "mentions_context": mentions_ctx,
            "full_graph_stats": full_stats,
            "bridges": report.bridges,
            "betti_0_largest": report.betti_0_largest,
            "betti_1_largest": report.betti_1_largest,
            "h1_max_persistence": report.h1_max_persistence,
            "h1_skipped": report.h1_skipped,
            "h1_skip_reason": report.h1_skip_reason,
            "candidate_gaps": [
                {
                    "component_a": g.component_a,
                    "component_b": g.component_b,
                    "size_a": g.size_a,
                    "size_b": g.size_b,
                    "shared_entity_types": g.shared_entity_types,
                    "score": g.score,
                    "example_ids_a": g.example_ids_a,
                    "example_ids_b": g.example_ids_b,
                }
                for g in report.candidate_gaps
            ],
            "candidate_gaps_considered": report.candidate_gaps_considered,
            "flat_rarity_mode": report.flat_rarity_mode,
            "gap_recall": report.gap_recall,
            "gap_precision": report.gap_precision,
            "detection_level": report.detection_level,
        }
        Path(args.json).write_text(json.dumps(out, indent=2, default=str))
        print(f"\nJSON report written to {args.json}")

    adapter.close()
    return 0


def cmd_cat3(args: argparse.Namespace) -> int:
    """Run Category 3 (contradiction detection) against a system."""
    from sme.categories.contradiction import format_report, score_cat3

    adapter = _load_adapter_from_args(args)
    entities, edges = adapter.get_graph_snapshot()
    surfaced = adapter.get_contradiction_pairs()
    log.info(
        "snapshot: %d entities, %d edges; %d contradiction pairs surfaced",
        len(entities),
        len(edges),
        len(surfaced),
    )

    report = score_cat3(
        entities,
        edges,
        surfaced,
        flat_detection_rate=args.flat_detection_rate,
    )

    print()
    print("=" * 70)
    print(f" {args.adapter} ({_source_label(args)})")
    print("=" * 70)
    print(format_report(report))

    if args.json:
        out = dict(report.to_dict())
        out["adapter"] = args.adapter
        out["source"] = _source_label(args)
        Path(args.json).write_text(json.dumps(out, indent=2, default=str))
        print(f"\nJSON report written to {args.json}")

    adapter.close()
    return 0


def cmd_cat6(args: argparse.Namespace) -> int:
    """Run Category 6 (temporal supersession) against a system."""
    from sme.categories.supersession import format_report, score_cat6

    adapter = _load_adapter_from_args(args)
    entities, edges = adapter.get_graph_snapshot()
    log.info("snapshot: %d entities, %d edges", len(entities), len(edges))

    report = score_cat6(
        entities,
        edges,
        flat_completeness=args.flat_completeness,
    )

    print()
    print("=" * 70)
    print(f" {args.adapter} ({_source_label(args)})")
    print("=" * 70)
    print(format_report(report))

    if args.json:
        out = dict(report.to_dict())
        out["adapter"] = args.adapter
        out["source"] = _source_label(args)
        Path(args.json).write_text(json.dumps(out, indent=2, default=str))
        print(f"\nJSON report written to {args.json}")

    adapter.close()
    return 0


def cmd_cat2c(args: argparse.Namespace) -> int:
    """Produce a multi-hop recall scorecard from retrieval result JSONs."""
    from sme.categories.multi_hop import format_report, score_cat2c

    report = score_cat2c(
        flat_json=args.flat,
        graph_json=args.graph,
        no_structure_json=args.no_structure,
        flat_label=args.flat_label or "flat baseline (A)",
        graph_label=args.graph_label or "full pipeline (B)",
        no_structure_label=args.no_structure_label or "structure disabled (C)",
    )

    print(format_report(report))

    if args.json:
        Path(args.json).write_text(json.dumps(report.to_dict(), indent=2, default=str))
        print(f"JSON report written to {args.json}")

    return 0


def _positive_int(value: str) -> int:
    """argparse type: an integer of at least 1."""
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {n}")
    return n


def _cat9a_runner(args: argparse.Namespace, questions: list[dict]):
    """Build the 9a model runner named by ``--runner``."""
    from sme.harness.runner import AnthropicRunner, MockRunner, OllamaRunner

    kind = getattr(args, "runner", "mock") or "mock"
    mode = getattr(args, "invocation_mode", "auto") or "auto"
    max_turns = getattr(args, "max_turns", 6)
    if kind == "mock":
        hops = {q.get("text", ""): int(q.get("min_hops", 1) or 1) for q in questions}
        return MockRunner(
            getattr(args, "mock_mode", "always") or "always",
            max_hops=getattr(args, "max_hops", 2),
            hop_of=lambda text: hops.get(text, 1),
        )
    if kind == "ollama":
        kwargs = {"invocation_mode": mode, "max_turns": max_turns}
        if getattr(args, "model", None):
            kwargs["model"] = args.model
        if getattr(args, "ollama_url", None):
            kwargs["base_url"] = args.ollama_url
        return OllamaRunner(**kwargs)
    if kind == "anthropic":
        kwargs = {"invocation_mode": mode, "max_turns": max_turns}
        if getattr(args, "model", None):
            kwargs["model"] = args.model
        return AnthropicRunner(**kwargs)
    raise ValueError(f"unknown runner: {kind!r}")


def _cmd_cat9a(args: argparse.Namespace) -> int:
    """Sub-test 9a (invocation rate) through a model runner.

    The runner (mock, local Ollama, or Anthropic) gets each question with
    the memory tool wired in; ``run_cat9a`` scores whether it invoked the
    tool and what the tool returned. ``--tool manifest`` hands the model
    the adapter's declared harness manifest; ``--tool search`` hands every
    adapter the same executable search tool over its own ``query()``.
    """
    import yaml

    from sme.categories.harness_integration import format_cat9a_report, run_cat9a
    from sme.harness.runner import runner_driver

    if not getattr(args, "questions", None):
        print("Sub-test 9a needs --questions YAML (a corpus questions.yaml).")
        return 2
    qdoc = yaml.safe_load(Path(args.questions).read_text()) or {}
    questions = list(qdoc.get("questions", []) or [])
    if getattr(args, "limit", None) is not None:
        questions = questions[: args.limit]
    if not questions:
        print(f"No questions in {args.questions}.")
        return 2

    kind = getattr(args, "runner", "mock") or "mock"
    if kind == "anthropic" and not getattr(args, "confirm_cost", False):
        max_turns = getattr(args, "max_turns", 6)
        print(
            f"The anthropic runner spends API credit: {len(questions)} questions, "
            f"up to {max_turns} model calls each. Re-run with --confirm-cost "
            "to spend it."
        )
        return 2

    adapter = _load_adapter_from_args(args)
    try:
        if getattr(args, "tool", "manifest") == "search":
            from sme.harness.cohort import search_descriptor

            manifest = [search_descriptor(adapter)]
        else:
            manifest = list(adapter.get_harness_manifest() or [])
        if not manifest:
            print(
                f"{args.adapter} declares no harness surface for the model to "
                "call. Use --tool search to give it one over the adapter's query()."
            )
            return 2

        runner = _cat9a_runner(args, questions)
        result = run_cat9a(
            questions,
            runner_driver(runner, manifest),
            orchestrator=getattr(runner, "name", kind),
        )
    finally:
        adapter.close()

    print()
    print("=" * 70)
    print(f" {args.adapter} ({_source_label(args)})")
    print("=" * 70)
    print(format_cat9a_report(result, source_label=_source_label(args)))

    if args.json:
        out = {
            "adapter": args.adapter,
            "source": _source_label(args),
            "subtest": "9a",
            "runner": kind,
            "tool": getattr(args, "tool", "manifest"),
            "orchestrator": result.orchestrator,
            "corpus_version": qdoc.get("version", ""),
            "total_questions": result.total_questions,
            "invoked_questions": result.invoked_questions,
            "errored_questions": result.errored_questions,
            "invocation_rate": result.invocation_rate,
            "mean_recall": result.mean_recall,
            "hit_rate": result.hit_rate,
            "mean_latency_ms": result.mean_latency_ms,
            "band": result.band,
            "questions": [
                {
                    "id": r.question_id,
                    "tool_calls": r.outcome.tool_calls,
                    "invoked": r.outcome.invoked,
                    "matched_sources": r.matched_sources,
                    "recall": r.recall,
                    "latency_ms": r.outcome.latency_ms,
                    "error": r.outcome.error,
                }
                for r in result.readings
            ],
        }
        Path(args.json).write_text(json.dumps(out, indent=2, default=str))
        print(f"\nJSON report written to {args.json}")

    # Exit code: 0 when every question ran, 1 when any errored. The
    # invocation rate itself is a reading, not a pass/fail.
    return 0 if result.errored_questions == 0 else 1


def cmd_cat9(args: argparse.Namespace) -> int:
    """Run Category 9 (harness integration) against a system.

    Sub-tests: 9b (call-through success, no model) and 9a (invocation
    rate, through a model runner). 9c–9g are spec'd in
    ``docs/sme_spec_v8.md § Category 9``.
    """
    subtest = getattr(args, "subtest", "9b") or "9b"

    if subtest == "9a":
        return _cmd_cat9a(args)
    if subtest != "9b":
        print(
            f"Sub-test {subtest} is spec'd but not implemented. "
            "9a (invocation rate) and 9b (call-through success) are supported. "
            "See docs/sme_spec_v8.md § Category 9 for the full plan."
        )
        return 2

    from sme.categories.harness_integration import format_cat9b_report, run_cat9b

    adapter = _load_adapter_from_args(args)
    result = run_cat9b(adapter)

    print()
    print("=" * 70)
    print(f" {args.adapter} ({_source_label(args)})")
    print("=" * 70)
    print(format_cat9b_report(result, source_label=_source_label(args)))

    if args.json:
        out = {
            "adapter": args.adapter,
            "source": _source_label(args),
            "subtest": subtest,
            "empty_manifest": result.empty_manifest,
            "total_probes": result.total_probes,
            "successful_probes": result.successful_probes,
            "failed_probes": result.failed_probes,
            "call_through_rate": result.call_through_rate,
            "band": result.band,
            "by_kind": result.by_kind,
            "probes": [
                {
                    "name": r.descriptor.name,
                    "kind": r.descriptor.kind,
                    "description": r.descriptor.description,
                    "success": r.result.success,
                    "latency_ms": r.result.latency_ms,
                    "error": r.result.error,
                    "output": r.result.output,
                }
                for r in result.readings
            ],
        }
        Path(args.json).write_text(json.dumps(out, indent=2, default=str))
        print(f"\nJSON report written to {args.json}")

    adapter.close()
    # Exit code: 0 on healthy call-through, 1 on any failed probe,
    # 2 for empty-manifest (reporting outcome, not pass/fail).
    if result.empty_manifest:
        return 2
    return 0 if result.failed_probes == 0 else 1


def cmd_compile_wiki(args: argparse.Namespace) -> int:
    """Compile a raw vault into Karpathy-style wiki + index for Condition D2.

    Runs the LLM compilation pipeline once over a raw `.md` vault and
    writes ``wiki/<article>.md`` + ``index.md`` + ``_manifest.json`` to
    ``--output``. After compilation, point ``--adapter karpathy-compiled``
    at the output directory to read the compiled corpus into a query's
    context.

    The LLM client is constructed via the chosen ``--llm-provider``.
    ``openai`` reads ``OPENAI_API_KEY`` from the environment;
    ``stub`` writes a deterministic short summary per note (useful for
    smoke-testing the pipeline without spending API credits).
    """
    from sme.conditions.wiki_compiler import compile_vault
    from sme.eval.llm_clients import (
        ANTHROPIC_DEFAULT_MODEL,
        OPENAI_DEFAULT_MODEL,
        OPENROUTER_DEFAULT_JUDGE_MODEL,
        AnthropicLLMClient,
        OpenAILLMClient,
        OpenRouterLLMClient,
        StubLLMClient,
    )

    # Per-provider default model mapping. CLI's --llm-model default is
    # gpt-4o-mini for back-compat with the previous openai-only behavior;
    # the anthropic / openrouter defaults below kick in only if the user
    # leaves --llm-model at that default while picking a non-openai provider.
    _provider_default_model = {
        "stub": None,
        "openai": OPENAI_DEFAULT_MODEL,
        "anthropic": ANTHROPIC_DEFAULT_MODEL,
        "openrouter": OPENROUTER_DEFAULT_JUDGE_MODEL,
    }

    provider = args.llm_provider
    requested_model = args.llm_model
    # If the user didn't override --llm-model, swap in the provider default.
    if requested_model == "gpt-4o-mini" and provider != "openai":
        requested_model = _provider_default_model.get(provider) or "gpt-4o-mini"

    if provider == "stub":
        client = StubLLMClient()
    elif provider == "openai":
        client = OpenAILLMClient(model=requested_model)
    elif provider == "anthropic":
        client = AnthropicLLMClient(model=requested_model)
    elif provider == "openrouter":
        client = OpenRouterLLMClient(model=requested_model)
    else:
        raise SystemExit(
            f"unknown --llm-provider {provider!r}; "
            "supported: stub, openai, anthropic, openrouter"
        )

    report = compile_vault(
        args.vault,
        args.output,
        client,
        summary_target_words=args.summary_words,
        force=args.force,
    )

    print()
    print("=" * 70)
    print(" sme-eval compile-wiki")
    print("=" * 70)
    print(f"  vault:           {args.vault}")
    print(f"  output:          {args.output}")
    print(f"  notes found:     {report.n_notes}")
    print(f"  compiled (LLM):  {report.n_compiled}")
    print(f"  cache hits:      {report.n_skipped_cache}")
    print(f"  failures:        {report.n_failed}")
    if report.failures:
        print("  failure details:")
        for path, err in report.failures[:5]:
            print(f"    - {path}: {err[:120]}")
    print(f"  wiki total chars:{report.wiki_total_chars:,}")
    print(f"  index chars:     {report.index_chars:,}")
    return 0 if report.n_failed == 0 else 1


def cmd_retrieve(args: argparse.Namespace) -> int:
    """Run a question set through an adapter's query() and score it."""
    import yaml

    # tiktoken for real token counts
    try:
        import tiktoken

        _enc = tiktoken.get_encoding("cl100k_base")

        def count_tokens(text: str) -> int:
            return len(_enc.encode(text)) if text else 0
    except Exception:
        log.warning("tiktoken unavailable — falling back to char count / 4")

        def count_tokens(text: str) -> int:
            return len(text) // 4 if text else 0

    # Deterministic overlays (Layer 2 — no API calls)
    from sme.eval.deterministic_overlays import (
        entity_id_overlap,
        token_utilization,
    )

    # Optional LLM-judge overlays (Layer 3 — requires API key)
    _eval_generative = getattr(args, "eval_generative", False) and not getattr(
        args, "offline", False
    )
    if _eval_generative:
        from sme.eval.answer_relevancy import grade_relevancy
        from sme.eval.faithfulness import grade_faithfulness

    # Load questions
    with open(args.questions) as f:
        qdoc = yaml.safe_load(f)
    questions = qdoc.get("questions", [])
    if not questions:
        raise SystemExit(f"no questions found in {args.questions}")

    # Load adapter
    adapter_kwargs: dict[str, Any] = {
        "db_path": args.db,
        "read_only": True,
    }
    if args.collection_name:
        adapter_kwargs["collection_name"] = args.collection_name
    if getattr(args, "api_url", None):
        adapter_kwargs["api_url"] = args.api_url
    if getattr(args, "api_key", None):
        adapter_kwargs["api_key"] = args.api_key
    if getattr(args, "kind", None):
        adapter_kwargs["kind"] = args.kind
    if getattr(args, "query_mode", None):
        adapter_kwargs["default_query_mode"] = args.query_mode
    # #140 — daemon search-endpoint selection. --age-fused is shorthand for
    # --search-endpoint /search/age-fused (the vector + AGE-graph RRF path).
    search_endpoint = getattr(args, "search_endpoint", "/search")
    if getattr(args, "age_fused", False):
        search_endpoint = "/search/age-fused"
    if search_endpoint and search_endpoint != "/search":
        adapter_kwargs["search_endpoint"] = search_endpoint
    candidate_strategy = getattr(args, "candidate_strategy", None)
    if candidate_strategy:
        adapter_kwargs["candidate_strategy"] = candidate_strategy
        # Footgun guard (#140): the daemon silently drops candidate_strategy
        # on the plain /search endpoint, so the ablation has no effect there.
        # Warn loudly rather than letting a run think it isolated a strategy.
        if search_endpoint == "/search":
            log.warning(
                "--candidate-strategy=%s is set but --search-endpoint is "
                "'/search', which silently IGNORES candidate_strategy. Use "
                "--age-fused (or --search-endpoint /search/age-fused) for the "
                "strategy to take effect. See "
                "techempower-org/multipass-structural-memory-eval#140.",
                candidate_strategy,
            )
    # mock_inference is bool — explicit None means "use adapter default"
    mock = getattr(args, "mock_inference", None)
    if mock is not None:
        adapter_kwargs["mock_inference"] = mock
    timeout = getattr(args, "familiar_timeout", None)
    if timeout is not None:
        adapter_kwargs["timeout_s"] = timeout
    adapter = _load_adapter(args.adapter, **adapter_kwargs)

    # Run each question
    per_question: list[dict] = []
    print()
    print("=" * 80)
    print(f" Retrieval test — adapter={args.adapter} corpus={qdoc.get('version', '?')}")
    print(f" n_results={args.n_results}  questions={len(questions)}")
    print("=" * 80)

    query_params = inspect.signature(adapter.query).parameters
    has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in query_params.values())

    for q in questions:
        qid = q.get("id", "?")
        text = q.get("text", "")
        expected = q.get("expected_sources", []) or []
        min_hops = q.get("min_hops", 0)
        t0 = time.time()
        try:
            query_kwargs: dict[str, Any] = {}
            if "n_results" in query_params or has_var_keyword:
                query_kwargs["n_results"] = args.n_results
            if "route" in query_params or has_var_keyword:
                query_kwargs["route"] = not args.no_route
            result = adapter.query(text, **query_kwargs)
        except Exception as e:  # pragma: no cover
            result = type(
                "QR",
                (),
                {
                    "answer": "",
                    "context_string": "",
                    "error": str(e),
                    "retrieved_entities": [],
                    "retrieval_path": [],
                },
            )()
        elapsed = time.time() - t0

        ctx = getattr(result, "context_string", "") or ""
        err = getattr(result, "error", None)
        tokens = count_tokens(ctx)

        # Scoring: did any expected source file show up in the context?
        matches = [src for src in expected if src in ctx]
        recall = len(matches) / len(expected) if expected else 0.0
        hit = recall > 0

        # Where it came from (for MemPalace)
        path = getattr(result, "retrieval_path", []) or []
        path_note = f"  [{'; '.join(path)}]" if path else ""

        status = "✓" if recall >= 1.0 else ("~" if hit else "✗")
        print(
            f"\n{qid}  (hops={min_hops})  {status}  recall={recall:.2f}  "
            f"tokens={tokens}  {elapsed * 1000:.0f}ms{path_note}"
        )
        print(f"  Q: {text}")
        print(f"  expected: {expected}")
        print(f"  matched:  {matches}")
        if err:
            print(f"  ERROR: {err}")

        # Layer 2: deterministic overlays (always computed, no API cost)
        precision = entity_id_overlap(result, expected)
        utilization = token_utilization(result)

        # Layer 3: LLM-judge overlays (only when --eval-generative and not --offline)
        gen_overlays: dict[str, Any] = {}
        if _eval_generative and not err:
            faith = grade_faithfulness(ctx, result.answer)
            rel = grade_relevancy(text, result.answer)
            gen_overlays = {
                "faithfulness": faith.get("score") if not faith.get("error") else None,
                "faithfulness_error": faith.get("error"),
                "answer_relevancy": rel.get("score") if not rel.get("error") else None,
                "answer_relevancy_error": rel.get("error"),
            }

        per_question.append(
            {
                "id": qid,
                "text": text,
                "min_hops": min_hops,
                "expected_sources": expected,
                "matched_sources": matches,
                "recall": recall,
                "hit": hit,
                "tokens": tokens,
                "elapsed_ms": round(elapsed * 1000, 1),
                "retrieval_path": path,
                "error": err,
                "overlays": {
                    "entity_id_overlap": precision,
                    "token_utilization": utilization,
                    "generative": gen_overlays if _eval_generative else None,
                },
            }
        )

    # Summary
    print()
    print("=" * 80)
    print(" Summary")
    print("=" * 80)

    # By hop depth
    by_hop: dict[int, list[dict]] = {}
    for pq in per_question:
        by_hop.setdefault(pq["min_hops"], []).append(pq)

    print(f"\n{'hops':>6}  {'n':>4}  {'recall':>8}  {'hit-rate':>10}  {'avg tok':>8}")
    print(f"{'----':>6}  {'---':>4}  {'------':>8}  {'--------':>10}  {'-------':>8}")
    for hops in sorted(by_hop.keys()):
        group = by_hop[hops]
        n = len(group)
        avg_recall = sum(pq["recall"] for pq in group) / n if n else 0.0
        hit_rate = sum(1 for pq in group if pq["hit"]) / n if n else 0.0
        avg_tokens = sum(pq["tokens"] for pq in group) / n if n else 0.0
        print(f"{hops:>6}  {n:>4}  {avg_recall:>7.2%}  {hit_rate:>9.2%}  {avg_tokens:>8.0f}")

    total_n = len(per_question)
    total_recall = sum(pq["recall"] for pq in per_question) / total_n if total_n else 0.0
    total_hit_rate = sum(1 for pq in per_question if pq["hit"]) / total_n if total_n else 0.0
    total_tokens = sum(pq["tokens"] for pq in per_question)
    correct_count = sum(1 for pq in per_question if pq["recall"] >= 1.0)
    tokens_per_correct = (total_tokens / correct_count) if correct_count else float("inf")
    print(
        f"\n{'total':>6}  {total_n:>4}  {total_recall:>7.2%}  {total_hit_rate:>9.2%}  "
        f"{total_tokens / total_n:>8.0f}"
    )
    print(f"\n  full recall@K: {correct_count}/{total_n}")
    print(f"  partial hit:   {sum(1 for pq in per_question if pq['hit'])}/{total_n}")
    print(f"  total tokens:  {total_tokens:,}")
    print(
        "  tokens / correct answer: "
        + (f"{tokens_per_correct:.0f}" if correct_count else "inf (no full-recall questions)")
    )

    if args.json:
        out = {
            "adapter": args.adapter,
            "db_path": args.db,
            "collection_name": args.collection_name,
            "corpus_version": qdoc.get("version", "?"),
            "n_results": args.n_results,
            "questions": per_question,
            "summary": {
                "total": total_n,
                "full_recall": correct_count,
                "partial_hit": sum(1 for pq in per_question if pq["hit"]),
                "mean_recall": total_recall,
                "mean_tokens": total_tokens / total_n if total_n else 0.0,
                "tokens_per_correct_answer": (tokens_per_correct if correct_count else None),
                "by_hop": {
                    str(h): {
                        "n": len(g),
                        "mean_recall": sum(pq["recall"] for pq in g) / len(g),
                        "hit_rate": sum(1 for pq in g if pq["hit"]) / len(g),
                        "mean_tokens": sum(pq["tokens"] for pq in g) / len(g),
                    }
                    for h, g in by_hop.items()
                },
            },
        }
        Path(args.json).write_text(json.dumps(out, indent=2, default=str))
        print(f"\nJSON report written to {args.json}")

    adapter.close()
    return 0


def cmd_candidate_strategy(args: argparse.Namespace) -> int:
    """Run the candidate-strategy A/B/C diagnostic against palace-daemon.

    Drives the daemon's mempalace_search MCP across {vector, union, hybrid}
    on a labeled query set and reports per-strategy R@5/10, MRR, latency
    p50/p95, plus a per-query strategy-flip diagnostic (which queries
    changed rank between strategies — the actionable signal).

    Closes the CLI half of #57; the standalone
    ``scripts/candidate_strategy_eval.py`` shares the same core logic.
    """
    import os
    from datetime import datetime, timezone
    from sme.eval.candidate_strategy import (
        DEFAULT_STRATEGIES,
        probe_rerank,
        run_eval,
        run_eval_multi_limit,
    )

    api_url = args.api_url or os.environ.get("PALACE_DAEMON_URL") or "http://localhost:8085"
    api_key = args.api_key or os.environ.get("PALACE_API_KEY")
    if not api_key:
        log.error("--api-key required (or set PALACE_API_KEY)")
        return 2

    payload = json.loads(Path(args.queries).read_text())
    queries = payload.get("queries") or []
    if not queries:
        log.error("%s: no 'queries' array", args.queries)
        return 2

    def _progress(i, n, qid):
        log.info("[%d/%d] %s", i, n, qid)

    strategies = list(args.strategies or DEFAULT_STRATEGIES)
    timestamp = datetime.now(timezone.utc).isoformat()

    # Record the daemon's rerank state so the baseline JSON is
    # self-describing (#113). Non-fatal — records None if unavailable.
    rerank_meta = probe_rerank(api_url, api_key)

    if args.limits and args.limit is not None:
        log.error("--limit and --limits are mutually exclusive")
        return 2
    if args.limit is None:
        args.limit = 20

    # Multi-limit sweep path
    if args.limits:
        report_core = run_eval_multi_limit(
            api_url=api_url,
            api_key=api_key,
            queries=queries,
            strategies=strategies,
            limits=list(args.limits),
            progress=_progress,
        )
        report = {
            "run_metadata": {
                "diagnostic": "candidate_strategy",
                "queries": str(args.queries),
                "n_questions": len(queries),
                "strategies": strategies,
                "limits": list(args.limits),
                "url": api_url,
                "timestamp_utc": timestamp,
                "mode": "multi-limit-sweep",
                **rerank_meta,
            },
            **report_core,
        }

        print()
        print("=" * 60)
        print(f"  diagnostic: candidate_strategy  n: {len(queries)}  limits: {list(args.limits)}")
        for limit, summary in report["summary_by_limit"].items():
            print(f"\n  limit={limit}:")
            for s, blk in summary["per_strategy"].items():
                if blk.get("n", 0):
                    print(
                        f"    {s:10}  R@5={blk['R@5']:.3f}  R@10={blk['R@10']:.3f}  "
                        f"MRR={blk['MRR']:.3f}  p50={blk['p50_ms']:.0f}ms"
                    )

        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(report, indent=2, default=str))
            print(f"\n  wrote {args.json}")
        return 0

    # Single-limit path (unchanged)
    report_core = run_eval(
        api_url=api_url,
        api_key=api_key,
        queries=queries,
        strategies=strategies,
        limit=args.limit,
        progress=_progress,
    )
    report = {
        "run_metadata": {
            "diagnostic": "candidate_strategy",
            "queries": str(args.queries),
            "n_questions": len(queries),
            "strategies": strategies,
            "search_limit": args.limit,
            "url": api_url,
            "timestamp_utc": timestamp,
            **rerank_meta,
        },
        **report_core,
    }

    print()
    print("=" * 60)
    s_map = report["summary"]["per_strategy"]
    print(f"  diagnostic: candidate_strategy  n: {len(queries)}  limit: {args.limit}")
    for s, blk in s_map.items():
        if blk.get("n", 0):
            print(
                f"  {s:10}  R@5={blk['R@5']:.3f}  R@10={blk['R@10']:.3f}  "
                f"MRR={blk['MRR']:.3f}  p50={blk['p50_ms']:.0f}ms  "
                f"p95={blk['p95_ms']:.0f}ms"
            )

    # Strategy-flip table — the #57 actionable diagnostic
    flips = report["summary"]["strategy_flips"]
    if flips:
        print()
        print("  strategy flips (queries that changed rank between strategies):")
        for pair, fl in flips.items():
            up = len(fl["moved_up"])
            dn = len(fl["moved_down"])
            new_n = len(fl["new_hits"])
            lost_n = len(fl["lost_hits"])
            same_n = fl["unchanged_count"]
            print(
                f"    {pair:20}  moved_up={up}  moved_down={dn}  "
                f"new_hits={new_n}  lost_hits={lost_n}  same={same_n}"
            )

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, default=str))
        print(f"\n  wrote {args.json}")

    return 0


def cmd_longmem(args: argparse.Namespace) -> int:
    """Run LongMemEval E2E QA scoring through an SME adapter.

    Wraps ``scripts/cross_validate_longmemeval.py``'s programmatic
    ``run()`` entry point so the cross-validation harness becomes a
    first-class subcommand. Defaults follow issue #17:

      - reader:  gpt-4.1-mini  (cheaper than the judge but capable enough
                                for multi-session synthesis)
      - judge:   gpt-4o-2024-08-06  (the LongMemEval canonical judge)

    Both LLM calls degrade to no-op if ``OPENAI_API_KEY`` is unset and
    ``--skip-judge`` is implied — substring R@5 still gets reported so
    a partial reading is possible without API access.
    """
    import sys as _sys

    _scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if _scripts_dir not in _sys.path:
        _sys.path.insert(0, _scripts_dir)
    import cross_validate_longmemeval as harness

    harness_ns = argparse.Namespace(
        dataset=Path(args.questions),
        corpus=getattr(args, "corpus", "longmemeval"),
        adapter=args.adapter,
        max_questions=args.max_questions,
        reader_model=args.answer_model,
        judge_model=args.judge,
        skip_judge=args.skip_judge,
        skip_reader=args.skip_reader,
        out=None,
        work_dir=args.work_dir,
        verbose=getattr(args, "verbose", False),
    )

    if args.adapter == "mempalace-daemon":
        if not getattr(args, "api_url", None):
            raise SystemExit(
                "--api-url is required when --adapter mempalace-daemon "
                "(e.g. http://localhost:8085)."
            )
        factory = harness._make_mempalace_daemon_adapter_factory(
            api_url=args.api_url,
            api_key=getattr(args, "api_key", None),
            kind=getattr(args, "kind", None),
        )
        harness._ADAPTER_FACTORIES["mempalace-daemon"] = factory

    report = harness.run(harness_ns)

    out_path = args.json
    if out_path is None:
        import datetime as _dt

        ts = _dt.datetime.now().strftime("%Y%m%dT%H%M%S")
        out_path = Path(f"longmem_{args.adapter}_{ts}.json")
    Path(out_path).write_text(json.dumps(report, indent=2, default=str))

    summary = report["summary"]
    dual = summary.get("dual_metric", {})
    overall = dual.get("overall", {})

    print()
    print("=" * 78)
    print(f" LongMemEval E2E — adapter={args.adapter}  n={summary['total_questions']}")
    print("=" * 78)
    print(f"\n{'category':22s} {'n':>4} {'R@5':>8} {'QA-acc':>8} {'gap':>8}")
    for cat, slot in dual.get("per_category", {}).items():
        qa = slot.get("qa_accuracy")
        gap = slot.get("retrieval_qa_gap")
        qa_str = f"{qa:>7.2%}" if qa is not None else "    n/a"
        gap_str = f"{gap:+.3f}" if gap is not None else "  n/a"
        print(f"{cat:22s} {slot['n']:>4} {slot['sme_recall_mean']:>7.2%} {qa_str} {gap_str:>8}")
    overall_qa = overall.get("qa_accuracy")
    overall_gap = overall.get("retrieval_qa_gap")
    overall_qa_str = f"{overall_qa:>7.2%}" if overall_qa is not None else "    n/a"
    overall_gap_str = f"{overall_gap:+.3f}" if overall_gap is not None else "  n/a"
    print(
        f"\n{'overall':22s} {overall['n']:>4} "
        f"{overall['sme_recall_mean']:>7.2%} {overall_qa_str} {overall_gap_str:>8}"
    )
    print(f"\n  disagreements: {len(summary['disagreements'])}")
    print(f"\nJSON report written to {out_path}")
    return 0


# ── --json on every verb (SME#266) ──────────────────────────────────
# Every verb takes --json. A verb that builds a JSON report (_JSON_NATIVE) writes it, as it always has, to the
# --json PATH; with no PATH, or "-", the same report is printed on stdout as the one JSON document there, and the
# verb's human text goes to stderr. A verb that prints text only (_JSON_ENVELOPE) answers --json with one envelope:
# {"command", "ok", "exit_code", "output": [its text lines]}. A native verb that ends without writing a report (a
# refusal, an error) answers with the envelope too, so stdout always holds exactly one JSON document. The exit code is
# the verb's own, never changed; an exception in the verb becomes an envelope with "error" and exit 1 (Python's own exit
# for an uncaught exception; 130 for Ctrl-C, as a shell reports it), its traceback on stderr. tests/test_cli_json_every_verb.py fails when a verb is added to the
# parser without being put in one of these two sets.
_JSON_STDOUT = "-"
_JSON_NATIVE = frozenset({
    "analyze", "retrieve", "cat8", "cat4", "check", "cat5", "cat3", "cat6", "cat2c", "cat9",
    "candidate-strategy", "longmemeval",
})  # fmt: skip
_JSON_ENVELOPE = frozenset({"compile-wiki"})


def _json_stdout_only(value: str) -> str:
    """--json on a text-only verb: stdout only ("-"); it has no report file to write."""
    if value != _JSON_STDOUT:
        raise argparse.ArgumentTypeError("this verb prints text only: --json takes no PATH (or '-')")
    return value


class _TextToStderr(io.TextIOBase):
    """The verb's human text in JSON mode: on stderr as it is printed, and kept for an envelope. ``report``, the
    temporary file a verb names as the report it wrote, reads "stdout": that is where the report goes, and the file is
    gone when the command returns."""

    def __init__(self) -> None:
        self._kept = io.StringIO()
        self.report: Path | None = None

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        shown = text if self.report is None else text.replace(str(self.report), "stdout")
        sys.stderr.write(shown)
        self._kept.write(shown)
        return len(text)

    def flush(self) -> None:
        sys.stderr.flush()

    def lines(self) -> list[str]:
        return self._kept.getvalue().splitlines()


def _run_json_to_stdout(args: argparse.Namespace) -> int:
    """Run the verb with --json and no PATH: one JSON document on stdout, the text on stderr, the exit code unchanged.

    Every step after the parse is inside the wrapper: the temporary directory, the verb, and the read of its report.
    An OSError in either of the first or last is an envelope with "error" (exit 1 if the verb never ran, else the
    verb's own exit), never an empty stdout. A SystemExit with a message keeps it, as Python prints it (stderr, and
    the envelope's output)."""
    out = sys.stdout
    text = _TextToStderr()
    error = None
    doc = None
    rc: Any = 1
    try:
        with tempfile.TemporaryDirectory(prefix="sme-eval-json-") as tmp:
            report = Path(tmp) / "report.json"
            if args.command in _JSON_NATIVE:
                args.json = report  # the verb writes its report here, exactly as it writes --json PATH
                text.report = report
            with contextlib.redirect_stdout(text):
                try:
                    rc = args.func(args)
                except SystemExit as e:
                    if e.code is None or isinstance(e.code, int):
                        rc = e.code
                    else:  # sys.exit("message"): Python prints the message and exits 1
                        print(e.code)
                        rc = 1
                except Exception as e:  # noqa: BLE001 -- said in the envelope, the traceback on stderr, exit 1
                    traceback.print_exc()
                    error = f"{type(e).__name__}: {e}"
                    rc = 1
                except KeyboardInterrupt:
                    traceback.print_exc()
                    error = "KeyboardInterrupt"
                    rc = 130
            rc = 0 if rc is None else rc
            if args.command in _JSON_NATIVE and error is None and report.is_file():
                doc = report.read_text()
    except OSError as e:  # the temporary directory, or reading the report back
        traceback.print_exc()
        error = f"{type(e).__name__}: {e}"
        doc = None
    if doc is not None:
        out.write(doc if doc.endswith("\n") else doc + "\n")
    else:
        envelope: dict[str, Any] = {
            "command": args.command,
            "ok": rc == 0 and error is None,
            "exit_code": rc,
            "output": text.lines(),
        }
        if error is not None:
            envelope["error"] = error
        out.write(json.dumps(envelope, indent=2, default=str) + "\n")
    out.flush()
    return rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sme-eval",
        description="Structural Memory Evaluation — analyze a memory system's graph.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="enable info logging"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="skip all LLM-judge (Layer 3) overlays. "
        "Structural (Layer 1) and deterministic (Layer 2) metrics still run. "
        "Useful for CI runs without API keys.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ana = sub.add_parser(
        "analyze",
        help="Load a graph via an adapter and print a structural report.",
    )
    ana.add_argument(
        "--adapter",
        default="ladybugdb",
        help="adapter name (default: ladybugdb)",
    )
    ana.add_argument(
        "--db",
        required=True,
        help="path to the database file (e.g. .vault-idx/graph.ldb)",
    )
    ana.add_argument(
        "--auto-discover",
        action="store_true",
        help="include every non-empty NODE and REL table discovered on "
        "the database, minus operational infrastructure (logs/caches). "
        "Use this for unfamiliar schemas.",
    )
    ana.add_argument(
        "--node-tables",
        nargs="+",
        metavar="TABLE",
        help="node tables to include (overrides default and --auto-discover)",
    )
    ana.add_argument(
        "--edge-tables",
        nargs="+",
        metavar="TABLE",
        help="edge tables to include in the snapshot "
        "(default: ENTITY_TO_ENTITY NOTE_TO_ENTITY NOTE_TO_NOTE)",
    )
    ana.add_argument(
        "--kg-path",
        metavar="PATH",
        help="(mempalace adapter) path to the SQLite knowledge graph file. "
        "Defaults to ~/.mempalace/knowledge_graph.sqlite3. Adapter skips "
        "the KG layer silently if the file doesn't exist.",
    )
    ana.add_argument(
        "--collection-name",
        metavar="NAME",
        help="(mempalace adapter) ChromaDB collection name. Defaults to mempalace_drawers.",
    )
    ana.add_argument(
        "--betti",
        action="store_true",
        help="also compute persistent homology (H0, H1) on the largest "
        "connected component via Ripser. Heavier than the other steps.",
    )
    ana.add_argument(
        "--betti-max-nodes",
        type=int,
        default=2000,
        help="maximum node count for Ripser input. Components larger "
        "than this are skipped unless --betti-subsample is set. Ripser's "
        "Vietoris-Rips complex construction scales poorly on dense large "
        "graphs. Default: 2000.",
    )
    ana.add_argument(
        "--betti-subsample",
        action="store_true",
        help="if the largest component exceeds --betti-max-nodes, take "
        "a random subsample instead of skipping. Betti numbers become "
        "approximate; use with caution.",
    )
    ana.add_argument(
        "--brokerage",
        action="store_true",
        help="also compute Burt structural-hole brokerage (network "
        "constraint / effective size) over the Louvain partition on the "
        "largest component. Surfaces which entities broker across "
        "communities and how concentrated that brokerage is.",
    )
    ana.add_argument(
        "--brokerage-max-nodes",
        type=int,
        default=50000,
        help="maximum component size for brokerage. constraint runs only on "
        "the cross-community frontier (cheap); Louvain over the whole "
        "component is the bottleneck at scale. Larger components are "
        "skipped. Default: 50000.",
    )
    ana.add_argument(
        "--json",
        metavar="PATH",
        nargs="?",
        const=_JSON_STDOUT,
        help="also write the full report as JSON to this path; PATH omitted, or '-': print it on stdout instead (the human text goes to stderr)",
    )
    ana.set_defaults(func=cmd_analyze)

    # --- retrieve subcommand -----------------------------------------

    ret = sub.add_parser(
        "retrieve",
        help="Run a YAML question set through an adapter's query() "
        "method and score with substring match + tiktoken token count.",
    )
    ret.add_argument(
        "--adapter",
        required=True,
        help="adapter name (flat | mempalace | mempalace-daemon | familiar | rlm | "
        "ladybugdb | omega | hindsight | mem0 | full-context). full-context is the Karpathy-baseline "
        "Condition D1 — pass --db <vault_dir> and it loads every .md file "
        "as the prompt context with no retrieval.",
    )
    ret.add_argument(
        "--db",
        required=False,
        default=None,
        help="path passed to the adapter as db_path. Optional when "
        "--api-url is supplied (ladybugdb adapter in API-only mode, or "
        "the mempalace-daemon adapter which never takes a path).",
    )
    ret.add_argument(
        "--api-url",
        metavar="URL",
        help="(ladybugdb, mempalace-daemon, familiar) HTTP base URL for API-mode "
        "queries (e.g. http://localhost:7720 for ladybugdb, or "
        "http://your-daemon-host:8085 for mempalace-daemon).",
    )
    ret.add_argument(
        "--api-key",
        metavar="KEY",
        help="(mempalace-daemon) X-API-Key. Defaults to PALACE_API_KEY "
        "in ~/.config/palace-daemon/env, then process env.",
    )
    ret.add_argument(
        "--kind",
        metavar="KIND",
        help="(mempalace-daemon) /search kind filter. Default 'content'.",
    )
    ret.add_argument(
        "--query-mode",
        metavar="MODE",
        help="(ladybugdb) /search mode: semantic | hybrid | graph | "
        "path. Defaults to 'hybrid' (full pipeline). Use 'semantic' as "
        "Condition C (structure disabled).",
    )
    ret.add_argument(
        "--search-endpoint",
        metavar="PATH",
        default="/search",
        help="(mempalace-daemon) which daemon search endpoint to hit. "
        "Default '/search' (vector/BM25). Use '/search/age-fused' to "
        "exercise the vector + AGE-graph RRF fusion path — the only "
        "endpoint that honors --candidate-strategy and the AGE graph "
        "walk. See techempower-org/multipass-structural-memory-eval#140.",
    )
    ret.add_argument(
        "--age-fused",
        dest="age_fused",
        action="store_true",
        help="(mempalace-daemon) shorthand for --search-endpoint /search/age-fused.",
    )
    ret.add_argument(
        "--candidate-strategy",
        metavar="STRATEGY",
        choices=["vector", "union", "hybrid"],
        help="(mempalace-daemon) candidate pool strategy: vector | union "
        "| hybrid. Only honored on /search/age-fused; the plain /search "
        "endpoint silently ignores it.",
    )
    ret.add_argument(
        "--collection-name",
        metavar="NAME",
        help="(flat, mempalace) ChromaDB collection name",
    )
    ret.add_argument(
        "--questions",
        required=True,
        metavar="YAML",
        help="path to a questions YAML file with id/text/expected_sources",
    )
    ret.add_argument(
        "--n-results",
        type=int,
        default=5,
        help="top-K results per query (default: 5)",
    )
    ret.add_argument(
        "--no-route",
        action="store_true",
        help="(mempalace adapter) disable inferred wing/room routing — "
        "runs the same ChromaDB collection without metadata filtering. "
        "Lets you isolate the contribution of the routing layer from "
        "the retrieval layer.",
    )
    ret.add_argument(
        "--json",
        metavar="PATH",
        nargs="?",
        const=_JSON_STDOUT,
        help="write full per-question results to this JSON path; PATH omitted, or '-': print it on stdout instead (the human text goes to stderr)",
    )
    ret_mock = ret.add_mutually_exclusive_group()
    ret_mock.add_argument(
        "--mock",
        dest="mock_inference",
        action="store_true",
        default=None,
        help="(familiar) skip LLM inference, score retrieval only "
        "(default: True for Cat 1 substring-scoring determinism).",
    )
    ret_mock.add_argument(
        "--no-mock",
        dest="mock_inference",
        action="store_false",
        help="(familiar) run inference; for future Cat 9 work where the model writes the answer.",
    )
    ret.add_argument(
        "--familiar-timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help="(familiar) HTTP timeout for /api/familiar/eval and /api/familiar/graph. Default 30s.",
    )
    ret.add_argument(
        "--eval-generative",
        action="store_true",
        help="run LLM-judge overlays (faithfulness, answer relevancy) "
        "on the retrieved results. Requires API key. Ignored when --offline.",
    )
    ret.set_defaults(func=cmd_retrieve)

    # --- cat8 subcommand ---------------------------------------------

    c8 = sub.add_parser(
        "cat8",
        help="Run Category 8 (ontology coherence) against a system. "
        "Compares the system's declared ontology to its actual graph.",
    )
    c8.add_argument("--adapter", required=True)
    c8.add_argument(
        "--db",
        default=None,
        help="path to the adapter's db file (file mode). Optional when "
        "--api-url is supplied (e.g. mempalace-daemon).",
    )
    c8.add_argument(
        "--api-url",
        default=None,
        metavar="URL",
        help="HTTP base URL for the graph's API (e.g. http://your-daemon-"
        "host:8085 for the mempalace daemon). Use instead of --db for "
        "daemon-fronted palaces.",
    )
    c8.add_argument(
        "--api-key",
        default=None,
        metavar="KEY",
        help="(mempalace-daemon) X-API-Key. Defaults to PALACE_API_KEY in "
        "~/.config/palace-daemon/env, then the process env var.",
    )
    c8.add_argument(
        "--implied-ontology",
        required=True,
        metavar="YAML",
        help="path to the implied ontology YAML (hand-authored or pre-extracted)",
    )
    c8.add_argument(
        "--collection-name",
        metavar="NAME",
        help="(mempalace/flat) ChromaDB collection name override",
    )
    c8.add_argument(
        "--kg-path",
        metavar="PATH",
        help="(mempalace) SQLite knowledge graph path override",
    )
    c8.add_argument(
        "--cat7-flat",
        metavar="JSON",
        help="retrieve-results JSON for the flat baseline (Condition A). "
        "When combined with --cat7-graph, enables Cat 8e cross-reference "
        "of 'improves retrieval' claims against real benchmark data.",
    )
    c8.add_argument(
        "--cat7-graph",
        metavar="JSON",
        help="retrieve-results JSON for the system under test (Condition B).",
    )
    c8.add_argument(
        "--no-introspection",
        action="store_true",
        help="skip the adapter self-report (GET /ontology for the daemon "
        "adapter). Introspection then scores 0.0 as if no self-report "
        "surface existed. Use for pure external scoring or offline runs.",
    )
    c8.add_argument(
        "--json",
        metavar="PATH",
        nargs="?",
        const=_JSON_STDOUT,
        help="write full report as JSON; PATH omitted, or '-': print it on stdout instead (the human text goes to stderr)",
    )
    _add_real_kg_args(c8)
    c8.set_defaults(func=cmd_cat8)

    # --- cat4 subcommand ---------------------------------------------

    c4 = sub.add_parser(
        "cat4",
        help="Run Category 4 (The Threshold — ingestion integrity) "
        "against a system. Reports canonical-collision dedup, required-"
        "field coverage, and edge-type monoculture signals.",
    )
    c4.add_argument("--adapter", required=True)
    _add_db_or_api_args(c4)
    c4.add_argument(
        "--auto-discover",
        action="store_true",
        help="include every non-empty NODE and REL table discovered on "
        "the database, minus operational infrastructure.",
    )
    c4.add_argument(
        "--node-tables",
        nargs="+",
        metavar="TABLE",
        help="node tables to include (overrides default and --auto-discover)",
    )
    c4.add_argument(
        "--edge-tables",
        nargs="+",
        metavar="TABLE",
        help="edge tables to include in the snapshot",
    )
    c4.add_argument(
        "--kg-path",
        metavar="PATH",
        help="(mempalace) SQLite knowledge graph path override",
    )
    c4.add_argument(
        "--collection-name",
        metavar="NAME",
        help="(mempalace/flat) ChromaDB collection name",
    )
    c4.add_argument(
        "--gold-aliases",
        metavar="PATH",
        help="(Cat 4a) YAML file with a top-level `aliases:` mapping of "
        "{key: {canonical: str, aliases: [str, ...]}} — when supplied, the "
        "Cat 4a output adds B-Cubed precision/recall/F1 scoring the "
        "system's alias resolution against the gold registry. The "
        "good-dog-corpus's ontology.yaml has the reference format.",
    )
    c4.add_argument(
        "--json",
        metavar="PATH",
        nargs="?",
        const=_JSON_STDOUT,
        help="write full report as JSON; PATH omitted, or '-': print it on stdout instead (the human text goes to stderr)",
    )
    c4.set_defaults(func=cmd_cat4)

    # --- check subcommand (test-suite runner) ------------------------

    chk = sub.add_parser(
        "check",
        help="Default test suite: Cat 4 (ingestion integrity) + Cat 5 "
        "(gap detection). One command, unified card, designed for daily "
        "/ nightly diagnostic runs against your own graphs.",
    )
    chk.add_argument("--adapter", required=True)
    _add_db_or_api_args(chk)
    chk.add_argument(
        "--auto-discover",
        action="store_true",
        help="include every non-empty NODE and REL table discovered.",
    )
    chk.add_argument("--node-tables", nargs="+", metavar="TABLE")
    chk.add_argument("--edge-tables", nargs="+", metavar="TABLE")
    chk.add_argument("--kg-path", metavar="PATH")
    chk.add_argument("--collection-name", metavar="NAME")
    chk.add_argument(
        "--no-homology",
        action="store_true",
        help="skip the Cat 5 Ripser pass (no Betti-1 reading).",
    )
    chk.add_argument(
        "--betti-max-nodes",
        type=int,
        default=2000,
        help="skip homology when the largest component exceeds this size.",
    )
    chk.add_argument(
        "--json",
        metavar="PATH",
        nargs="?",
        const=_JSON_STDOUT,
        help="write combined report as JSON; PATH omitted, or '-': print it on stdout instead (the human text goes to stderr)",
    )
    chk.set_defaults(func=cmd_check)

    # --- cat5 subcommand ---------------------------------------------

    c5 = sub.add_parser(
        "cat5",
        help="Run Category 5 (The Missing Room — gap detection) against a "
        "system. External (L3) reading only: components, bridges, Betti-1 on "
        "the largest component, and candidate cross-component gaps.",
    )
    c5.add_argument("--adapter", required=True)
    _add_db_or_api_args(c5)
    c5.add_argument(
        "--auto-discover",
        action="store_true",
        help="include every non-empty NODE and REL table discovered on "
        "the database, minus operational infrastructure.",
    )
    c5.add_argument(
        "--node-tables",
        nargs="+",
        metavar="TABLE",
        help="node tables to include (overrides default and --auto-discover)",
    )
    c5.add_argument(
        "--edge-tables",
        nargs="+",
        metavar="TABLE",
        help="edge tables to include in the snapshot",
    )
    c5.add_argument(
        "--kg-path",
        metavar="PATH",
        help="(mempalace) SQLite knowledge graph path override",
    )
    c5.add_argument(
        "--collection-name",
        metavar="NAME",
        help="(mempalace/flat) ChromaDB collection name",
    )
    c5.add_argument(
        "--seeded-gaps",
        metavar="YAML",
        help="YAML file with a `missing_edges: [[src_id, tgt_id], ...]` list "
        "of known-missing edges. Enables gap recall/precision scoring.",
    )
    c5.add_argument(
        "--no-homology",
        action="store_true",
        help="skip the Ripser pass (no Betti-1 reading). Useful when "
        "ripser is not installed or the largest component is huge.",
    )
    c5.add_argument(
        "--betti-max-nodes",
        type=int,
        default=2000,
        help="skip homology when the largest component exceeds this size. Default: 2000.",
    )
    c5.add_argument(
        "--min-component-size",
        type=int,
        default=3,
        help="candidate-gap pairs only consider components with at least "
        "this many nodes on both sides. Filters out orphan-pair noise. "
        "Default: 3.",
    )
    c5.add_argument(
        "--max-type-prevalence",
        type=float,
        default=0.5,
        help="entity types present in more than this fraction of sized "
        "components are treated as universal and don't score. Default 0.5.",
    )
    c5.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="keep the top-K candidate gaps by score. The report still "
        "records how many pairs were considered. Default: 20.",
    )
    c5.add_argument(
        "--json",
        metavar="PATH",
        nargs="?",
        const=_JSON_STDOUT,
        help="write full report as JSON; PATH omitted, or '-': print it on stdout instead (the human text goes to stderr)",
    )
    c5.set_defaults(func=cmd_cat5)

    # --- cat3 subcommand ---------------------------------------------

    c3 = sub.add_parser(
        "cat3",
        help="Run Category 3 (The Dissonance — contradiction detection) "
        "against a system. Reads the structured ContradictionPair[] "
        "channel (adapter.get_contradiction_pairs) and reports the "
        "(structural − flat) detection-rate delta.",
    )
    c3.add_argument("--adapter", required=True)
    _add_db_or_api_args(c3)
    c3.add_argument(
        "--collection-name",
        metavar="NAME",
        help="(mempalace/flat) ChromaDB collection name",
    )
    c3.add_argument(
        "--kg-path",
        metavar="PATH",
        help="(mempalace) SQLite knowledge graph path override",
    )
    c3.add_argument(
        "--flat-detection-rate",
        type=float,
        default=0.0,
        help="flat-baseline contradiction detection rate for the "
        "(structural − flat) delta. Default 0.0 — a flat retriever "
        "surfaces no structured pairs by construction.",
    )
    c3.add_argument(
        "--json",
        metavar="PATH",
        nargs="?",
        const=_JSON_STDOUT,
        help="write full report as JSON; PATH omitted, or '-': print it on stdout instead (the human text goes to stderr)",
    )
    c3.set_defaults(func=cmd_cat3)

    # --- cat6 subcommand ---------------------------------------------

    c6 = sub.add_parser(
        "cat6",
        help="Run Category 6 (The Archive — temporal supersession) against "
        "a system. Verifies the reserved _superseded_by edge property is "
        "derived from supersedes edges and reports the (structural − flat) "
        "supersession-completeness delta.",
    )
    c6.add_argument("--adapter", required=True)
    _add_db_or_api_args(c6)
    c6.add_argument(
        "--collection-name",
        metavar="NAME",
        help="(mempalace/flat) ChromaDB collection name",
    )
    c6.add_argument(
        "--kg-path",
        metavar="PATH",
        help="(mempalace) SQLite knowledge graph path override",
    )
    c6.add_argument(
        "--flat-completeness",
        type=float,
        default=0.0,
        help="flat-baseline supersession completeness for the "
        "(structural − flat) delta. Default 0.0 — a flat retriever has "
        "no edges and no _superseded_by field.",
    )
    c6.add_argument(
        "--json",
        metavar="PATH",
        nargs="?",
        const=_JSON_STDOUT,
        help="write full report as JSON; PATH omitted, or '-': print it on stdout instead (the human text goes to stderr)",
    )
    c6.set_defaults(func=cmd_cat6)

    # --- cat2c subcommand --------------------------------------------

    c2c = sub.add_parser(
        "cat2c",
        help="Multi-hop recall scorecard from retrieval result JSONs. "
        "Compares Condition A (flat) / B (full pipeline) / C (structure "
        "disabled) by hop depth.",
    )
    c2c.add_argument("--flat", metavar="JSON", help="retrieve-results JSON for Condition A")
    c2c.add_argument(
        "--graph",
        required=True,
        metavar="JSON",
        help="retrieve-results JSON for Condition B (system under test)",
    )
    c2c.add_argument(
        "--no-structure",
        metavar="JSON",
        help="retrieve-results JSON for Condition C (structure disabled)",
    )
    c2c.add_argument("--flat-label", help="custom label for Condition A")
    c2c.add_argument("--graph-label", help="custom label for Condition B")
    c2c.add_argument("--no-structure-label", help="custom label for Condition C")
    c2c.add_argument(
        "--json",
        metavar="PATH",
        nargs="?",
        const=_JSON_STDOUT,
        help="write full report as JSON; PATH omitted, or '-': print it on stdout instead (the human text goes to stderr)",
    )
    c2c.set_defaults(func=cmd_cat2c)

    # --- cat9 subcommand ---------------------------------------------
    c9 = sub.add_parser(
        "cat9",
        help="Run Category 9 (harness integration — The Handshake). "
        "9b (default) probes each declared harness surface to verify "
        "external callers can reach the memory system. 9a hands a model the "
        "memory tool and measures whether it invokes it (mock runner by "
        "default; --runner ollama for a free local model). 9c–9g are "
        "spec'd — see docs/sme_spec_v8.md.",
    )
    c9.add_argument("--adapter", required=True)
    _add_db_or_api_args(c9)
    c9.add_argument(
        "--subtest",
        default="9b",
        choices=["9a", "9b"],
        help="Which Cat 9 sub-test to run (default: 9b call-through success; "
        "9a invocation rate needs --questions).",
    )
    c9.add_argument(
        "--questions", metavar="YAML", help="9a: corpus questions.yaml to ask"
    )
    c9.add_argument("--limit", type=_positive_int, default=None, help="9a: cap the questions")
    c9.add_argument(
        "--runner",
        default="mock",
        choices=["mock", "ollama", "anthropic"],
        help="9a: model runner (default mock: no model, no cost; ollama: a "
        "local model, no API cost; anthropic: spends API credit and needs "
        "--confirm-cost)",
    )
    c9.add_argument("--model", default=None, help="9a: model id for the runner")
    c9.add_argument(
        "--invocation-mode",
        default="auto",
        choices=["auto", "forced"],
        help="9a: auto lets the model choose (what 9a measures); forced makes "
        "the first turn call the tool",
    )
    c9.add_argument(
        "--max-turns", type=_positive_int, default=6, help="9a: tool-loop cap per question"
    )
    c9.add_argument(
        "--mock-mode",
        default="always",
        choices=["always", "never", "hop_threshold"],
        help="9a mock runner policy",
    )
    c9.add_argument(
        "--max-hops", type=int, default=2, help="9a mock hop_threshold: deepest hop it invokes on"
    )
    c9.add_argument("--ollama-url", default=None, help="9a ollama base URL")
    c9.add_argument(
        "--tool",
        default="manifest",
        choices=["manifest", "search"],
        help="9a: the adapter's declared harness manifest, or one search tool "
        "over the adapter's query() (the same surface for every adapter)",
    )
    c9.add_argument(
        "--confirm-cost",
        action="store_true",
        help="9a: allow the anthropic runner to spend API credit",
    )
    c9.add_argument(
        "--json",
        metavar="PATH",
        nargs="?",
        const=_JSON_STDOUT,
        help="write full report as JSON; PATH omitted, or '-': print it on stdout instead (the human text goes to stderr)",
    )
    c9.set_defaults(func=cmd_cat9)

    # --- compile-wiki subcommand (Karpathy D2) ------------------------

    cw = sub.add_parser(
        "compile-wiki",
        help="Compile a raw .md vault into Karpathy-style wiki + index "
        "for Condition D2 (LLM-compiled context). One-time per corpus + "
        "per change. Output is the directory you point "
        "`--adapter karpathy-compiled --db <path>` at.",
    )
    cw.add_argument(
        "--vault",
        required=True,
        metavar="DIR",
        help="raw vault directory (read recursively for .md)",
    )
    cw.add_argument(
        "--output",
        required=True,
        metavar="DIR",
        help="where to write wiki/, index.md, and _manifest.json",
    )
    cw.add_argument(
        "--llm-provider",
        choices=["stub", "openai", "anthropic", "openrouter"],
        default="stub",
        help="stub = deterministic no-LLM summaries (useful for smoke "
        "tests and sanity baselines); openai / anthropic / openrouter = "
        "real LLM calls. Keys are read from the system keyring "
        "(service=openai / anthropic / openrouter) without echoing; "
        "openai falls back to OPENAI_API_KEY env var.",
    )
    cw.add_argument(
        "--llm-model",
        default="gpt-4o-mini",
        help="model name. Default gpt-4o-mini for --llm-provider openai. "
        "When --llm-provider is anthropic or openrouter and --llm-model "
        "is left at the default, the provider's default kicks in "
        "(claude-sonnet-4-6 for anthropic, openai/gpt-4o-2024-08-06 for "
        "openrouter).",
    )
    cw.add_argument(
        "--summary-words",
        type=int,
        default=300,
        help="target word count per article in the prompt (default: 300).",
    )
    cw.add_argument(
        "--force",
        action="store_true",
        help="recompile every note regardless of cache.",
    )
    cw.add_argument(
        "--json",
        nargs="?",
        const=_JSON_STDOUT,
        type=_json_stdout_only,
        metavar="-",
        help="print one JSON document on stdout (this verb prints text only, so the document is an envelope: "
        "command, ok, exit_code and its output lines); the text goes to stderr",
    )
    cw.set_defaults(func=cmd_compile_wiki)

    # --- candidate-strategy subcommand (closes #57) -------------------

    cs = sub.add_parser(
        "candidate-strategy",
        help="A/B/C ablation of palace-daemon's candidate retrieval "
        "strategies (vector / union / hybrid). Reports per-strategy "
        "R@5/10, MRR, latency, and a strategy-flip diagnostic.",
    )
    cs.add_argument(
        "--queries",
        required=True,
        type=Path,
        help="Labeled query JSON (palace-daemon rerank_eval_queries shape).",
    )
    cs.add_argument(
        "--api-url",
        default=None,
        help="Daemon base URL. Defaults to PALACE_DAEMON_URL env or http://localhost:8085.",
    )
    cs.add_argument(
        "--api-key",
        default=None,
        help="X-API-Key for the daemon. Defaults to PALACE_API_KEY env.",
    )
    cs.add_argument(
        "--strategies",
        nargs="+",
        default=None,
        help="Strategies to ablate (default: vector union hybrid).",
    )
    cs.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Per-query candidate pool size (default: 20). Mutually exclusive with --limits.",
    )
    cs.add_argument(
        "--limits",
        type=int,
        nargs="+",
        default=None,
        help="Multi-limit sweep — runs each strategy at every K in the "
        "list (e.g. --limits 5 10 20 50). Shows how the top-K cliff "
        "shifts across strategies. Mutually exclusive with --limit.",
    )
    cs.add_argument(
        "--json",
        type=Path,
        default=None,
        metavar="PATH",
        nargs="?",
        const=_JSON_STDOUT,
        help="Output JSON path; PATH omitted, or '-': print it on stdout instead (the human text goes to stderr)",
    )
    cs.set_defaults(func=cmd_candidate_strategy)

    # --- longmemeval subcommand (issue #17 — E2E QA scoring) ----------

    lm = sub.add_parser(
        "longmemeval",
        help="Run LongMemEval E2E QA through an SME adapter — reports "
        "both R@5 retrieval recall and judge-scored QA accuracy "
        "plus the retrieval/QA gap per category.",
    )
    lm.add_argument(
        "--adapter",
        required=True,
        help="Adapter to run the LongMemEval haystack through. The harness "
        "currently wires {full-context, flat, karpathy-compiled, "
        "mempalace, mempalace-daemon}.",
    )
    lm.add_argument(
        "--questions",
        required=True,
        metavar="JSON",
        help="Path to the dataset JSON. --corpus longmemeval (default): "
        "longmemeval_oracle.json / _s / _m. --corpus locomo: "
        "locomo10.json.",
    )
    lm.add_argument(
        "--corpus",
        default="longmemeval",
        choices=["longmemeval", "locomo"],
        help="Dataset shape. 'longmemeval' (default) = one haystack per "
        "question. 'locomo' = one conversation per sample (questions "
        "grouped by sample_id, ingested per sample; cat-5 adversarial "
        "judged abstention-aware). Composes with --age-fused / --kind.",
    )
    lm.add_argument(
        "--answer-model",
        default="gpt-4.1-mini",
        help="Reader model (turns retrieved context into an answer the "
        "judge can score). Default: gpt-4.1-mini.",
    )
    lm.add_argument(
        "--judge",
        default="gpt-4o-2024-08-06",
        help="Judge model. Default: gpt-4o-2024-08-06 (LongMemEval canon).",
    )
    lm.add_argument(
        "--max-questions",
        type=int,
        default=None,
        help="Smoke-test cap on number of questions.",
    )
    lm.add_argument(
        "--skip-judge",
        action="store_true",
        help="Skip reader + judge entirely. Reports R@5 only — useful "
        "for an API-key-free retrieval-only run.",
    )
    lm.add_argument(
        "--skip-reader",
        action="store_true",
        help="Feed the raw retrieved context to the judge instead of "
        "running a reader pass. Diagnostic mode — not apples-to-apples "
        "with published LongMemEval numbers.",
    )
    lm.add_argument(
        "--json",
        type=Path,
        default=None,
        metavar="PATH",
        nargs="?",
        const=_JSON_STDOUT,
        help="Where to write the report JSON; PATH omitted, or '-': print it on stdout instead (the human text goes to stderr)",
    )
    lm.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Where per-question vaults are materialized (default: tmpdir).",
    )
    lm.add_argument(
        "--api-url",
        help="(mempalace-daemon) HTTP base URL, e.g. http://localhost:8085.",
    )
    lm.add_argument(
        "--api-key",
        help="(mempalace-daemon) X-API-Key. Defaults to PALACE_API_KEY env.",
    )
    lm.add_argument(
        "--kind",
        help="(mempalace-daemon) /search kind filter. Default 'content'.",
    )
    lm.set_defaults(func=cmd_longmem)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if args.json is not None and str(args.json) == _JSON_STDOUT:
        return _run_json_to_stdout(args)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
