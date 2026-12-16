"""Unified command-line interface for graphapp (AML, TPRM, KRIs, GNN, and servers).

Run as an installed command::

    graphapp --help

Or directly as a module::

    python3 -m src.cli --help

Thin orchestration layer only — every subcommand delegates directly to the
analytics core (``src.pipeline``, ``src.tprm_pipeline``, ``src.models``,
``src.transforms``, ``src.ingestion``, ``src.gnn``).
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, List, Optional, Sequence

import pandas as pd

from src.config import DBPaths, ModelParams, TPRMConfig
from src.graphs.centrality import centrality_table
from src.graphs.entity_resolution import choose_canonical_names, cluster_duplicate_candidates
from src.graphs.loading import GraphNotBuiltError, load_graph_from_store
from src.graphs.temporal import pass_through_history
from src.graphs.tprm import fourth_party_centrality_table, load_tprm_graph_from_store
from src.ingestion import sqlite_store
from src.ingestion.data_quality import default_checks, run_data_quality_report
from src.ingestion.tprm_quality import run_tprm_quality_report
from src.ingestion.tprm_store import load_tprm_csvs, read_tprm_dataset
from src.models.aml_kri import build_aml_kri_context, evaluate_aml_kris
from src.models.kri import (
    KRICategory,
    KRIResult,
    persist_kri_snapshot,
    read_kri_history,
    summarize_rag_counts,
)
from src.models.risk_scoring import RiskContext, compute_risk_scores
from src.models.tprm_kri import build_tprm_kri_context, evaluate_tprm_kris
from src.models.tprm_risk import TPRMRiskContext, compute_tprm_risk_scores
from src.pipeline import GraphPipeline
from src.tprm_pipeline import TPRMPipeline
from src.transforms.entity_resolution import (
    find_candidate_duplicate_pairs,
    name_transaction_counts,
)
from src.transforms.temporal import split_into_windows
from src.transforms.tprm import cascade_impact_table, find_tprm_duplicate_vendors


def _print_output(data: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2, default=str))
        return
    if isinstance(data, pd.DataFrame):
        if data.empty:
            print("(no rows)")
        else:
            print(data.to_string(index=False))
        return
    print(data)


def _format_kri_table(results: Sequence[KRIResult]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "rag": r.rag_status,
                "category": r.category,
                "kri_id": r.kri_id,
                "name": r.name,
                "value": r.formatted_value,
                "thresholds": r.formatted_thresholds,
                "owner": r.owner,
                "top_drivers": ", ".join(r.top_drivers[:3]),
            }
            for r in results
        ]
    )


def _kris_to_dicts(results: Sequence[KRIResult]) -> List[dict]:
    return [
        {
            "kri_id": r.kri_id,
            "name": r.name,
            "domain": r.domain,
            "category": r.category,
            "value": r.value,
            "formatted_value": r.formatted_value,
            "rag_status": r.rag_status,
            "thresholds": r.formatted_thresholds,
            "owner": r.owner,
            "top_drivers": r.top_drivers,
        }
        for r in results
    ]


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def _cmd_status(args: argparse.Namespace) -> int:
    db_paths = DBPaths()
    tprm_cfg = TPRMConfig()
    status = {
        "aml": {
            "db_path": str(db_paths.db_url),
            "db_exists": db_paths.db_url.exists(),
        },
        "tprm": {
            "db_path": str(tprm_cfg.db_url),
            "db_exists": tprm_cfg.db_url.exists(),
            "csv_dir": str(tprm_cfg.data_dir),
            "csv_dir_exists": tprm_cfg.data_dir.exists(),
        },
    }
    if db_paths.db_url.exists():
        try:
            runs = sqlite_store.read_table(db_paths.db_url, db_paths.pipeline_runs_table, 100)
            status["aml"]["pipeline_runs"] = len(runs)
            if not runs.empty:
                status["aml"]["latest_run_id"] = str(runs.iloc[-1]["run_id"])
        except Exception:
            status["aml"]["pipeline_runs"] = 0

    if tprm_cfg.db_url.exists():
        try:
            runs = sqlite_store.read_table(tprm_cfg.db_url, tprm_cfg.pipeline_runs_table, 100)
            status["tprm"]["pipeline_runs"] = len(runs)
            if not runs.empty:
                status["tprm"]["latest_run_id"] = str(runs.iloc[-1]["run_id"])
        except Exception:
            status["tprm"]["pipeline_runs"] = 0

    if args.json:
        _print_output(status, as_json=True)
    else:
        for domain, info in status.items():
            print(f"[{domain.upper()}]")
            for k, v in info.items():
                print(f"  {k}: {v}")
    return 0


def _cmd_pipeline(args: argparse.Namespace) -> int:
    if args.pipeline_domain == "aml":
        pipeline = GraphPipeline(DBPaths(), ModelParams())
        pipeline.run()
        payload = {
            "domain": "aml",
            "run_id": pipeline.run_id,
            "raw_rows": len(pipeline.raw_data) if pipeline.raw_data is not None else 0,
            "edge_rows": len(pipeline.edge_table) if pipeline.edge_table is not None else 0,
            "node_rows": len(pipeline.node_table) if pipeline.node_table is not None else 0,
        }
    else:
        t_pipeline = TPRMPipeline(TPRMConfig())
        t_pipeline.run()
        payload = {
            "domain": "tprm",
            "run_id": t_pipeline.run_id,
            "vendor_rows": len(t_pipeline.dataset.vendors) if t_pipeline.dataset else 0,
            "fourth_party_rows": len(t_pipeline.dataset.fourth_parties)
            if t_pipeline.dataset
            else 0,
            "edge_rows": len(t_pipeline.edge_table) if t_pipeline.edge_table is not None else 0,
            "node_rows": len(t_pipeline.node_table) if t_pipeline.node_table is not None else 0,
        }
    _print_output(payload, as_json=args.json)
    return 0


def _evaluate_domain_kris(
    domain: str, category: Optional[KRICategory], window: Optional[str]
) -> List[KRIResult]:
    if domain == "aml":
        ctx = build_aml_kri_context(DBPaths(), ModelParams(), window=window or "M")
        return evaluate_aml_kris(ctx, category=category)
    t_ctx = build_tprm_kri_context(TPRMConfig(), window=window or "Q")
    return evaluate_tprm_kris(t_ctx, category=category)


def _cmd_kri(args: argparse.Namespace) -> int:
    domains = ["aml", "tprm"] if args.domain == "all" else [args.domain]

    if args.kri_action == "show":
        out_json = {}
        for dom in domains:
            results = _evaluate_domain_kris(dom, args.category, args.window)
            counts = summarize_rag_counts(results)
            if args.json:
                out_json[dom] = {"summary_counts": counts, "kris": _kris_to_dicts(results)}
            else:
                print(
                    f"\n=== {dom.upper()} KRI Scorecard "
                    f"(RED={counts['RED']}, AMBER={counts['AMBER']}, GREEN={counts['GREEN']}) ==="
                )
                _print_output(_format_kri_table(results), as_json=False)
        if args.json:
            _print_output(out_json, as_json=True)
        return 0

    if args.kri_action == "snapshot":
        snaps = []
        for dom in domains:
            results = _evaluate_domain_kris(dom, None, args.window)
            if dom == "aml":
                cfg = DBPaths()
                ts = persist_kri_snapshot(results, cfg.db_url, cfg.kri_history_table)
            else:
                tcfg = TPRMConfig()
                ts = persist_kri_snapshot(results, tcfg.db_url, tcfg.kri_history_table)
            snaps.append(
                {
                    "domain": dom,
                    "evaluated_at": ts,
                    "recorded_count": len(results),
                    "summary_counts": summarize_rag_counts(results),
                }
            )
        _print_output(snaps, as_json=args.json)
        return 0

    # history
    if args.domain == "aml":
        cfg = DBPaths()
        hist = read_kri_history(cfg.db_url, cfg.kri_history_table, limit=args.limit)
    else:
        tcfg = TPRMConfig()
        hist = read_kri_history(tcfg.db_url, tcfg.kri_history_table, limit=args.limit)
    _print_output(hist.to_dict(orient="records") if args.json else hist, as_json=args.json)
    return 0


def _cmd_tprm(args: argparse.Namespace) -> int:
    cfg = TPRMConfig()
    try:
        dataset = read_tprm_dataset(cfg)
    except Exception as exc:
        raise GraphNotBuiltError(
            f"TPRM database not built at {cfg.db_url}. Run 'graphapp pipeline tprm' first."
        ) from exc

    if args.tprm_action == "cascade":
        df = cascade_impact_table(dataset.dependencies, dataset.vendors, dataset.fourth_parties)
        df = df.head(args.top)
        _print_output(df.to_dict(orient="records") if args.json else df, as_json=args.json)
        return 0

    if args.tprm_action == "risk":
        graph = load_tprm_graph_from_store(cfg)
        fp_cent = fourth_party_centrality_table(
            graph, dataset.fourth_parties, total_vendors=len(dataset.vendors)
        )
        ctx = TPRMRiskContext(
            vendors=dataset.vendors,
            fourth_parties=dataset.fourth_parties,
            dependencies=dataset.dependencies,
            fourth_party_centrality=fp_cent,
            events=dataset.events,
            transactions=dataset.transactions,
            artifacts=dataset.artifacts,
            lifecycle_transitions=dataset.lifecycle_transitions,
        )
        df = compute_tprm_risk_scores(ctx).head(args.top).round(4)
        _print_output(df.to_dict(orient="records") if args.json else df, as_json=args.json)
        return 0

    if args.tprm_action == "duplicates":
        df = find_tprm_duplicate_vendors(dataset.vendors, threshold=args.threshold)
        _print_output(df.to_dict(orient="records") if args.json else df, as_json=args.json)
        return 0

    # quality
    issues = run_tprm_quality_report(dataset)
    rows = [
        {
            "check_name": i.check_name,
            "affected_rows": i.affected_rows,
            "total_rows": i.total_rows,
            "affected_pct": f"{i.affected_fraction:.1%}",
            "examples": ", ".join(i.examples),
        }
        for i in issues
    ]
    _print_output(rows if args.json else pd.DataFrame(rows), as_json=args.json)
    return 0


def _cmd_aml(args: argparse.Namespace) -> int:
    db_paths = DBPaths()
    mp = ModelParams()
    raw = sqlite_store.read_table(db_paths.db_url, db_paths.raw_data_table, db_paths.max_rows)

    if args.aml_action == "risk":
        graph = load_graph_from_store(db_paths, mp)
        node_table = sqlite_store.read_table(
            db_paths.db_url, db_paths.node_data_table, db_paths.max_rows
        )
        cent = centrality_table(graph, extended=True)
        windows = split_into_windows(raw, mp.date_field, "M")
        pt_hist = pass_through_history(windows, mp)
        ctx = RiskContext(
            centrality_table=cent,
            node_table=node_table,
            pass_through_history=pt_hist,
            nodes_col=mp.nodes_col,
            source=mp.source,
            target=mp.target,
            raw_data=raw,
            date_field=mp.date_field,
        )
        df = compute_risk_scores(ctx).head(args.top).round(4)
        _print_output(df.to_dict(orient="records") if args.json else df, as_json=args.json)
        return 0

    if args.aml_action == "duplicates":
        names = pd.concat([raw[mp.source], raw[mp.target]]).dropna().astype(str).tolist()
        pairs = find_candidate_duplicate_pairs(names, threshold=args.threshold)
        clustered = cluster_duplicate_candidates(pairs)
        counts = name_transaction_counts(raw, mp.source, mp.target)
        df = choose_canonical_names(clustered, counts)
        _print_output(df.to_dict(orient="records") if args.json else df, as_json=args.json)
        return 0

    # quality
    checks = default_checks(
        mp.source, mp.target, mp.calc_field, mp.country_code_fields, mp.entity_type_fields
    )
    issues = run_data_quality_report(raw, checks)
    rows = [
        {
            "check_name": i.check_name,
            "affected_rows": i.affected_rows,
            "total_rows": i.total_rows,
            "affected_pct": f"{i.affected_fraction:.1%}",
            "examples": ", ".join(i.examples),
        }
        for i in issues
    ]
    _print_output(rows if args.json else pd.DataFrame(rows), as_json=args.json)
    return 0


def _cmd_gnn(args: argparse.Namespace) -> int:
    from src.gnn.experiment import default_predictors, run_tprm_link_prediction_experiment
    from src.gnn.models import GraphSAGEConfig

    cfg = TPRMConfig()
    dataset = read_tprm_dataset(cfg) if cfg.db_url.exists() else load_tprm_csvs(cfg.data_dir)
    sage_cfg = GraphSAGEConfig(epochs=args.epochs, seed=args.seed)
    predictors = default_predictors(sage_config=sage_cfg, include_graphsage=not args.no_graphsage)
    output_dir = Path(args.output_dir) if args.output_dir else cfg.db_dir / "results" / "gnn"

    result = run_tprm_link_prediction_experiment(
        dataset,
        predictors=predictors,
        seed=args.seed,
        top_k_blind_spots=args.top_k,
        output_dir=output_dir,
    )
    if args.json:
        _print_output(
            {
                "metrics": [m.to_dict() for m in result.metrics],
                "blind_spot_predictions": result.blind_spot_predictions.to_dict(orient="records"),
                "output_dir": str(output_dir),
            },
            as_json=True,
        )
    else:
        print("\n=== GNN Link-Prediction Benchmark (TPRM Missing Dependencies) ===")
        _print_output(result.comparison_table, as_json=False)
        print(f"\nArtifacts saved to: {output_dir}")
        if not result.blind_spot_predictions.empty:
            print("\nTop candidate missing fourth-party dependencies (blind-spot vendors):")
            _print_output(result.blind_spot_predictions.head(12), as_json=False)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    if args.serve_target == "api":
        import uvicorn

        uvicorn.run(
            "src.api.main:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return 0

    from src.viz.app import app

    app.run(host=args.host, port=args.port, debug=not args.no_debug)
    return 0


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="graphapp",
        description="Graph analytics CLI for AML transaction networks, TPRM, KRIs, and GNNs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # status
    p_status = sub.add_parser("status", help="Inspect AML and TPRM database status and run counts")
    p_status.add_argument("--json", action="store_true", help="Emit JSON output")
    p_status.set_defaults(func=_cmd_status)

    # pipeline
    p_pipe = sub.add_parser("pipeline", help="Run versioned AML or TPRM ingestion pipelines")
    pipe_sub = p_pipe.add_subparsers(dest="pipeline_domain", required=True)
    for dom, desc in [("aml", "Run AML GraphPipeline"), ("tprm", "Run TPRM TPRMPipeline")]:
        p_d = pipe_sub.add_parser(dom, help=desc)
        p_d.add_argument("--json", action="store_true", help="Emit JSON output")
        p_d.set_defaults(func=_cmd_pipeline)

    # kri
    p_kri = sub.add_parser("kri", help="Evaluate, snapshot, and inspect KRI RAG scorecards")
    kri_sub = p_kri.add_subparsers(dest="kri_action", required=True)

    p_kri_show = kri_sub.add_parser("show", help="Evaluate and display KRI RAG scorecard")
    p_kri_show.add_argument("--domain", choices=["aml", "tprm", "all"], default="all")
    p_kri_show.add_argument("--category", choices=["leading", "diagnostic"], default=None)
    p_kri_show.add_argument("--window", default=None, help="Time window alias (e.g. M, Q, Y)")
    p_kri_show.add_argument("--json", action="store_true", help="Emit JSON output")
    p_kri_show.set_defaults(func=_cmd_kri)

    p_kri_snap = kri_sub.add_parser("snapshot", help="Evaluate and persist a KRI snapshot")
    p_kri_snap.add_argument("--domain", choices=["aml", "tprm", "all"], default="all")
    p_kri_snap.add_argument("--window", default=None)
    p_kri_snap.add_argument("--json", action="store_true", help="Emit JSON output")
    p_kri_snap.set_defaults(func=_cmd_kri)

    p_kri_hist = kri_sub.add_parser("history", help="Show persisted KRI snapshot history")
    p_kri_hist.add_argument("--domain", choices=["aml", "tprm"], default="tprm")
    p_kri_hist.add_argument("--limit", type=int, default=20)
    p_kri_hist.add_argument("--json", action="store_true", help="Emit JSON output")
    p_kri_hist.set_defaults(func=_cmd_kri)

    # tprm
    p_tprm = sub.add_parser("tprm", help="Run Third-Party Risk Management analytics")
    tprm_sub = p_tprm.add_subparsers(dest="tprm_action", required=True)

    p_t_cas = tprm_sub.add_parser("cascade", help="Rank fourth parties by failure blast radius")
    p_t_cas.add_argument("--top", type=int, default=10)
    p_t_cas.add_argument("--json", action="store_true")
    p_t_cas.set_defaults(func=_cmd_tprm)

    p_t_risk = tprm_sub.add_parser("risk", help="Rank vendors by 6-signal composite risk score")
    p_t_risk.add_argument("--top", type=int, default=10)
    p_t_risk.add_argument("--json", action="store_true")
    p_t_risk.set_defaults(func=_cmd_tprm)

    p_t_dup = tprm_sub.add_parser("duplicates", help="Find exact and fuzzy duplicate vendor names")
    p_t_dup.add_argument("--threshold", type=float, default=85.0)
    p_t_dup.add_argument("--json", action="store_true")
    p_t_dup.set_defaults(func=_cmd_tprm)

    p_t_dq = tprm_sub.add_parser("quality", help="Run TPRM data-quality & governance checks")
    p_t_dq.add_argument("--json", action="store_true")
    p_t_dq.set_defaults(func=_cmd_tprm)

    # aml
    p_aml = sub.add_parser("aml", help="Run AML transaction-network analytics")
    aml_sub = p_aml.add_subparsers(dest="aml_action", required=True)

    p_a_risk = aml_sub.add_parser("risk", help="Rank accounts by 6-signal composite risk score")
    p_a_risk.add_argument("--top", type=int, default=10)
    p_a_risk.add_argument("--json", action="store_true")
    p_a_risk.set_defaults(func=_cmd_aml)

    p_a_dup = aml_sub.add_parser("duplicates", help="Find fuzzy duplicate account names")
    p_a_dup.add_argument("--threshold", type=float, default=90.0)
    p_a_dup.add_argument("--json", action="store_true")
    p_a_dup.set_defaults(func=_cmd_aml)

    p_a_dq = aml_sub.add_parser("quality", help="Run AML data-quality checks")
    p_a_dq.add_argument("--json", action="store_true")
    p_a_dq.set_defaults(func=_cmd_aml)

    # gnn
    p_gnn = sub.add_parser("gnn", help="Run GNN experimentation benchmarks")
    gnn_sub = p_gnn.add_subparsers(dest="gnn_action", required=True)
    p_gnn_exp = gnn_sub.add_parser(
        "experiment", help="Run TPRM missing-dependency link-prediction benchmark"
    )
    p_gnn_exp.add_argument("--epochs", type=int, default=120)
    p_gnn_exp.add_argument("--seed", type=int, default=42)
    p_gnn_exp.add_argument("--top-k", type=int, default=3)
    p_gnn_exp.add_argument("--no-graphsage", action="store_true")
    p_gnn_exp.add_argument("--output-dir", default=None)
    p_gnn_exp.add_argument("--json", action="store_true")
    p_gnn_exp.set_defaults(func=_cmd_gnn)

    # serve
    p_serve = sub.add_parser("serve", help="Start the FastAPI service or Dash dashboard")
    serve_sub = p_serve.add_subparsers(dest="serve_target", required=True)

    p_api = serve_sub.add_parser("api", help="Run the FastAPI server via uvicorn")
    p_api.add_argument("--host", default="127.0.0.1")
    p_api.add_argument("--port", type=int, default=8000)
    p_api.add_argument("--reload", action="store_true")
    p_api.set_defaults(func=_cmd_serve)

    p_dash = serve_sub.add_parser("dashboard", help="Run the Dash web dashboard")
    p_dash.add_argument("--host", default="127.0.0.1")
    p_dash.add_argument("--port", type=int, default=8050)
    p_dash.add_argument("--no-debug", action="store_true")
    p_dash.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except GraphNotBuiltError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
