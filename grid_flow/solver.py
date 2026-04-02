"""DC power flow solvers (internal nodal and PyPSA LPF)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from .constants import EPS
from .model import (
    DispatchResult,
    EffectiveModel,
    apply_connection_point_metrics,
    build_topology,
    dispatch_connection_points,
    prepare_effective_model,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional PyPSA dependency
# ---------------------------------------------------------------------------

try:
    import pypsa  # type: ignore[import]

    PYPSA_AVAILABLE = True
    PYPSA_IMPORT_ERROR = ""
    logging.getLogger("pypsa").setLevel(logging.WARNING)
    logging.getLogger("pypsa.network.power_flow").setLevel(logging.WARNING)
except Exception as _exc:
    pypsa = None  # type: ignore[assignment]
    PYPSA_AVAILABLE = False
    PYPSA_IMPORT_ERROR = str(_exc)

# ---------------------------------------------------------------------------
# Stats factory
# ---------------------------------------------------------------------------

def empty_stats(engine: str = "") -> dict[str, Any]:
    """Return a zeroed-out stats dict for use before a solve is available."""
    return {
        "engine": engine,
        "total_gen_mw": 0.0,
        "total_load_mw": 0.0,
        "slack_id": "-",
        "slack_adjust_mw": 0.0,
        "max_loading_pct": 0.0,
        "overloaded_count": 0,
        "cp_dispatch_import_mw": 0.0,
        "cp_dispatch_export_mw": 0.0,
        "cp_dispatch_shortfall_mw": 0.0,
        "connection_point_count": 0,
        "connection_overloaded_count": 0,
        "min_connection_free_mw": 0.0,
        "attached_load_node_count": 0,
        "attached_load_transferred_mw": 0.0,
        "visual_line_count": 0,
    }


# ---------------------------------------------------------------------------
# Flow result builders
# ---------------------------------------------------------------------------

def _build_line_results(
    lines_df: pd.DataFrame,
    theta: np.ndarray,
    id_to_i: dict[str, int],
    visual_line_ids: set[str],
    had_error: bool,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for row in lines_df.itertuples(index=False):
        line_id = str(row.id)
        enabled = bool(row.active) and bool(row.separator_closed)
        visual_only = line_id in visual_line_ids
        flow = 0.0
        if not had_error and enabled and not visual_only:
            i = id_to_i.get(str(row.from_bus))
            j = id_to_i.get(str(row.to_bus))
            if i is not None and j is not None:
                flow = float((theta[i] - theta[j]) / max(float(row.x_pu), EPS))
        limit = float(row.limit_mw)
        records.append({
            "id": row.id,
            "flow_mw": flow,
            "loading_pct": abs(flow) / limit * 100.0 if limit > EPS else 0.0,
            "active": bool(row.active),
            "separator_closed": bool(row.separator_closed),
            "visual_only": visual_only,
        })
    return pd.DataFrame(records)


def _build_node_results(
    nodes_raw: pd.DataFrame,
    gen: np.ndarray,
    load: np.ndarray,
    net: np.ndarray,
    P: np.ndarray,
    theta: np.ndarray,
    cp_dispatch: np.ndarray,
) -> pd.DataFrame:
    f_nodes = nodes_raw.copy()
    f_nodes["gen_eff_mw"] = gen
    f_nodes["load_eff_mw"] = load
    f_nodes["net_user_mw"] = net
    f_nodes["net_balanced_mw"] = P
    f_nodes["angle_rad"] = theta
    f_nodes["connection_dispatch_mw"] = cp_dispatch
    return f_nodes


def _build_stats(
    *,
    gen: np.ndarray,
    load: np.ndarray,
    P: np.ndarray,
    net: np.ndarray,
    slack_i: int,
    slack_id: str,
    f_lines: pd.DataFrame,
    calc_lines: pd.DataFrame,
    engine: str,
    em: EffectiveModel,
    dr: DispatchResult,
    conn_stats: dict[str, Any],
) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "total_gen_mw": float(gen.sum()),
        "total_load_mw": float(load.sum()),
        "slack_id": slack_id,
        "slack_adjust_mw": float(P[slack_i] - net[slack_i]),
        "max_loading_pct": float(f_lines["loading_pct"].max()) if len(f_lines) else 0.0,
        "overloaded_count": int((f_lines["loading_pct"] > 100).sum()) if len(f_lines) else 0,
        "active_line_count": (
            int((calc_lines["active"] & calc_lines["separator_closed"]).sum())
            if len(calc_lines) else 0
        ),
        "engine": engine,
        "attached_load_node_count": em.attached_load_node_count,
        "attached_load_transferred_mw": em.attached_load_transferred_mw,
        "visual_line_count": em.visual_line_count,
        "cp_dispatch_import_mw": dr.import_mw,
        "cp_dispatch_export_mw": dr.export_mw,
        "cp_dispatch_shortfall_mw": dr.shortfall_mw,
    }
    stats.update(conn_stats)
    return stats


# ---------------------------------------------------------------------------
# Internal DC nodal solver
# ---------------------------------------------------------------------------

def run_internal_dc(
    nodes_df: pd.DataFrame,
    lines_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], str | None]:
    """B-theta DC power flow solved per connected component."""
    nodes_raw = nodes_df.copy()
    em = prepare_effective_model(nodes_raw, lines_df.copy())
    nodes = em.nodes
    calc_lines = em.calc_lines

    ids = nodes["id"].tolist()
    n = len(ids)
    dr = dispatch_connection_points(nodes, calc_lines)
    gen, load, cp_dispatch = dr.gen, dr.load, dr.cp_dispatch
    net = gen - load
    slack_i = int(nodes.index[nodes["is_slack"]][0])
    P = net.copy()
    theta = np.zeros(n, dtype=float)
    err: str | None = None

    if n == 0:
        err = "No nodes for solve."
    else:
        topo = build_topology(nodes, calc_lines)
        B = np.zeros((n, n), dtype=float)
        active_lines = calc_lines[calc_lines["active"] & calc_lines["separator_closed"]]

        for row in active_lines.itertuples(index=False):
            i = topo.id_to_i[str(row.from_bus)]
            j = topo.id_to_i[str(row.to_bus)]
            b = 1.0 / max(float(row.x_pu), EPS)
            B[i, i] += b
            B[j, j] += b
            B[i, j] -= b
            B[j, i] -= b

        for comp in topo.components:
            ref = slack_i if slack_i in comp else comp[0]
            others = [i for i in comp if i != ref]
            P[ref] = -float(P[others].sum()) if others else 0.0
            if not others:
                continue
            B_red = B[np.ix_(others, others)]
            if np.linalg.matrix_rank(B_red) < B_red.shape[0]:
                err = "Disconnected conducting network."
                break
            theta[others] = np.linalg.solve(B_red, P[others])

    id_to_i_full = {str(nid): i for i, nid in enumerate(ids)} if n > 0 else {}
    f_lines = _build_line_results(lines_df, theta, id_to_i_full, em.visual_line_ids, err is not None)
    f_nodes = _build_node_results(nodes_raw, gen, load, net, P, theta, cp_dispatch)
    f_nodes, conn_stats = apply_connection_point_metrics(f_nodes)
    stats = _build_stats(
        gen=gen, load=load, P=P, net=net, slack_i=slack_i,
        slack_id=str(nodes.at[slack_i, "id"]),
        f_lines=f_lines, calc_lines=calc_lines,
        engine="Internal DC", em=em, dr=dr, conn_stats=conn_stats,
    )
    return f_nodes, f_lines, stats, err


# ---------------------------------------------------------------------------
# PyPSA linear power flow
# ---------------------------------------------------------------------------

def run_pypsa_lpf(
    nodes_df: pd.DataFrame,
    lines_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], str | None]:
    """PyPSA linear power flow with graceful fallback to internal DC."""
    if not PYPSA_AVAILABLE:
        f_nodes, f_lines, stats, err = run_internal_dc(nodes_df, lines_df)
        stats["engine"] = "Internal DC (PyPSA missing)"
        return f_nodes, f_lines, stats, f"PyPSA missing: {PYPSA_IMPORT_ERROR}"

    nodes_raw = nodes_df.copy()
    em = prepare_effective_model(nodes_raw, lines_df.copy())
    nodes = em.nodes
    calc_lines = em.calc_lines

    dr = dispatch_connection_points(nodes, calc_lines)
    gen, load, cp_dispatch = dr.gen, dr.load, dr.cp_dispatch
    net = gen - load
    slack_i = int(nodes.index[nodes["is_slack"]][0])
    slack_id = str(nodes.at[slack_i, "id"])

    try:
        network = pypsa.Network()
        network.set_snapshots(["now"])

        for row in nodes.itertuples(index=False):
            network.add("Bus", str(row.id), v_nom=110.0)

        active_calc = calc_lines[calc_lines["active"] & calc_lines["separator_closed"]]
        for row in active_calc.itertuples(index=False):
            x = max(float(row.x_pu), EPS)
            network.add(
                "Line", str(row.id),
                bus0=str(row.from_bus), bus1=str(row.to_bus),
                x=x, r=max(1e-4, x * 0.01),
                s_nom=max(float(row.limit_mw), EPS),
            )

        network.add(
            "Generator", f"SLACK_{slack_id}",
            bus=slack_id, p_set=float(max(gen[slack_i], 0.0)), control="Slack",
        )
        for i, row in enumerate(nodes.itertuples(index=False)):
            nid = str(row.id)
            if nid != slack_id and float(gen[i]) > EPS:
                network.add("Generator", f"G_{nid}", bus=nid, p_set=float(gen[i]), control="PQ")
            if float(load[i]) > EPS:
                network.add("Load", f"D_{nid}", bus=nid, p_set=float(load[i]))

        network.lpf()
        snap = network.snapshots[0]
        P = (
            network.buses_t.p.loc[snap]
            .reindex(nodes["id"]).fillna(0.0).astype(float).to_numpy()
        )
        theta = (
            network.buses_t.v_ang.loc[snap]
            .reindex(nodes["id"]).fillna(0.0).astype(float).to_numpy()
        )

        records: list[dict[str, Any]] = []
        for row in lines_df.itertuples(index=False):
            line_id = str(row.id)
            enabled = bool(row.active) and bool(row.separator_closed)
            visual_only = line_id in em.visual_line_ids
            flow = 0.0
            if enabled and not visual_only and line_id in network.lines.index:
                flow = float(network.lines_t.p0.loc[snap, line_id])
            limit = float(row.limit_mw)
            records.append({
                "id": row.id,
                "flow_mw": flow,
                "loading_pct": abs(flow) / limit * 100.0 if limit > EPS else 0.0,
                "active": bool(row.active),
                "separator_closed": bool(row.separator_closed),
                "visual_only": visual_only,
            })

        f_lines = pd.DataFrame(records)
        f_nodes = _build_node_results(nodes_raw, gen, load, net, P, theta, cp_dispatch)
        f_nodes, conn_stats = apply_connection_point_metrics(f_nodes)
        stats = _build_stats(
            gen=gen, load=load, P=P, net=net, slack_i=slack_i, slack_id=slack_id,
            f_lines=f_lines, calc_lines=calc_lines,
            engine="PyPSA LPF", em=em, dr=dr, conn_stats=conn_stats,
        )
        return f_nodes, f_lines, stats, None

    except Exception as exc:
        logger.warning("PyPSA LPF failed, falling back to internal DC: %s", exc, exc_info=True)
        f_nodes, f_lines, stats, _ = run_internal_dc(nodes_df, lines_df)
        stats["engine"] = "Internal DC (PyPSA fallback)"
        return f_nodes, f_lines, stats, f"PyPSA LPF failed: {exc}"


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_power_flow(
    nodes_df: pd.DataFrame,
    lines_df: pd.DataFrame,
    engine: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], str | None]:
    """Dispatch to the requested solver."""
    if engine == "PyPSA LPF":
        return run_pypsa_lpf(nodes_df, lines_df)
    return run_internal_dc(nodes_df, lines_df)
