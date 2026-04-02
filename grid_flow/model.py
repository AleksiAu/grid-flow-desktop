"""Data model: default data, validation, topology and power-dispatch helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from .constants import (
    EPS,
    KIND_OPTIONS,
    LINE_COLUMNS,
    NODE_COLUMNS,
    is_negligible,
)


# ---------------------------------------------------------------------------
# Default data
# ---------------------------------------------------------------------------

def default_nodes_df() -> pd.DataFrame:
    rows = [
        {"id": "N1", "name": "Node 1", "kind": "producer",   "x": -9.5, "y":  9.5, "gen_mw": 210.0, "load_mw":  20.0, "is_slack": True,  "active": True},
        {"id": "N2", "name": "Node 2", "kind": "substation",  "x":  0.3, "y":  4.0, "gen_mw":   0.0, "load_mw":  25.0, "is_slack": False, "active": True},
        {"id": "N3", "name": "Node 3", "kind": "consumer",    "x":  4.8, "y":  2.9, "gen_mw":   0.0, "load_mw": 130.0, "is_slack": False, "active": True},
        {"id": "N4", "name": "Node 4", "kind": "substation",  "x":  2.5, "y":  0.6, "gen_mw":   0.0, "load_mw":  35.0, "is_slack": False, "active": True},
        {"id": "N5", "name": "Node 5", "kind": "consumer",    "x":  2.0, "y": -2.0, "gen_mw":   0.0, "load_mw":  95.0, "is_slack": False, "active": True},
        {"id": "N6", "name": "Node 6", "kind": "substation",  "x": -1.0, "y": -3.6, "gen_mw":   0.0, "load_mw":  15.0, "is_slack": False, "active": True},
        {"id": "N7", "name": "Node 7", "kind": "consumer",    "x": -2.2, "y": -7.0, "gen_mw":   0.0, "load_mw":  80.0, "is_slack": False, "active": True},
    ]
    return pd.DataFrame(rows, columns=NODE_COLUMNS)


def default_lines_df() -> pd.DataFrame:
    rows = [
        {"id": "L1", "from_bus": "N1", "to_bus": "N2", "x_pu": 0.18, "limit_mw": 220.0, "active": True, "separator_closed": True},
        {"id": "L2", "from_bus": "N2", "to_bus": "N3", "x_pu": 0.14, "limit_mw": 180.0, "active": True, "separator_closed": True},
        {"id": "L3", "from_bus": "N2", "to_bus": "N4", "x_pu": 0.16, "limit_mw": 180.0, "active": True, "separator_closed": True},
        {"id": "L4", "from_bus": "N4", "to_bus": "N5", "x_pu": 0.17, "limit_mw": 130.0, "active": True, "separator_closed": True},
        {"id": "L5", "from_bus": "N5", "to_bus": "N6", "x_pu": 0.15, "limit_mw": 120.0, "active": True, "separator_closed": True},
        {"id": "L6", "from_bus": "N6", "to_bus": "N7", "x_pu": 0.20, "limit_mw": 110.0, "active": True, "separator_closed": True},
    ]
    return pd.DataFrame(rows, columns=LINE_COLUMNS)


# ---------------------------------------------------------------------------
# ID generation
# ---------------------------------------------------------------------------

def next_free_id(prefix: str, existing: list[str]) -> str:
    """Return the lowest unused integer ID with the given prefix."""
    used: set[int] = set()
    for s in existing:
        t = str(s).strip()
        if t.startswith(prefix) and t[len(prefix):].isdigit():
            used.add(int(t[len(prefix):]))
    n = 1
    while n in used:
        n += 1
    return f"{prefix}{n}"


# ---------------------------------------------------------------------------
# Topology helpers
# ---------------------------------------------------------------------------

class Topology(NamedTuple):
    id_to_i: dict[str, int]
    neighbors: list[set[int]]
    components: list[list[int]]


def build_topology(nodes_df: pd.DataFrame, lines_df: pd.DataFrame) -> Topology:
    """Build adjacency graph and find connected components for active elements."""
    ids = nodes_df["id"].tolist()
    id_to_i: dict[str, int] = {str(nid): i for i, nid in enumerate(ids)}
    n = len(ids)
    active_mask = nodes_df["active"].fillna(True).astype(bool).to_numpy()

    neighbors: list[set[int]] = [set() for _ in range(n)]
    conduct = lines_df[lines_df["active"] & lines_df["separator_closed"]]
    for row in conduct.itertuples(index=False):
        i = id_to_i.get(str(row.from_bus))
        j = id_to_i.get(str(row.to_bus))
        if i is None or j is None:
            continue
        if not active_mask[i] or not active_mask[j]:
            continue
        neighbors[i].add(j)
        neighbors[j].add(i)

    seen: set[int] = set()
    components: list[list[int]] = []
    for i in range(n):
        if not active_mask[i] or i in seen:
            continue
        stack = [i]
        seen.add(i)
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in neighbors[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        components.append(comp)

    return Topology(id_to_i, neighbors, components)


# ---------------------------------------------------------------------------
# Sanitize / validate
# ---------------------------------------------------------------------------

def sanitize(
    nodes_df: pd.DataFrame,
    lines_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Validate and coerce node/line DataFrames.  Returns (nodes, lines, errors)."""
    errors: list[str] = []
    nodes = nodes_df.copy()
    lines = lines_df.copy()

    # ---- Nodes ----
    for col in NODE_COLUMNS:
        if col not in nodes.columns:
            if col in {"x", "y", "gen_mw", "load_mw", "free_capacity_mw"}:
                nodes[col] = 0.0
            elif col in {"is_slack", "is_connection_point", "attach_load_to_parent"}:
                nodes[col] = False
            elif col == "active":
                nodes[col] = True
            else:
                nodes[col] = ""
    nodes = nodes[NODE_COLUMNS]
    nodes["id"] = nodes["id"].fillna("").astype(str).str.strip()
    nodes["name"] = nodes["name"].fillna("").astype(str).str.strip()
    nodes["kind"] = (
        nodes["kind"].fillna("substation").astype(str).str.strip().str.lower()
        .replace({"junction": "substation"})
    )
    nodes = nodes[nodes["id"] != ""].copy()

    for col in ["x", "y", "gen_mw", "load_mw", "free_capacity_mw"]:
        nodes[col] = pd.to_numeric(nodes[col], errors="coerce")
    if nodes[["x", "y", "gen_mw", "load_mw"]].isna().any(axis=1).any():
        errors.append("Nodes contain invalid numeric values.")
    nodes = nodes.dropna(subset=["x", "y", "gen_mw", "load_mw"]).copy()
    nodes["free_capacity_mw"] = nodes["free_capacity_mw"].fillna(0.0)

    nodes["name"] = np.where(nodes["name"] == "", nodes["id"], nodes["name"])
    nodes["kind"] = np.where(nodes["kind"].isin(KIND_OPTIONS), nodes["kind"], "substation")

    for bcol, default in [("is_slack", False), ("active", True), ("is_connection_point", False)]:
        nodes[bcol] = pd.Series(nodes[bcol], dtype="boolean").fillna(default).astype(bool)

    nodes["is_connection_point"] = nodes["is_connection_point"] | (nodes["kind"] == "connection_point")
    nodes.loc[nodes["is_connection_point"], "kind"] = "connection_point"
    nodes.loc[nodes["kind"] == "connection_point", ["gen_mw", "load_mw"]] = 0.0
    nodes.loc[~nodes["is_connection_point"], "free_capacity_mw"] = 0.0

    nodes["attach_load_to_parent"] = (
        pd.Series(nodes["attach_load_to_parent"], dtype="boolean").fillna(False).astype(bool)
    )
    nodes["parent_station_id"] = nodes["parent_station_id"].fillna("").astype(str).str.strip()
    nodes.loc[nodes["kind"] != "consumer", ["attach_load_to_parent", "parent_station_id"]] = [False, ""]

    valid_parents = set(
        nodes.loc[nodes["kind"].isin(["substation", "connection_point"]), "id"].astype(str)
    )
    bad_parent = nodes["attach_load_to_parent"] & ~nodes["parent_station_id"].isin(valid_parents)
    self_parent = nodes["attach_load_to_parent"] & (nodes["parent_station_id"] == nodes["id"])
    nodes.loc[bad_parent | self_parent, ["attach_load_to_parent", "parent_station_id"]] = [False, ""]

    if nodes["id"].duplicated().any():
        errors.append("Duplicate node IDs.")
    if len(nodes) == 0:
        errors.append("No valid nodes.")
    else:
        slack_count = int(nodes["is_slack"].sum())
        if slack_count == 0:
            nodes.at[nodes.index[0], "is_slack"] = True
        elif slack_count > 1:
            first = nodes.index[nodes["is_slack"]][0]
            nodes["is_slack"] = False
            nodes.at[first, "is_slack"] = True

    # ---- Lines ----
    for col in LINE_COLUMNS:
        if col not in lines.columns:
            lines[col] = 0.0 if col in {"x_pu", "limit_mw"} else ""
    lines = lines[LINE_COLUMNS]
    lines["id"] = lines["id"].fillna("").astype(str).str.strip()
    lines["from_bus"] = lines["from_bus"].fillna("").astype(str).str.strip()
    lines["to_bus"] = lines["to_bus"].fillna("").astype(str).str.strip()
    lines = lines[
        (lines["id"] != "") & (lines["from_bus"] != "") & (lines["to_bus"] != "")
    ].copy()

    for col in ["x_pu", "limit_mw"]:
        lines[col] = pd.to_numeric(lines[col], errors="coerce")
    lines["active"] = pd.Series(lines["active"], dtype="boolean").fillna(True).astype(bool)
    lines["separator_closed"] = pd.Series(lines["separator_closed"], dtype="boolean").fillna(True).astype(bool)

    if lines[["x_pu", "limit_mw"]].isna().any(axis=1).any():
        errors.append("Lines contain invalid numeric values.")
    lines = lines.dropna(subset=["x_pu", "limit_mw"]).copy()

    if lines["id"].duplicated().any():
        errors.append("Duplicate line IDs.")
    if len(lines) and ((lines["x_pu"] <= 0).any() or (lines["limit_mw"] <= 0).any()):
        errors.append("Line x_pu and limit_mw must be > 0.")

    node_ids = set(nodes["id"].tolist())
    if len(lines) and (
        (~lines["from_bus"].isin(node_ids)) | (~lines["to_bus"].isin(node_ids))
    ).any():
        errors.append("Lines reference unknown nodes.")

    return nodes.reset_index(drop=True), lines.reset_index(drop=True), errors


# ---------------------------------------------------------------------------
# Effective model (load attachment, visual-only lines)
# ---------------------------------------------------------------------------

@dataclass
class EffectiveModel:
    nodes: pd.DataFrame
    calc_lines: pd.DataFrame
    visual_line_ids: set[str]
    attached_load_node_count: int = 0
    attached_load_transferred_mw: float = 0.0
    visual_line_count: int = 0


def prepare_effective_model(nodes_df: pd.DataFrame, lines_df: pd.DataFrame) -> EffectiveModel:
    """Transfer loads from attach_load_to_parent consumers to parent stations."""
    nodes = nodes_df.copy()
    lines = lines_df.copy()
    id_to_i = {str(nid): i for i, nid in enumerate(nodes["id"].tolist())}
    kind_by_id = dict(zip(nodes["id"].astype(str), nodes["kind"].astype(str)))

    attached_load_nodes: set[str] = set()
    transferred_mw = 0.0
    mask = nodes["attach_load_to_parent"] & (nodes["kind"] == "consumer")

    for row in nodes[mask].itertuples(index=False):
        child_id = str(row.id)
        parent_id = str(row.parent_station_id).strip()
        if not parent_id or parent_id not in id_to_i:
            continue
        if kind_by_id.get(parent_id) not in {"substation", "connection_point"}:
            continue
        child_i = id_to_i[child_id]
        parent_i = id_to_i[parent_id]
        moved = float(nodes.at[child_i, "load_mw"])
        nodes.at[parent_i, "load_mw"] = float(nodes.at[parent_i, "load_mw"]) + moved
        nodes.at[child_i, "load_mw"] = 0.0
        nodes.at[child_i, "gen_mw"] = 0.0
        attached_load_nodes.add(child_id)
        transferred_mw += moved

    visual_mask = (
        lines["from_bus"].astype(str).isin(attached_load_nodes)
        | lines["to_bus"].astype(str).isin(attached_load_nodes)
    )
    calc_lines = lines.loc[~visual_mask].copy()
    visual_ids = set(lines.loc[visual_mask, "id"].astype(str).tolist())

    return EffectiveModel(
        nodes=nodes,
        calc_lines=calc_lines,
        visual_line_ids=visual_ids,
        attached_load_node_count=len(attached_load_nodes),
        attached_load_transferred_mw=transferred_mw,
        visual_line_count=len(visual_ids),
    )


# ---------------------------------------------------------------------------
# Connection-point dispatch
# ---------------------------------------------------------------------------

@dataclass
class DispatchResult:
    gen: np.ndarray
    load: np.ndarray
    cp_dispatch: np.ndarray
    import_mw: float = 0.0
    export_mw: float = 0.0
    shortfall_mw: float = 0.0


def dispatch_connection_points(
    nodes_df: pd.DataFrame,
    lines_df: pd.DataFrame,
) -> DispatchResult:
    """Pro-rata allocate connection-point capacity to balance each island."""
    nodes = nodes_df.copy()
    n = len(nodes)
    active = nodes["active"].fillna(True).astype(bool).to_numpy()
    cp_mask = active & nodes["is_connection_point"].fillna(False).astype(bool).to_numpy()
    cap = np.maximum(
        pd.to_numeric(nodes["free_capacity_mw"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        0.0,
    )
    gen = np.where(
        active,
        pd.to_numeric(nodes["gen_mw"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        0.0,
    )
    load = np.where(
        active,
        pd.to_numeric(nodes["load_mw"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        0.0,
    )
    cp_dispatch = np.zeros(n, dtype=float)
    shortfall_mw = 0.0

    topo = build_topology(nodes, lines_df)

    for comp in topo.components:
        deficit = float(load[comp].sum() - gen[comp].sum())
        cp_idx = [i for i in comp if cp_mask[i] and cap[i] > EPS]
        if not cp_idx or is_negligible(deficit):
            continue
        caps = cap[cp_idx]
        cap_total = float(caps.sum())
        if cap_total <= EPS:
            continue

        if deficit > EPS:
            alloc = caps * min(1.0, deficit / cap_total)
            for k, i in enumerate(cp_idx):
                gen[i] += float(alloc[k])
                cp_dispatch[i] += float(alloc[k])
            shortfall_mw += max(0.0, deficit - cap_total)
        else:
            need = -deficit
            alloc = caps * min(1.0, need / cap_total)
            for k, i in enumerate(cp_idx):
                load[i] += float(alloc[k])
                cp_dispatch[i] -= float(alloc[k])
            shortfall_mw += max(0.0, need - cap_total)

    return DispatchResult(
        gen=gen, load=load, cp_dispatch=cp_dispatch,
        import_mw=float(cp_dispatch[cp_dispatch > 0].sum()),
        export_mw=float((-cp_dispatch[cp_dispatch < 0]).sum()),
        shortfall_mw=shortfall_mw,
    )


# ---------------------------------------------------------------------------
# Connection-point capacity metrics (post-solve annotation)
# ---------------------------------------------------------------------------

def apply_connection_point_metrics(
    flow_nodes: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Annotate flow_nodes with used/free capacity columns for connection points."""
    out = flow_nodes.copy()
    is_cp = out["is_connection_point"].fillna(False).astype(bool)
    cap_cfg = pd.to_numeric(out["free_capacity_mw"], errors="coerce").fillna(0.0)
    used = np.where(
        is_cp,
        np.abs(pd.to_numeric(out["net_balanced_mw"], errors="coerce").fillna(0.0)),
        0.0,
    )
    free = np.where(is_cp, cap_cfg - used, np.nan)
    out["connection_capacity_mw"] = cap_cfg
    out["connection_used_mw"] = used
    out["connection_free_mw"] = free

    cp_count = int(is_cp.sum())
    overloaded = int((is_cp & (out["connection_free_mw"] < -EPS)).sum())
    min_free = float(out.loc[is_cp, "connection_free_mw"].min()) if cp_count else 0.0
    return out, {
        "connection_point_count": cp_count,
        "connection_overloaded_count": overloaded,
        "min_connection_free_mw": min_free,
    }
