"""Helpers for inspecting compiled summer4 flow wiring."""

from __future__ import annotations

from typing import Any


def flow_edge_label_pairs(compiled: Any, name: str) -> list[tuple[str, str]]:
    """Return (source_label, dest_label) pairs for one named flow.

    Entry flows use ``\"IN\"`` as the source; exit flows use ``\"OUT\"`` as the dest.
    """
    labels = compiled.pmap.labels()
    edges = compiled.edges(name)
    src, dest = edges.src_idx, edges.dest_idx
    if src is not None and dest is not None:
        return [(labels[i], labels[j]) for i, j in zip(src, dest)]
    if src is not None:
        return [(labels[i], "OUT") for i in src]
    return [("IN", labels[j]) for j in dest]


def print_flow_edges(compiled: Any) -> None:
    """Print every flow's edges and edge roles (source -> dest labels)."""
    for name in compiled.flows:
        edges = compiled.edges(name)
        pairs = flow_edge_label_pairs(compiled, name)
        print(f"{name}: {len(pairs)} edges  roles={edges.roles}")
        for s, d in pairs:
            print(f"  {s} -> {d}")
        print()
