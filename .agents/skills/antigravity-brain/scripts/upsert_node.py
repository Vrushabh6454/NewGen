#!/usr/bin/env python3
"""
Create or update one node in the memory graph, and optionally attach edges.

Run this every time you finish creating a new file/feature, or every time
you make a change to an existing file/feature that changes what it does,
how it works, or what it relates to (skip it for trivial edits like
formatting or comment fixes -- the memory should track meaning, not diffs).

Usage:
  python upsert_node.py \
    --project . \
    --id src__auth__login-ts \
    --path src/auth/login.ts \
    --type file \
    --name "Login handler" \
    --summary "Validates credentials and issues a session JWT." \
    --status active \
    --tags auth,session \
    --detail-text "## How it's implemented\n..." \
    --edge "src__auth__login-ts:src__auth__jwt-ts:depends_on:signs the token" \
    --edge "src__auth__login-ts:feature__user-auth:implements:"

If --id is omitted it's derived from --path (or --name for non-file
features) with slugify(). --detail-text (or --detail-file, a path to a
markdown file to copy in) is optional on update -- omit it to leave the
existing detail file untouched while you just tweak the summary/edges.

Edge format is "from:to:type:note" (note may be empty). Edges are
deduplicated on (from, to, type). Both endpoint nodes must already exist
in the graph -- create both nodes before wiring edges between them.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from graph_lib import (  # noqa: E402
    VALID_EDGE_TYPES, VALID_NODE_TYPES, VALID_STATUSES,
    detail_file_abs, detail_file_rel, die, find_memory_dir, load_graph,
    save_graph, slugify,
)


def parse_edge(spec):
    parts = spec.split(":", 3)
    if len(parts) < 3:
        die(f"bad --edge '{spec}', expected from:to:type[:note]")
    frm, to, etype = parts[0], parts[1], parts[2]
    note = parts[3] if len(parts) == 4 else ""
    if etype not in VALID_EDGE_TYPES:
        die(f"bad edge type '{etype}', expected one of {sorted(VALID_EDGE_TYPES)}")
    return {"from": frm, "to": to, "type": etype, "note": note}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default=".", help="project root (default: current dir)")
    ap.add_argument("--id", help="node id; derived from --path or --name if omitted")
    ap.add_argument("--path", help="relative file path, for type=file nodes")
    ap.add_argument("--type", default="file", choices=sorted(VALID_NODE_TYPES))
    ap.add_argument("--name", help="human-readable name (default: derived from path)")
    ap.add_argument("--summary", help="one-line description (required on create)")
    ap.add_argument("--status", default="active", choices=sorted(VALID_STATUSES))
    ap.add_argument("--tags", default="", help="comma-separated tags")
    ap.add_argument("--detail-text", help="markdown to write as the node's detail file")
    ap.add_argument("--detail-file", help="path to a markdown file to copy in as the detail file")
    ap.add_argument("--edge", action="append", default=[], help="from:to:type[:note], repeatable")
    args = ap.parse_args()

    memory_dir = find_memory_dir(args.project, create=True)

    node_id = args.id or slugify(args.path or args.name or die("need --id, --path, or --name"))
    graph = load_graph(memory_dir)
    is_new = node_id not in graph["nodes"]

    if is_new and not args.summary:
        die(f"--summary is required when creating a new node ('{node_id}' does not exist yet)")

    existing = graph["nodes"].get(node_id, {})
    node = {
        "type": args.type or existing.get("type", "file"),
        "path": args.path if args.path is not None else existing.get("path", ""),
        "name": args.name or existing.get("name") or (args.path or node_id),
        "summary": args.summary or existing.get("summary", ""),
        "status": args.status,
        "tags": [t.strip() for t in args.tags.split(",") if t.strip()] or existing.get("tags", []),
        "detail_file": detail_file_rel(node_id),
    }
    graph["nodes"][node_id] = node

    detail_text = args.detail_text
    if args.detail_file:
        with open(args.detail_file, "r", encoding="utf-8") as f:
            detail_text = f.read()
    if detail_text is not None:
        with open(detail_file_abs(memory_dir, node_id), "w", encoding="utf-8") as f:
            f.write(detail_text if detail_text.endswith("\n") else detail_text + "\n")
    elif is_new:
        # Seed a skeleton so the file exists and prompts whoever reads it to fill it in.
        with open(detail_file_abs(memory_dir, node_id), "w", encoding="utf-8") as f:
            f.write(f"# {node['name']}\n\n## What it does\nTODO\n\n"
                     f"## How it's implemented\nTODO\n\n## Logic / flow\nTODO\n\n"
                     f"## Notes / gotchas\nTODO\n")

    added = 0
    for spec in args.edge:
        e = parse_edge(spec)
        for endpoint in (e["from"], e["to"]):
            if endpoint not in graph["nodes"]:
                die(f"edge references unknown node '{endpoint}' -- create it first")
        if not any(x["from"] == e["from"] and x["to"] == e["to"] and x["type"] == e["type"]
                   for x in graph["edges"]):
            graph["edges"].append(e)
            added += 1

    save_graph(graph, memory_dir)
    action = "Created" if is_new else "Updated"
    print(f"{action} node '{node_id}' ({node['type']}). Added {added} new edge(s).")
    print(f"Detail file: {os.path.join(memory_dir, node['detail_file'])}")


if __name__ == "__main__":
    main()
