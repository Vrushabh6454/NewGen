#!/usr/bin/env python3
"""
Query the memory graph. This is what to reach for whenever the user says
something like "check the memory", "take reference", "what do we know
about X", or before starting work on an existing feature/file.

Modes (combine as needed):
  --list                 list every node, id + type + one-line summary only
                          (this alone is usually enough to orient -- cheap)
  --id NODE_ID            show one node's full detail file
  --path REL_PATH         look up a node by its file path, show full detail
  --tag TAG                list nodes carrying this tag
  --related-to NODE_ID     list nodes connected to NODE_ID by any edge, with
                            the edge type/direction/note (does not print
                            their detail files -- pass --with-detail to also
                            dump those, only if you actually need them)
  --with-detail            when used with --tag/--related-to, also print
                            each matched node's full detail file. Use this
                            sparingly -- it's the expensive option. Prefer
                            skimming summaries first, and pull full detail
                            only for the 1-3 nodes actually relevant to your
                            current task.

Usage:
  python query_graph.py --project . --list
  python query_graph.py --project . --id src__auth__login-ts
  python query_graph.py --project . --related-to src__auth__login-ts
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from graph_lib import detail_file_abs, die, find_memory_dir, load_graph  # noqa: E402


def print_summary_line(node_id, node):
    print(f"- [{node['type']}] {node_id}  ({node.get('path') or 'n/a'})  -- {node.get('summary', '')}")


def print_detail(memory_dir, node_id):
    path = detail_file_abs(memory_dir, node_id)
    print(f"\n=== {node_id} ===")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            print(f.read())
    else:
        print("(no detail file)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default=".")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--id")
    ap.add_argument("--path")
    ap.add_argument("--tag")
    ap.add_argument("--related-to")
    ap.add_argument("--with-detail", action="store_true")
    args = ap.parse_args()

    memory_dir = find_memory_dir(args.project, create=False)
    if memory_dir is None:
        print("No .antigravity/memory found in this project yet. "
              "Nothing has been recorded -- this looks like a fresh project or the "
              "memory hasn't been initialized. Consider running scan_seed.py first.")
        return

    graph = load_graph(memory_dir)
    nodes = graph["nodes"]

    if args.list or not any([args.id, args.path, args.tag, args.related_to]):
        print(f"{len(nodes)} node(s), {len(graph['edges'])} edge(s). Last updated {graph.get('updated_at')}\n")
        for nid in sorted(nodes):
            print_summary_line(nid, nodes[nid])
        return

    if args.id:
        if args.id not in nodes:
            die(f"no node '{args.id}'")
        print_detail(memory_dir, args.id)
        return

    if args.path:
        matches = [nid for nid, n in nodes.items() if n.get("path") == args.path]
        if not matches:
            die(f"no node with path '{args.path}'")
        for nid in matches:
            print_detail(memory_dir, nid)
        return

    if args.tag:
        matches = [nid for nid, n in nodes.items() if args.tag in n.get("tags", [])]
        print(f"{len(matches)} node(s) tagged '{args.tag}':")
        for nid in matches:
            print_summary_line(nid, nodes[nid])
            if args.with_detail:
                print_detail(memory_dir, nid)
        return

    if args.related_to:
        target = args.related_to
        if target not in nodes:
            die(f"no node '{target}'")
        rels = []
        for e in graph["edges"]:
            if e["from"] == target:
                rels.append((e["to"], e["type"], "->", e.get("note", "")))
            elif e["to"] == target:
                rels.append((e["from"], e["type"], "<-", e.get("note", "")))
        print(f"{len(rels)} relationship(s) for '{target}':")
        for other, etype, direction, note in rels:
            label = nodes.get(other, {}).get("summary", "(unknown node)")
            arrow = f"{direction} {etype} {direction}"
            print(f"  {arrow} {other}  -- {label}" + (f"  [{note}]" if note else ""))
            if args.with_detail:
                print_detail(memory_dir, other)
        return


if __name__ == "__main__":
    main()
