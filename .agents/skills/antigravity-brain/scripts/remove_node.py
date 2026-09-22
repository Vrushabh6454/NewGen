#!/usr/bin/env python3
"""
Remove a node from the memory graph -- run this whenever a file or feature
is deleted or fully removed from the codebase, so the memory never drifts
from reality. Deletes the node entry, its detail markdown file, and every
edge that points to or from it (a dangling edge is worse than no edge --
it would tell a future agent that a relationship exists when it doesn't).

Usage:
  python remove_node.py --project . --id src__auth__login-ts
  python remove_node.py --project . --path src/auth/login.ts   # looked up by path instead of id
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from graph_lib import detail_file_abs, die, find_memory_dir, load_graph, save_graph  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default=".")
    ap.add_argument("--id", help="node id to remove")
    ap.add_argument("--path", help="alternatively, remove whichever node has this file path")
    args = ap.parse_args()

    memory_dir = find_memory_dir(args.project, create=False)
    if memory_dir is None:
        die("no .antigravity/memory found in this project -- nothing to remove")

    graph = load_graph(memory_dir)

    node_id = args.id
    if node_id is None and args.path:
        matches = [nid for nid, n in graph["nodes"].items() if n.get("path") == args.path]
        if not matches:
            die(f"no node found with path '{args.path}'")
        if len(matches) > 1:
            die(f"multiple nodes have path '{args.path}': {matches} -- pass --id instead")
        node_id = matches[0]
    if node_id is None:
        die("pass --id or --path")

    if node_id not in graph["nodes"]:
        print(f"'{node_id}' is not in the graph -- nothing to do.")
        return

    detail_path = detail_file_abs(memory_dir, node_id)
    del graph["nodes"][node_id]
    before = len(graph["edges"])
    graph["edges"] = [e for e in graph["edges"] if e["from"] != node_id and e["to"] != node_id]
    removed_edges = before - len(graph["edges"])

    save_graph(graph, memory_dir)
    if os.path.exists(detail_path):
        os.remove(detail_path)

    print(f"Removed node '{node_id}' and {removed_edges} edge(s) referencing it.")


if __name__ == "__main__":
    main()
