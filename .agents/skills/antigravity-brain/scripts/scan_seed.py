#!/usr/bin/env python3
"""
Bootstrap memory for a project that doesn't have any yet, by walking the
tree and creating one skeleton node per source file. This is intentionally
dumb -- it does NOT try to guess summaries, relationships, or how anything
works, because that requires actually reading and understanding the code,
which is a job for the agent, not a heuristic script.

What this gives you is a scaffold: every real file gets a node with
summary="TODO" and an empty detail file, so nothing gets missed. The agent
should then walk through the nodes (query_graph.py --list) and, file by
file (or feature by feature, grouping related files), fill in real
summaries, detail text, and edges with upsert_node.py. Don't leave TODOs in
the graph once the initial pass is done -- an unfilled node is worse than
no node, since it invites false confidence.

Usage:
  python scan_seed.py --project . --ext .py,.ts,.tsx,.js,.go,.rs \
      --exclude node_modules,dist,build,.git,venv,__pycache__

Re-running is safe: existing nodes are left untouched (their summary/detail
survives), only genuinely new files get skeleton nodes, and nodes for files
that no longer exist are reported (but not auto-deleted -- confirm deletion
consciously with remove_node.py, in case a file just moved).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from graph_lib import detail_file_abs, find_memory_dir, load_graph, save_graph, slugify  # noqa: E402

DEFAULT_EXCLUDE = {
    "node_modules", "dist", "build", ".git", "venv", ".venv", "__pycache__",
    ".next", ".antigravity", "target", "coverage", ".idea", ".vscode",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default=".")
    ap.add_argument("--ext", default=".py,.ts,.tsx,.js,.jsx,.go,.rs,.java,.rb,.c,.cpp,.h,.hpp",
                     help="comma-separated extensions to include")
    ap.add_argument("--exclude", default="", help="extra comma-separated dir names to skip")
    args = ap.parse_args()

    exts = tuple(e.strip() for e in args.ext.split(",") if e.strip())
    exclude = DEFAULT_EXCLUDE | {e.strip() for e in args.exclude.split(",") if e.strip()}

    memory_dir = find_memory_dir(args.project, create=True)
    graph = load_graph(memory_dir)

    seen_paths = {n.get("path") for n in graph["nodes"].values() if n.get("path")}
    created = 0
    for root, dirs, files in os.walk(args.project):
        dirs[:] = [d for d in dirs if d not in exclude and not d.startswith(".")]
        for fname in files:
            if not fname.endswith(exts):
                continue
            full = os.path.join(root, fname)
            rel = os.path.relpath(full, args.project)
            if rel in seen_paths:
                continue
            node_id = slugify(rel)
            graph["nodes"][node_id] = {
                "type": "file",
                "path": rel,
                "name": fname,
                "summary": "TODO -- not yet described",
                "status": "active",
                "tags": [],
                "detail_file": f"nodes/{node_id}.md",
            }
            detail_path = detail_file_abs(memory_dir, node_id)
            if not os.path.exists(detail_path):
                with open(detail_path, "w", encoding="utf-8") as f:
                    f.write(f"# {fname}\n\n## What it does\nTODO\n\n"
                             f"## How it's implemented\nTODO\n\n## Logic / flow\nTODO\n\n"
                             f"## Notes / gotchas\nTODO\n")
            created += 1

    save_graph(graph, memory_dir)

    stale = [nid for nid, n in graph["nodes"].items()
             if n.get("path") and not os.path.exists(os.path.join(args.project, n["path"]))]

    print(f"Seeded {created} new skeleton node(s). {len(graph['nodes'])} total node(s) now in the graph.")
    if stale:
        print(f"\n{len(stale)} node(s) point at files that no longer exist "
              f"(review and remove with remove_node.py if truly deleted, not just moved):")
        for nid in stale:
            print(f"  - {nid}  ({graph['nodes'][nid]['path']})")
    print("\nNext: go through the new nodes and replace their TODOs with real "
          "summaries, implementation notes, and edges using upsert_node.py.")


if __name__ == "__main__":
    main()
