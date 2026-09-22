"""
Shared helpers for antigravity-brain.

Every other script in this skill imports from here so the on-disk format
stays consistent no matter which script touched it last.

The memory lives at <project_root>/.antigravity/memory/:
  graph.json        - the index: every node's summary + every edge. Small,
                       cheap to load in full, and is what gets read first.
  nodes/<id>.md      - one file per node with the rich "how it's implemented /
                       how the logic works" writeup. Only loaded on demand,
                       for the specific nodes a task actually touches.

Splitting it this way is the whole point: an agent can load graph.json
(a few KB even for a large project) to see the shape of the codebase, decide
which 2-5 nodes actually matter for the task at hand, and only then pay the
token cost of reading those nodes' detail files.
"""
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone

MEMORY_DIRNAME = ".antigravity/memory"
GRAPH_FILENAME = "graph.json"
NODES_DIRNAME = "nodes"

SCHEMA_VERSION = 1

VALID_NODE_TYPES = {"file", "feature", "module", "service", "concept"}
VALID_EDGE_TYPES = {
    "imports", "calls", "depends_on", "implements", "parent_of",
    "tested_by", "configures", "related_to",
}
VALID_STATUSES = {"active", "deprecated", "planned"}


def find_memory_dir(start=".", create=False):
    """Locate .antigravity/memory relative to start. If create=True and it
    doesn't exist yet, create it (and an empty graph.json) at start."""
    path = os.path.join(start, MEMORY_DIRNAME)
    if not os.path.isdir(path):
        if not create:
            return None
        os.makedirs(os.path.join(path, NODES_DIRNAME), exist_ok=True)
        save_graph(empty_graph(), path)
    return path


def empty_graph():
    return {
        "version": SCHEMA_VERSION,
        "updated_at": now_iso(),
        "nodes": {},
        "edges": [],
    }


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def graph_path(memory_dir):
    return os.path.join(memory_dir, GRAPH_FILENAME)


def nodes_dir(memory_dir):
    return os.path.join(memory_dir, NODES_DIRNAME)


def load_graph(memory_dir):
    gp = graph_path(memory_dir)
    if not os.path.exists(gp):
        return empty_graph()
    with open(gp, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_visualization(graph, memory_dir):
    vis_path_md = os.path.join(memory_dir, "graph_visualization.md")
    vis_path_html = os.path.join(memory_dir, "graph_visualization.html")
    
    lines = ["# Memory Graph Visualization", "", "```mermaid", "graph LR"]
    mermaid_lines = ["graph LR"]
    
    def safe_id(nid):
        return nid.replace(".", "_").replace("-", "_")
    
    for node_id, node in graph.get("nodes", {}).items():
        name = node.get("name", node_id).replace('"', "'")
        lines.append(f'    {safe_id(node_id)}["{name}"]')
        mermaid_lines.append(f'    {safe_id(node_id)}["{name}"]')
        
    for edge in graph.get("edges", []):
        src = edge.get("source")
        dst = edge.get("target")
        rel = edge.get("type", "")
        if src and dst:
            lines.append(f'    {safe_id(src)} -- "{rel}" --> {safe_id(dst)}')
            mermaid_lines.append(f'    {safe_id(src)} -- "{rel}" --> {safe_id(dst)}')
            
    lines.append("```")
    lines.append("")
    
    with open(vis_path_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        
    # Generate HTML version for foolproof viewing
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Memory Graph Visualization</title>
    <script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
    <script>mermaid.initialize({{startOnLoad:true}});</script>
    <style>body {{ font-family: sans-serif; padding: 20px; }}</style>
</head>
<body>
    <h2>Memory Graph Visualization</h2>
    <div class="mermaid">
{chr(10).join(mermaid_lines)}
    </div>
</body>
</html>"""
    
    with open(vis_path_html, "w", encoding="utf-8") as f:
        f.write(html_content)


def save_graph(graph, memory_dir):
    """Atomic write so a crash mid-write never corrupts the index that every
    agent relies on."""
    os.makedirs(memory_dir, exist_ok=True)
    graph["updated_at"] = now_iso()
    gp = graph_path(memory_dir)
    fd, tmp_path = tempfile.mkstemp(dir=memory_dir, prefix=".graph.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(graph, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp_path, gp)
        generate_visualization(graph, memory_dir)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def slugify(text):
    """Turn a file path or feature name into a stable node id.
    e.g. 'src/auth/login.ts' -> 'src__auth__login-ts'
         'user onboarding flow' -> 'user-onboarding-flow'
    """
    text = text.strip().lower()
    text = re.sub(r"[/\\]", "__", text)
    text = re.sub(r"[^a-z0-9._-]+", "-", text)
    text = re.sub(r"-{2,}", "-", text).strip("-")
    return text


def detail_file_rel(node_id):
    return f"{NODES_DIRNAME}/{node_id}.md"


def detail_file_abs(memory_dir, node_id):
    return os.path.join(memory_dir, NODES_DIRNAME, f"{node_id}.md")


def die(msg, code=1):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)
