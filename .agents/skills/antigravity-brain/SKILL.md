---
name: antigravity-brain
description: >
  Persistent "brain"/memory for a codebase or project -- a graph of nodes
  (files, features, modules) and edges (relationships) stored on disk at
  .antigravity/memory/, with a detailed implementation writeup per node.
  Use this skill whenever working in a project that has, or should have,
  this memory, in these cases -- a new file or feature is created; an
  existing file or feature is meaningfully edited; a file or feature is
  deleted (the graph must be kept in sync every time, not just at setup).
  Also use it whenever the user asks to take reference, check the
  memory or brain, load context, or asks what do we know about some part
  of the code, or wants an agent to get oriented on a codebase quickly
  without re-reading every file. This is the first skill to consult at the
  start of any non-trivial coding task in such a project, before writing
  new code, so context is gained cheaply instead of by scanning the whole
  repo.
---

# Antigravity Brain

A small, structured, on-disk memory of a codebase: which files/features
exist, how they relate to each other (a graph, nodes + edges), and for each
one, prose on what it does, how it's implemented, and how its logic works.
The point is to let an agent get oriented on a task in a handful of cheap
reads instead of re-scanning or re-reading the whole project every time.

Think of it like an index + detail pages, not a single giant document:

- **`graph.json`** is the index. It's small even for a big project --
  just an id, type, one-line summary, and tags per node, plus the edge
  list. Load this whenever you need to see the shape of things.
- **`nodes/<id>.md`** are the detail pages -- the actual "how it works"
  writeup for one node. Only read the 2-5 that are actually relevant to
  the current task, not all of them.

This split is the whole reason this is cheaper than reading source: a task
that touches one feature might only need graph.json (a couple KB) plus 2-3
node files (a paragraph or two each), instead of every file in that
feature's directory.

## Where memory lives

`<project root>/.antigravity/memory/` -- created automatically by the
scripts the first time they're used in a project. If a project doesn't have
this directory yet, that's not an error, it just means memory hasn't been
started there.

## The three moments that matter

This only stays useful if it's kept honest. There are exactly three things
that must trigger an update, and they map directly to file/feature
lifecycle:

### 1. Something new is created -> add a node

Whenever you (the agent) finish creating a new file, or implement a new
feature (which might span several files), create a node for it with
`scripts/upsert_node.py`. Write the real summary and detail text at
creation time, while you still have full context on what you just built and
why -- don't leave it as a TODO for later, later is more expensive and
less accurate. Also add edges to whatever this new thing actually
imports, calls, depends on, or implements. See `references/schema.md` for
the edge type vocabulary.

For a feature that spans multiple files: create one `feature` node
describing the capability as a whole (the "why" and the cross-file flow),
plus a `file` node per file with `implements` edges from each file back to
the feature node. Put file-specific detail in the file's node and the
overall story in the feature's node -- don't repeat the whole flow in
every file's detail file.

### 2. Something existing is meaningfully changed -> update its node

Whenever an edit changes what a file/feature does, how it's implemented,
or what it relates to, update its node with `upsert_node.py` (same `--id`,
new `--summary`/`--detail-text`/`--edge` as needed). Skip this for changes
that don't change meaning -- reformatting, renaming a local variable, fixing
a typo in a comment. The bar is: would a future agent reading the old detail
file be misled about how this actually works now? If yes, update it.

### 3. Something is deleted -> remove its node

Whenever a file is deleted or a feature is fully removed/replaced, remove
its node with `scripts/remove_node.py`. This also cleans up every edge that
referenced it. A stale node describing something that no longer exists is
actively worse than no node at all -- it actively misleads. Don't skip
this step because the deletion felt minor.

If a file is *renamed or moved* rather than deleted, prefer updating the
existing node's `--path` over delete+recreate, so its accumulated detail
and edge history survives the move.

## Using the memory for context (the "take reference" moment)

When starting work on something that might already be covered by memory,
or when explicitly asked to check the brain / take reference / load
context, follow this order -- cheapest first:

1. `python scripts/query_graph.py --project <root> --list` -- see every
   node's one-line summary. This alone often tells you where to look.
2. `python scripts/query_graph.py --project <root> --related-to <node_id>`
   -- once you've spotted a relevant node from step 1, see what it connects
   to, still without paying for full detail text.
3. `python scripts/query_graph.py --project <root> --id <node_id>` -- now
   pull the full detail file, but only for the specific node(s) actually
   relevant to the task. Resist the urge to dump every node's detail file
   "just in case" -- that defeats the purpose of keeping the index and the
   detail separate.

If the project has no `.antigravity/memory/` yet and the task is
substantial enough to benefit from it, offer to bootstrap it (see below)
rather than silently skipping memory for the rest of the session.

## Bootstrapping memory on an existing project

If a project doesn't have memory yet:

1. Run `python scripts/scan_seed.py --project <root>` to create a skeleton
   node for every source file (summary is a placeholder `TODO`, detail file
   is a blank template). This is deliberately dumb and fast -- it does not
   try to guess what anything does.
2. Go through the seeded nodes (group by directory/feature rather than
   file-by-file where that makes more sense) and fill in real summaries,
   detail text, and edges with `upsert_node.py`, actually reading each
   piece as you go. This is the part that takes real understanding and
   can't be scripted -- budget agent time for it, don't rush it.
3. For a large codebase, do this incrementally rather than all at once:
   seed everything, but only fully flesh out the parts of the codebase the
   current task actually touches. Leave the rest as skeletons to be filled
   in the next time someone works in that area -- the memory is meant to
   grow organically with real work, not be perfected upfront.

## Scripts

All scripts take `--project <root>` (default: current directory) and
create `.antigravity/memory/` there if it doesn't exist yet. Run
`python scripts/<name>.py --help` for full flag docs -- summarized here:

| Script | Purpose |
|---|---|
| `upsert_node.py` | Create or update one node + optionally attach edges. Use on create and on meaningful edit. |
| `remove_node.py` | Delete a node, its detail file, and every edge touching it. Use on delete. |
| `query_graph.py` | List nodes, or fetch one node's detail, or list a node's relationships. Use to gain context. |
| `scan_seed.py` | Bootstrap skeleton nodes for every file in a project with no memory yet. Use once per project, then fill in by hand. |
| `graph_lib.py` | Shared internals (atomic read/write, id slugging). Not run directly. |

See `references/schema.md` for the full `graph.json` / node-file schema,
the node type vocabulary, and the edge type vocabulary.

## A few principles worth keeping in mind

- **The index stays small on purpose.** Never put multi-paragraph prose
  directly into `graph.json` -- that belongs in the node's detail file.
  If `--list` output stops fitting comfortably in context, summaries have
  drifted too long; tighten them.
- **Update at the moment of change, not in a batch later.** You have the
  most context on *why* something works the way it does right after you
  built or changed it. Deferred updates are where memory rots.
- **Prefer a few well-chosen edges over an exhaustive graph.** An edge
  should tell a future reader something they'd otherwise have to discover
  by reading both files. If it doesn't clear that bar, skip it.
- **This is project memory, not a changelog.** It describes the current
  state of the world ("what this does now, how it currently works"), not
  a history of what changed when. Git already tracks history.
