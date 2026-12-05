# Plan 3: Semantic memory and a smarter browser agent

Scope: only these two features. Both build on the Phase 4 agent loop (`core/agent_loop.py`).
Rules carried over from Phase 4:
- Behaviour stays generic: no intent regexes. Rules live at the tool boundary or in the prompt.
- Other developers edit `kernel.py`, `agent_loop.py`, `bridge.py` and others in parallel. New
  code goes into new modules; edits to shared files stay small and are re-read first.

---

## Part A: Semantic memory

### What exists today

| Piece | File | What it does | Gap |
|---|---|---|---|
| Short-term history | `agent_loop.py` (`_history`) | Last 4 user/assistant pairs go into every request | RAM only: lost on restart. A hard cut after 4 turns. |
| Profile facts | `memory/fact_memory.py` + `fact_extractor.py` | Regex-extracted facts ("dog_name: Bruno") shown every turn | Separate from semantic memory; only a few fact patterns |
| Saved memories | `memory/semantic_memory.py` | `memory.remember` / `memory.forget`; top 3 recalled by meaning (model2vec) | Only what the model explicitly saves (0 saved so far). Saves trivia. |
| Conversation log | `memory/conversation_store.py` | Every turn stored in SQLite (258 messages, 116 sessions) | Never searched |
| Files | — | — | Not indexed at all |

### About "my dog's name is Bruno" → "he is very cute"

Tested on 2026-10-24 with the user's Qwen3.5-4B through the agent loop. It works for an
immediate follow-up: 3 out of 3 runs answered "Bruno must be a very special dog". It breaks when:
1. NewGen restarts in between: history lives only in RAM.
2. More than 4 exchanges pass: older turns are dropped, not summarised.
3. The old pipeline engine is used (`NEWGEN_AGENT_ENGINE=pipeline`): its planner sees no history.

A1 below fixes 1 and 2. The pipeline is legacy and stays as it is.

### Design

```
user message
   │
   ├─ A1 conversation context ─ recent turns (token budget) + rolling summary of older ones
   ├─ A2 profile memory ─────── durable facts, always included (merged facts + memories)
   ├─ A3 relevant memories ──── top matches by meaning for this message
   └─ tools ─ memory.search(query, when) ── past conversations (A4) and indexed files (A5)
```

Everything stays on this PC: SQLite plus model2vec embeddings on the CPU (about 1 ms per sentence).

### A1: Conversation continuity (fixes the "he is very cute" class of problems) — DONE

- **Survive restarts.** On startup, the previous chat's last 4 turns come back from
  `ConversationStore` into the agent history if it ended less than 6 hours ago
  (`restore_within_hours`, 0 turns it off).
- **Nothing silently lost.** Turns that fall out of the 4-turn window, or don't fit the
  10,000-character history budget, become one line each in a digest
  (`- User: "my dog's name is Bruno." → You: "..."`, with tools used). The last 8 lines are sent
  with every request in the per-turn context, so the server's cached prompt prefix still works.
- **No model call.** The digest is built from text already stored. A local-model summary was
  dropped from the plan: llama-server has one slot, so a background summary would slow the
  user's next request and evict its prompt cache.
- Module `memory/conversation_context.py`; hooks in `AgentLoop.attach_context`,
  `_remember_turn`, `_history_messages`, `_turn_context`; wired in
  `AgentKernel._attach_conversation_context`. Tests: `tests/test_conversation_context.py`.

### A2: One memory store with kinds — DONE

Built: `kind`/`source`/`topic`/`last_used` columns (old databases migrated in place);
`ProfileFacts` keeps the old facts API and mirrors extracted facts into semantic memory as
`profile` memories (an extracted fact that duplicates the model's memory keeps the model's
wording); `memory_remember` takes `kind`; "forget everything about X" removes every close
match; Memories review list in ⚙ → Memories (edit in place, delete, filter).


Merge `FactMemory` into `SemanticMemory`, with a migration that copies the existing facts. Each
memory gets `kind` (`profile` | `preference` | `note`), `source` (`user` | `agent` | `extracted`),
`created` and `last_used`.
- `profile` memories (name, family, pets, job, location) are always shown, like facts today.
- Others are recalled by relevance (A3).
- **Hygiene:** the `memory.remember` description and prompt ask for *lasting* facts only. A new
  memory that is near-identical to an existing one replaces it (this exists at cosine ≥ 0.9).
  Recall prefers recent and recently used memories.
- **Review:** a "Memories" list in the notch ⚙ panel to view, edit and delete entries; "forget
  everything about X" works through `memory.forget`.

### A3: Better automatic recall — DONE

Built: recall scores the current message and the previous one (weight 0.8), skips profile
memories (already shown), prefers recent/recently used ones, and marks recalled memories used.
Benchmark (12 memories, 16 queries): potion-base-8M found the right memory 7/13 times with 1/3
false positives; potion-base-32M 11/13 with 0/3. Switched to 32M (~130 MB RAM, 0.5 s load in the
background); memories embedded by another model are re-embedded automatically.
Live check with Qwen3.5-4B: "my dog's name is Bruno." → restart → "he is very cute" answered
about Bruno; a fact from 6 turns earlier was answered from the digest alone.


- Recall uses the user's message *plus* the last turn, so "he is very cute" still finds dog memories.
- Up to 3 memories above a score threshold, deduplicated against profile memories already shown.
- Benchmark the embedding model: `potion-base-8M` (current) against `potion-base-32M` on a small
  recall test set. Switch only if recall improves without noticeable startup cost.

### A4: Searching past conversations ("what did I decide about X last week?") — DONE (no digests)

Built: `memory/episodes.py`. The `episodes` table in memories.db is filled from
conversations.db when a search runs (no work on the answer path; 129 real exchanges indexed in
0.02 s), with automatic re-embedding and a restart if the history was wiped. Tool
`memory.search(query, when)`: `when` understands "yesterday", "3 days ago", "last week" (via
`parse_query`) and month names; repeated identical requests show once (newest).
Not built: model-written daily digests (a local-model call per session would compete with the
user's requests for llama-server's single slot; time-filtered search covers "last week"), and
the "Remember conversations" switch.


- New table `episodes` in `memories.db`: one row per exchange (session, time, user text,
  assistant text, short summary, embedding). A backfill job indexes the 258 existing messages.
  New turns are indexed after each answer.
- **Daily digests:** at session end, the local model writes a 3–5 line summary of the session,
  which is embedded too. This makes "last week" style questions cheap.
- New tool `memory.search(query, when?)`:
  - `when` accepts natural phrases ("last week", "yesterday", "in September"). Parsing reuses
    the date logic in `executor/search_actions.parse_query`.
  - Returns the best matching exchanges and digests with dates.
  - The model reads them and answers ("On Oct 21 you decided to…"). The agent decides when to
    call it; no intent rules.
- Privacy: a settings switch "Remember conversations" (on by default) and "Delete conversation
  history".

### A5: Searching file contents by meaning (opt-in) — DONE

Built: `memory/file_index.py`, a separate tool `file.search_content` (clearer for a small model
than mixing files into `memory.search`), ⚙ toggle "Search inside files" (off by default;
Documents and Desktop, OneDrive-backed folders first). Background thread, incremental by
modified time and size, skips >2 MB files and folders like node_modules, pauses while a task
runs, retries until the embedding model is ready. Hybrid search: embeddings plus an SQLite FTS5
keyword index (kept in sync by triggers), best passage per file, shown in the file search card.
Extra `memory-files` (pypdf, python-docx) added to pyproject and installed in .venv.
Check on the project's docs (27 files, 794 passages): indexed in 1.3 s, searches in 2–10 ms;
"how does the wake word work" returns exactly the two documents that mention it.


- The user picks folders in ⚙ → Memory (default: none; suggest Documents, Desktop).
- A background indexer reads `.txt .md .docx .pdf .py .csv` (size cap 2 MB). It splits text into
  ~500-character chunks, embeds them, and stores path + modified time so only changed files are
  re-indexed. It pauses while a task runs.
- `memory.search` also returns file passages (path, snippet, modified date), each with an Open
  button in the result card.
- New module `memory/file_index.py`. Needs `pypdf` and `python-docx` (optional extra `memory-files`).

### A: Tests and acceptance

- **Unit:** context budget and summary hand-off, restart restore, fact → memory migration,
  episode indexing and backfill, time-filtered search, file indexer change detection.
- **Benchmark scenarios** (`scripts/bench_agent.py`):
  - `pet_followup`: "my dog's name is Bruno" → "he is very cute" (must mention Bruno or the dog).
  - `restart_followup`: same, with a kernel restart between the turns.
  - `long_chat`: fact in turn 1, 8 unrelated turns, then a question about it.
  - `decision_recall`: seeded history where the user picked "Postgres over MySQL" 5 days ago, then
    "what database did I decide on last week?".
  - `file_recall`: an indexed note mentions a meeting date, then "when is the vendor meeting?".
- **Done when:** all scenarios pass on the local model at least 9/10, recall adds under 30 ms
  per turn, and nothing leaves the PC.

---

## Part B: Smarter browser agent

### What exists today

`executor/browser_actions.py` starts a fresh Playwright Chromium each time: no saved logins.
It clicks by visible text or CSS. `read_page` returns a DOM outline with no element ids, and
typing needs a CSS selector. There's no form support. `web.search` / `web.fetch` cover reading
without a browser. The agent prompt says: "Don't sign in to accounts, or send emails, messages
or payments for the user."

### Goals

1. Stay logged in between sessions: the user signs in once, NewGen reuses the session.
2. Act on page structure: elements get short ids, so the model clicks `e12`, not guessed text.
3. Fill forms with a preview, and never submit without approval.
4. Keep the existing safety line: NewGen never types passwords, card numbers or one-time codes.

### B1: Persistent browser profile — DONE

Built in `executor/browser_agent.py` (`BrowserAgent`, replaces `BrowserExecutor` in the kernel
under the same tool names): persistent profile in Edge with bundled-Chromium fallback,
`browser.tabs` / `browser.switch_tab`, new tabs followed automatically, idle close after
15 minutes, closed with the app (`stop_services`). ⚙ → Browser row: the sites with saved
sign-ins (read from the profile's cookie database, names only) and "Sign out of all" (two
clicks; deletes the NewGen profile). Checked: Edge starts with its own profile.


- Use `launch_persistent_context` with a NewGen-only profile at `~/.newgen/browser/profile`.
  Use Edge (`channel="msedge"`, installed with Windows) if available, else bundled Chromium.
  It never touches the user's own Chrome or Edge profile.
- **One window, many tabs.** New tools `browser.tabs` (list) and `browser.switch_tab(n)`.
  The browser stays open between tasks and closes on app exit or after 15 idle minutes.
- **⚙ → Browser:** sites with a saved session (from the profile's cookies), "Sign out of all",
  "Clear browser data".

### B2: Signing in (user-driven) — DONE (as a prompt rule)

Built without a new tool: the prompt tells the model to open the sign-in page and call
`ask_user` ("Please sign in in the browser window, then tell me when you're done"). That reuses
the existing pause and works by voice too; the persistent profile keeps the session. The
browser deliberately doesn't jump to the front on its own (it would steal focus while the user
works elsewhere).


- New tool `browser.wait_for_user(instruction)`. It opens the page, shows "Sign in in the
  browser window, then click Done" in the notch, and pauses the task (reusing the question
  pause) until the user clicks Done or says "done".
- Prompt rule change: "If a site needs a login, open it and call browser_wait_for_user. Never
  type passwords, codes or card details yourself." Sessions then persist through B1.

### B3: Structured page reading with element ids — DONE

Built: an injected snapshot script (more control than `aria_snapshot`) gives ids, roles,
labels, values, required/invalid state, select options, link targets, "submits form/search"
and "sensitive" flags; paginated 60 per page. `click`/`type`/`select`/`check`/`press`/
`scroll`/`back` take ids with label/role/text fallbacks; stale ids are explained. After each
action a report says what changed (new URL, new tab, alerts, invalid fields) and re-lists the
controls when the page changed a lot. Before acting on an element in the visible window, the
kernel's existing highlight hook draws the glow around it (screen position computed from the
window and the element's box).


- `browser.read_page` returns a compact, numbered snapshot of what's visible: headings,
  landmarks, links, buttons, inputs (with label, type, current value and required flag),
  selects (with options), and dialogs, for example:
  ```
  [page] Sign up · example.com/register
  [e3] textbox "Full name" (required)
  [e4] textbox "Email" type=email (required)
  [e5] combobox "Country" options: India, USA, …
  [e7] button "Create account"
  ```
  Built from Playwright's accessibility snapshot (`aria_snapshot`, Playwright 1.63). A small
  injected script tags each element with `data-ng-ref` so ids stay stable until the page
  changes. Large pages are paginated by viewport ("more below: say read_page page=2").
- `click` / `type` / `select` / `check` / `scroll` accept an id (`e7`), with the current text or
  label locators kept as fallbacks (`get_by_role`, `get_by_label`).
- After every action the tool reports what changed: new URL or title, a dialog appeared, a
  validation message near a field. That way the model sees the result without re-reading the
  whole page.
- When an element is acted on, the glowing on-screen highlight is drawn around it (its box plus
  the browser window position), reusing `HighlightOverlay`.

### B4: Forms with preview and approval — DONE

Built: `browser.fill_form` (preview, sensitive fields refused, required/invalid fields
listed, points to the submit button), `browser.submit` (HIGH, no "allow for session").
A generic kernel hook, `AgentKernel._risk_checks`, lets a tool make one call riskier than its
tier: CRITICAL blocks it, HIGH shows an approval card without "allow for session". The browser
uses it for clicks (pay/buy/order blocked; send/post/delete/confirm/submit-form ask; links
only ask for delete/cancel) and for Enter/Space (only safe in a search box or on a link). The
approval card lists the site, the action and the form's current values, read from the page.
Payment buttons are labelled in the page list so the model tells the user to click them.

Found in live testing with Qwen3.5-4B: the model submitted a form by pressing Enter on a
ticked checkbox, which the first version of the Enter rule missed. Fixed and covered by a test.
Live results after the fixes: sign-up form filled and sent after approval (card listed every
field); "place the order" answered with "Place order is ready for you to click"; a 3-step
wizard completed with the right values.


- New tool `browser.fill_form(fields)`: a map of element id or label to value.
  - It fills text, selects, checkboxes and radios, then returns a preview: each field, its
    value, and any validation errors.
  - It never fills password, card number, CVV, OTP or "security code" fields: those are
    detected from input types and autocomplete attributes, and the user is asked to type them.
- Submitting is a separate step, `browser.submit(id)`, with risk HIGH. It shows an approval card
  listing the site and every filled field. "Allow for session" is not offered for submits.
- **Tool-boundary rule:** a click on a button whose accessible name means pay, buy, order,
  send, post, delete or confirm is also HIGH and needs approval. This is the same kind of
  safety rule the policy gate already applies to files and commands.

### B5: Robustness — DONE (except the "never open" list)

Built: waits for the page to settle (DOM quiet 400 ms, max 3 s) instead of fixed sleeps;
cookie-banner buttons are labelled "(cookie banner)" so the model can dismiss them; downloads
are saved to Downloads (never overwriting) and reported; internet pages opened over http are
upgraded to https (local addresses stay http). Not built: the "never open" domain list.


- Wait for the page to settle (network idle or DOM quiet for 500 ms) instead of fixed sleeps.
  Detect cookie banners and offer to dismiss them, and retry a click once if the element moved.
- Downloads go to `Downloads\` and appear as a file card (Open / Show in folder).
- Domain controls in ⚙ → Browser: "never open" list; HTTPS-only by default.

### B: Tests and acceptance

- **Local test site:** `tests/fixtures/browser_site/` with a login page (fake), a multi-field
  form with validation, a page with a cookie banner, and a long list. Served by a threaded
  `http.server`; tests run Playwright headless.
- **Unit and integration:**
  - ids are stable across `read_page` calls
  - click and type by id
  - fill_form preview, and sensitive fields refused
  - submit needs approval (deny leaves the form unsent)
  - the profile persists across two launches (temp profile dir)
  - wait_for_user pauses and resumes the same task
  - the risky-button rule
- **Benchmark scenarios:**
  - `form_fill`: fill the test form from a sentence, approve, then check the server received it.
  - `form_deny`: the same, deny, then check nothing was received.
  - `login_reuse`: a cookie set in launch 1 is still valid in launch 2.
  - `structured_click`: navigate a 3-step wizard by ids.
- **Done when:** the scenarios pass at least 9/10 on the local model; no submit or purchase
  happens without an approval card; passwords and card fields are never filled by NewGen.

---

## Benchmark results

`scripts/bench_plan3.py` runs 10 scenarios with the real local model (Qwen3.5-4B in
llama-server), each in a temp folder with a headless browser and a local test site:
pet_followup, restart_followup, long_chat, decision_recall, file_recall, form_fill, form_deny,
pay_block, login_reuse, structured_click. Result on 2026-10-24: 10/10 on the first run, then
30/30 with `--repeat 3` (average 3–13 s per scenario). No form was sent without an approval
card, no payment button was pressed, no password or card field was filled.

## Order of work

| Step | Work | Why this order |
|---|---|---|
| 1 | A1 conversation continuity | Fixes the follow-up problem the user hit; small and self-contained |
| 2 | A2 + A3 one memory store, better recall | Cleans the base before adding search |
| 3 | B1 + B3 persistent profile, structured page | Biggest browser win; everything else builds on ids |
| 4 | A4 conversation search | "What did I decide…" |
| 5 | B2 + B4 sign-in hand-off, forms with approval | Needs B1/B3 |
| 6 | A5 file index (opt-in) | Largest data volume; last |
| 7 | B5 robustness + all benchmark scenarios | Polish and measurement |

## Decisions (answered)

1. **Restore history after a restart:** yes, if the last chat was less than 6 hours ago.
2. **File indexing (A5):** Documents and Desktop, local only, switchable in ⚙; off until the
   first time it is turned on there.
3. **Browser:** Microsoft Edge with a separate NewGen profile (the user's own Edge profile is
   never touched). Falls back to Playwright's bundled Chromium if Edge is missing.
4. **Payments stay manual.** NewGen never presses Pay / Buy / Place order, even after approval.
   It fills the order up to that button and tells the user to click it.
