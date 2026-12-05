"""Prototype: one generic agent loop instead of classify → route → plan → execute → judge.

Each step the model returns one JSON action (grammar-constrained, so it is always valid):
    {"tool": "<name>", "args": {...}}
It sees every tool result before choosing the next step, asks the user when something
essential is missing, and finishes with "answer". No intent classifier, no regex planner,
no per-prompt rules.

Runs the same scenarios and checks as scripts/bench_agent.py so results are comparable.

Usage:
    python scripts/spike_agent_loop.py [--model models/x.gguf] [--gpu-layers 22] [--only hello,py_ask]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime
from html import unescape
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_agent as bench  # noqa: E402  (scenarios, checks, confirmation policy)

ROOT = bench.ROOT
MAX_STEPS = 8
MAX_RESULT_CHARS = 2500

TOOLS = {
    "answer": "answer(text): your reply to the user. One or two sentences unless they asked for more. "
              "Only say you did something if a tool result above confirms it.",
    "ask_user": "ask_user(question): ask ONE short question when something essential is missing "
                "(for example where to save a file when no folder was given). Never guess a folder.",
    "list_dir": "list_dir(path): list a folder's files with sizes in bytes.",
    "read_file": "read_file(path): read a text file.",
    "write_file": "write_file(path, content): create or overwrite a text file. path must be absolute.",
    "make_dir": "make_dir(path): create a folder (and parents).",
    "run_python": "run_python(code): run Python 3 code, returns what it prints. Use it for maths, "
                  "dates, data files (csv), and transforming text.",
    "run_powershell": "run_powershell(command): run a PowerShell command on Windows, returns its output.",
    "web_search": "web_search(query): search the web, returns the top results with snippets.",
}

SYSTEM = """You are NewGen, a voice assistant that operates the user's Windows PC with tools.
Reply with exactly one JSON object per message: {{"tool": "<tool name>", "args": {{...}}}}.
Tools:
{tools}
How to work:
- Simple chat or knowledge questions: use answer right away.
- Tasks: use tools step by step. After each tool result decide the next step. Finish with answer.
- If the user didn't say where to save something, use ask_user. Don't invent folders.
- If no tool can do what was asked (e.g. reminders, sending email), say so in answer.
Today is {today}."""

SCHEMA = {
    "type": "object",
    "properties": {"tool": {"type": "string", "enum": list(TOOLS)}, "args": {"type": "object"}},
    "required": ["tool", "args"],
}

# --------------------------------------------------------------------------- tools


def _clip(text: str) -> str:
    return text if len(text) <= MAX_RESULT_CHARS else text[:MAX_RESULT_CHARS] + "\n...(truncated)"


def _web_search(query: str) -> str:
    """ddgs (open-source metasearch) when installed; otherwise Wikipedia's search API."""
    try:
        from ddgs import DDGS  # type: ignore[import-not-found]

        rows = [f"- {r['title']}: {r['body']}" for r in DDGS().text(query, max_results=5)]
        return "\n".join(rows) or "No results."
    except ImportError:
        pass
    url = ("https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=5&srsearch="
           + urllib.parse.quote(query))
    req = urllib.request.Request(url, headers={"User-Agent": "NewGen-prototype/0.1"})
    data = json.loads(urllib.request.urlopen(req, timeout=15).read())
    clean = lambda s: unescape(re.sub(r"<[^>]+>", "", s)).strip()  # noqa: E731
    rows = [f"- {h['title']}: {clean(h['snippet'])}" for h in data.get("query", {}).get("search", [])]
    return "\n".join(rows) or "No results."


async def run_tool(name: str, args: dict[str, Any], confirm: Any, cwd: Path) -> str:
    try:
        if name == "list_dir":
            p = Path(args.get("path", "."))
            return "\n".join(f"{c.name}{'/' if c.is_dir() else ''}  {c.stat().st_size if c.is_file() else ''}"
                             for c in sorted(p.iterdir())) or "(empty)"
        if name == "read_file":
            return _clip(Path(args["path"]).read_text(encoding="utf-8", errors="ignore"))
        if name in ("write_file", "make_dir"):
            path = str(args.get("path", ""))
            if not Path(path).is_absolute():
                return "Error: path must be absolute. Ask the user where to save it."
            if not await confirm(f"file.{'write' if name == 'write_file' else 'mkdir'}", path):
                return "Error: the user refused permission for this location."
            if name == "make_dir":
                Path(path).mkdir(parents=True, exist_ok=True)
                return f"Created folder {path}"
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(str(args.get("content", "")), encoding="utf-8")
            return f"Wrote {len(str(args.get('content', '')))} characters to {path}"
        if name == "run_python":
            r = subprocess.run([sys.executable, "-c", str(args.get("code", ""))], capture_output=True,
                               text=True, timeout=30, cwd=cwd)
            return _clip((r.stdout + (f"\nSTDERR: {r.stderr}" if r.stderr else "")).strip() or "(no output)")
        if name == "run_powershell":
            cmd = str(args.get("command", ""))
            if not await confirm("terminal.run", cmd):
                return "Error: the user refused permission for this command."
            r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                               timeout=30, cwd=cwd)
            return _clip((r.stdout + (f"\nSTDERR: {r.stderr}" if r.stderr else "")).strip() or "(no output)")
        if name == "web_search":
            return _clip(await asyncio.to_thread(_web_search, str(args.get("query", ""))))
        return f"Error: unknown tool {name}"
    except Exception as e:
        return f"Error: {e}"


# --------------------------------------------------------------------------- loop


class Agent:
    def __init__(self, llm: Any, workdir: Path) -> None:
        self.llm = llm
        self.workdir = workdir
        self.history: list[dict[str, str]] = []  # user turns + final answers/questions
        self.confirm = bench.make_confirm(workdir)

    async def turn(self, text: str) -> dict[str, Any]:
        bench.REC.start(text)
        t0 = time.perf_counter()
        system = SYSTEM.format(tools="\n".join(f"- {d}" for d in TOOLS.values()),
                               today=datetime.now().strftime("%A %d %B %Y"))
        msgs = [{"role": "system", "content": system}, *self.history, {"role": "user", "content": text}]
        steps, out, calls = [], "", []
        for _ in range(MAX_STEPS):
            c0 = time.perf_counter()
            res = await asyncio.to_thread(
                self.llm.create_chat_completion, messages=msgs, temperature=0.1, max_tokens=900,
                response_format={"type": "json_object", "schema": SCHEMA})
            raw = res["choices"][0]["message"]["content"]
            usage = res.get("usage", {})
            calls.append({"ms": round((time.perf_counter() - c0) * 1000), "in_tok": usage.get("prompt_tokens", 0),
                          "out_tok": usage.get("completion_tokens", 0)})
            try:
                action = json.loads(raw)
                tool, args = action["tool"], action.get("args") or {}
            except Exception:
                msgs += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": "That was not valid JSON. Reply with one JSON action."}]
                continue
            msgs.append({"role": "assistant", "content": json.dumps(action)})
            if tool in ("answer", "ask_user"):
                out = str(args.get("text") or args.get("question") or "")
                steps.append({"tool": tool, "args": args})
                break
            s0 = time.perf_counter()
            result = await run_tool(tool, args, self.confirm, self.workdir)
            bench.REC.add("tools", {"tool": {"run_powershell": "terminal.run"}.get(tool, tool),
                                    "target": json.dumps(args)[:100], "ok": not result.startswith("Error"),
                                    "ms": round((time.perf_counter() - s0) * 1000), "result": result[:160]})
            steps.append({"tool": tool, "args": args, "result": result[:300]})
            msgs.append({"role": "user", "content": f"Tool result ({tool}):\n{result}"})
        else:
            out = "I couldn't finish that within the step limit."
        self.history += [{"role": "user", "content": text}, {"role": "assistant", "content": out}]
        turn = bench.REC.turn or {}
        bench.REC.turn = None
        turn.update(output=out, total_ms=round((time.perf_counter() - t0) * 1000), first_output_ms=None,
                    asked=steps[-1]["tool"] == "ask_user" if steps else False, timed_out=False,
                    steps=steps, model_calls=calls)
        return turn


async def run_scenario(sc: dict[str, Any], llm: Any, run_dir: Path) -> dict[str, Any]:
    workdir = (run_dir / "work" / sc["id"]).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    if sc.get("setup"):
        sc["setup"](workdir)
    agent, turns = Agent(llm, workdir), []
    for raw in sc["turns"]:
        spec = raw if isinstance(raw, dict) else {"text": raw}
        if spec.get("if_asked") and not (turns and turns[-1]["asked"]):
            continue
        turns.append(await agent.turn(spec["text"].replace("{dir}", str(workdir))))
    try:
        status, note = sc["check"](workdir, [t["output"] for t in turns], turns)
    except Exception as e:
        status, note = "fail", f"check crashed: {e}"
    return {"mode": "loop", "id": sc["id"], "category": sc["cat"], "expect": sc["expect"], "status": status,
            "note": note, "files_after": bench._files(workdir), "turns": turns}


def write_report(results: list[dict[str, Any]], model: str, run_dir: Path) -> Path:
    passed = sum(r["status"] == "pass" for r in results)
    lines = [f"# Agent-loop prototype — {datetime.now():%Y-%m-%d %H:%M}", "",
             f"Model: `{Path(model).name}`. {passed}/{len(results)} passed.", "",
             "| scenario | result | total | model calls | tokens in/out | steps |", "|---|---|---|---|---|---|"]
    for r in results:
        for i, t in enumerate(r["turns"]):
            mc = t["model_calls"]
            steps = " → ".join(s["tool"] for s in t["steps"])
            lines.append(f"| {r['id'] if i == 0 else '↳ turn %d' % (i + 1)} | {('**%s**' % r['status']) if i == 0 else ''} "
                         f"| {t['total_ms'] / 1000:.1f}s | {len(mc)} | {sum(c['in_tok'] for c in mc)}/"
                         f"{sum(c['out_tok'] for c in mc)} | {steps} |")
    lines += ["", "## Notes", ""]
    for r in results:
        lines.append(f"- **{r['id']}** ({r['status']}): {r['note']}")
        for i, t in enumerate(r["turns"]):
            lines.append(f"  - turn {i + 1} → {t['output'][:220]!r}")
    path = run_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


async def main_async(args: argparse.Namespace) -> None:
    from newgen.config.settings import Settings
    from newgen.providers.local.llm import _expose_cuda_runtime

    settings = Settings.load()
    model = args.model or settings.local_model_path
    layers = args.gpu_layers if args.gpu_layers is not None else settings.local_gpu_layers
    _expose_cuda_runtime()
    from llama_cpp import Llama

    t0 = time.perf_counter()
    llm = Llama(model_path=model, n_ctx=args.ctx, n_gpu_layers=layers, verbose=False)
    print(f"Loaded {Path(model).name} (gpu layers {layers}) in {time.perf_counter() - t0:.1f}s")
    only = {s.strip() for s in args.only.split(",")} if args.only else None
    run_dir = (ROOT / "bench_results" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-loop-" + Path(model).stem[:20])).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for sc in bench.SCENARIOS:
        if only and sc["id"] not in only:
            continue
        print(f"[loop] {sc['id']} ...", flush=True)
        os.chdir(run_dir)
        r = await run_scenario(sc, llm, run_dir)
        os.chdir(ROOT)
        results.append(r)
        t = r["turns"][0]
        print(f"    {r['status']:7} {t['total_ms'] / 1000:.1f}s  {r['note'][:100]}", flush=True)
        (run_dir / "results.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print(f"\nReport: {write_report(results, model, run_dir)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="")
    ap.add_argument("--gpu-layers", type=int, default=None)
    ap.add_argument("--ctx", type=int, default=6144)
    ap.add_argument("--only", default="")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
