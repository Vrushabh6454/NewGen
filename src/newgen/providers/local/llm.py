"""Local LLM provider — llama.cpp 3-4B Q4 quantized model.

Role: classifier / fallback / simple-reasoning ONLY.
    - Fast intent classification (< 300ms target)
    - Confidence-based escalation to Gemini
    - Simple one-shot responses
    - Offline degraded operation

This is NOT a Gemini replacement. It does NOT handle:
    - Multi-step planning
    - Complex reasoning
    - Multimodal tasks
    - Anything where quality matters more than latency
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from newgen.providers.interfaces import LLMProvider

logger = logging.getLogger(__name__)


def _expose_cuda_runtime() -> None:
    """Let a CUDA build of llama.cpp find NVIDIA's runtime DLLs installed with pip
    (nvidia-cuda-runtime-cu12, nvidia-cublas-cu12), so no CUDA Toolkit is needed.

    llama_cpp loads its DLLs with the plain Windows search order, which reads PATH,
    so the folders go on PATH (and add_dll_directory for loaders that use it).
    """
    if os.name != "nt":
        return
    try:
        import nvidia  # type: ignore[import-not-found]  # namespace package from the nvidia-* wheels
    except ImportError:
        return
    path = os.environ.get("PATH", "")
    for base in list(getattr(nvidia, "__path__", [])):
        for bin_dir in Path(base).glob("*/bin"):
            if str(bin_dir) not in path:
                path = str(bin_dir) + os.pathsep + path
            try:
                os.add_dll_directory(str(bin_dir))
            except OSError:
                pass
    os.environ["PATH"] = path

# System prompt for intent classification
CLASSIFIER_PROMPT = """You are an intent classifier for a computer assistant.
Classify the user's input into one of these categories:
- computer_action: Launch app, click, type, files, terminal, browser, UI control
- screen_query: Questions about what's on screen
- information_query: General knowledge questions
- system_command: quit, help, status
- unknown: Cannot classify

Respond in JSON: {"intent_category": "...", "confidence": 0.0-1.0, "escalate": true/false, "reason": "..."}
Set escalate=true if the task is complex, multi-step, or ambiguous.
"""

# --- Heuristic file-search planning -------------------------------------------
# "find the invoice pdf i downloaded last week" -> file.search. Web searches
# ("search google for ..."), on-screen lookups ("find the OK button on screen")
# and "find out ..." questions are deliberately left to the other patterns.
import re as _re

_SEARCH_LEAD = _re.compile(
    r"^(?:(?:hey|ok|okay|newgen|please)[,\s]+)*"
    r"(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?"
    r"(?P<verb>"
    r"find(?:\s+me)?|locate|look\s+for|search(?:\s+for)?|"
    r"where(?:'s|\s+is|\s+are|\s+did\s+i\s+(?:save|put|download))"
    r")\s+(?P<rest>.+?)[\s?.!]*$",
    _re.I,
)
_SEARCH_WEB_BLOCK = _re.compile(
    r"\b(?:wikipedia|wiki|google|bing|duckduckgo|youtube|online|web|internet|website|amazon|reddit)\b", _re.I
)
_SEARCH_SCREEN_BLOCK = _re.compile(
    r"\b(?:on\s+(?:the\s+|my\s+)?screen|button|element|menu|icon|tab|window|dialog|link)\b|^click\b", _re.I
)
_SEARCH_FILE_HINT = _re.compile(
    r"\b(?:files?|pdfs?|docx?|docs?|documents?|images?|photos?|pictures?|pics?|screenshots?|videos?|"
    r"spreadsheets?|xlsx|csv|pptx?|presentations?|slides|zip|txt|mp3|mp4|jpe?g|png|exe|installer|"
    r"named|called|downloads?|downloaded|desktop|yesterday|today|last\s+week|this\s+week|last\s+month|"
    r"recent(?:ly)?|on\s+(?:my|this)\s+(?:pc|computer|laptop|machine|drive|disk))\b",
    _re.I,
)


def _file_search_plan(text: str) -> dict[str, Any] | None:
    """Return a one-step file.search plan when `text` asks to find a local file."""
    stripped = (text or "").strip()
    m = _SEARCH_LEAD.match(stripped)
    if not m:
        return None
    verb = m.group("verb").lower()
    rest = m.group("rest").strip()
    low = rest.lower()
    if not rest or low.startswith("out ") or low == "out":
        return None
    if _SEARCH_WEB_BLOCK.search(low) or _SEARCH_SCREEN_BLOCK.search(low):
        return None
    # A bare "search ..." is ambiguous (web vs disk): require a file-ish cue.
    if verb.startswith("search") and not _SEARCH_FILE_HINT.search(low):
        return None
    return {"steps": [{"action": "file.search", "target": rest, "value": "", "expect": "search results"}]}


class LocalLLMProvider(LLMProvider):
    """Local LLM via llama-cpp-python.

    Usage:
        provider = LocalLLMProvider(model_path="/path/to/model.gguf")
        if provider.is_available():
            result = await provider.classify("open Chrome")
    """

    def __init__(
        self,
        model_path: str = "",
        n_ctx: int = 2048,
        n_gpu_layers: int = -1,
        verbose: bool = False,
    ) -> None:
        """Initialize the local LLM provider.

        Args:
            model_path: Path to the GGUF model file.
            n_ctx: Context window size.
            n_gpu_layers: Number of layers to offload to GPU (-1 = all).
            verbose: Enable llama.cpp verbose output.
        """
        self._model_path = model_path
        self._n_ctx = n_ctx
        self._n_gpu_layers = n_gpu_layers
        self._verbose = verbose
        self._model: Any = None
        self._available = False

        if model_path:
            self._load_model()

    def _load_model(self) -> None:
        """Load the local model."""
        try:
            _expose_cuda_runtime()
            from llama_cpp import Llama  # type: ignore[import-untyped]

            try:
                self._model = Llama(
                    model_path=self._model_path,
                    n_ctx=self._n_ctx,
                    n_gpu_layers=self._n_gpu_layers,
                    verbose=self._verbose,
                )
            except Exception as e:
                # A bigger context needs more (V)RAM for its cache. Rather than losing the
                # local model entirely, fall back to the old 2048-token window.
                if self._n_ctx <= 2048:
                    raise
                logger.warning("Local LLM did not load with ctx=%d (%s); retrying with 2048", self._n_ctx, e)
                self._n_ctx = 2048
                self._model = Llama(
                    model_path=self._model_path,
                    n_ctx=self._n_ctx,
                    n_gpu_layers=self._n_gpu_layers,
                    verbose=self._verbose,
                )
            self._available = True
            logger.info(
                "Local LLM loaded: %s (ctx=%d, gpu_layers=%d)",
                self._model_path,
                self._n_ctx,
                self._n_gpu_layers,
            )
        except Exception as e:
            logger.warning("Failed to load local LLM: %s", e)
            self._available = False

    async def classify(self, text: str) -> dict[str, Any]:
        """Fast intent classification — target < 300ms.

        Falls back to a heuristic if the model is not loaded.
        """
        if not self._available or self._model is None:
            return self._heuristic_classify(text)

        try:
            output = self._model.create_chat_completion(
                messages=[
                    {"role": "system", "content": CLASSIFIER_PROMPT},
                    {"role": "user", "content": text}
                ],
                max_tokens=150,
                temperature=0.1,
            )

            response_text = output["choices"][0]["message"]["content"].strip()

            # Parse JSON response
            # Try to find JSON in the response
            try:
                result = json.loads(response_text)
            except json.JSONDecodeError:
                # Try to extract JSON from the response
                start = response_text.find("{")
                end = response_text.rfind("}") + 1
                if start >= 0 and end > start:
                    result = json.loads(response_text[start:end])
                else:
                    return self._heuristic_classify(text)

            return {
                "intent_category": result.get("intent_category", "unknown"),
                "confidence": float(result.get("confidence", 0.5)),
                "escalate": bool(result.get("escalate", False)),
                "reason": str(result.get("reason", "")),
            }

        except Exception as e:
            logger.warning("Local classification failed, using heuristic: %s", e)
            return self._heuristic_classify(text)

    async def plan(self, task_description: str, context: dict[str, Any]) -> dict[str, Any]:
        """Heuristic planner for the local model.
        
        Since the 3B local model can't reliably produce JSON tool plans,
        we use pattern matching for common tool-use patterns and fall back
        to a simple 'respond' action for everything else.
        """
        lower = task_description.strip().lower()
        
        # --- File operations ---
        # "create file X", "create a file X", "write to X", "make file X"
        import re
        
        # Pattern: create/make/write file with content
        # Matched on the original text (case-insensitive) so file names and content keep their case.
        file_match = re.search(
            r'(?:create|make|write)\s+(?:a\s+)?(?:[\w\s]+\s+)?file\s+(?:(?:named?|called)\s+)?([^\s]+?)(?:\s+(?:on|in|at)\s+(?:my\s+)?(\w+))?\s*(?:(?:and|with|containing)\s+(?:write|content|text)?\s*(.+))?$',
            task_description.strip(),
            re.I,
        )
        if file_match:
            filename = file_match.group(1).strip('\"\'')
            location = file_match.group(2)
            content = file_match.group(3) or "Hello, World!"
            
            # Resolve common locations
            import os
            location = location.lower() if location else location
            if location == "desktop":
                filepath = os.path.join(os.path.expanduser("~"), "Desktop", filename)
            elif location:
                filepath = os.path.join(os.path.expanduser("~"), location.capitalize(), filename)
            else:
                filepath = os.path.join(os.path.expanduser("~"), "Desktop", filename)
            
            # Clean up content - remove quotes and common prefixes
            content = re.sub(r'^["\']|["\']$', '', content.strip())
            content = re.sub(r'^(?:the\s+)?(?:write|text|content|words)\s+', '', content.strip(), flags=re.I)
            if not content.strip():
                content = "Hello, World!"
            
            logger.info(f"Heuristic plan: file.write -> {filepath}")
            return {
                "steps": [
                    {"action": "file.write", "target": filepath, "value": content, "expect": "file created"}
                ]
            }
        
        # Pattern: "read file X"
        read_match = re.search(r'(?:read|show|cat|open)\s+(?:the\s+)?(?:file\s+)?([^\s]+\.\w+)', lower)
        if read_match and not lower.startswith("open "):
            filepath = read_match.group(1)
            return {
                "steps": [
                    {"action": "file.read", "target": filepath, "expect": "file contents"}
                ]
            }
        
        # --- Local file search ---
        # "find the invoice pdf i downloaded last week", "where is my resume",
        # "look for files named report", "search for photos from yesterday"
        search_plan = _file_search_plan(task_description)
        if search_plan:
            logger.info("Heuristic plan: file.search -> %s", search_plan["steps"][0]["target"])
            return search_plan

        # --- Terminal commands ---
        # "run command X", "check python version", "execute X", "what is my python version"
        terminal_patterns = [
            (r'(?:run|execute)\s+(?:the\s+)?(?:command|script|file)\s+["\']?(.+?)["\']?\s*$', None),
            (r'(?:check|show|get|what(?:\'s|\s+is))\s+(?:my\s+)?(?:the\s+)?python\s+version', 'python --version'),
            (r'(?:check|show|get|what(?:\'s|\s+is))\s+(?:my\s+)?(?:the\s+)?node\s+version', 'node --version'),
            (r'(?:check|show|get|what(?:\'s|\s+is))\s+(?:my\s+)?(?:the\s+)?java\s+version', 'java --version'),
            (r'(?:check|show|get|what(?:\'s|\s+is))\s+(?:my\s+)?(?:the\s+)?git\s+version', 'git --version'),
            (r'(?:check|show|get)\s+(?:my\s+)?(?:the\s+)?ip\s*(?:address)?', 'ipconfig'),
            (r'(?:list|show)\s+(?:running\s+)?(?:processes|tasks)', 'tasklist'),
            (r'(?:check|show|get)\s+(?:my\s+)?(?:the\s+)?disk\s+(?:space|usage)', 'wmic logicaldisk get size,freespace,caption'),
            (r'(?:what|which)\s+(?:directory|folder)\s+(?:am\s+i|are\s+we)\s+in', 'cd'),
            (r'(?:show|list)\s+(?:my\s+)?(?:the\s+)?(?:current\s+)?(?:directory|folder|files)', 'dir'),
        ]
        
        for pattern, fixed_cmd in terminal_patterns:
            match = re.search(pattern, lower)
            if match:
                cmd = fixed_cmd if fixed_cmd else match.group(1).strip()
                logger.info(f"Heuristic plan: terminal.run -> {cmd}")
                return {
                    "steps": [
                        {"action": "terminal.run", "target": cmd, "expect": "command output"}
                    ]
                }
        
        # --- Browser / search ---
        # "search wikipedia for X", "search google for X", "look up X"
        search_match = re.search(
            r'(?:search|look\s+up|find)\s+(?:on\s+)?(?:wikipedia|wiki)\s+(?:for\s+)?(.+)',
            lower
        )
        if search_match:
            query = search_match.group(1).strip()
            url = f"https://en.wikipedia.org/wiki/{query.replace(' ', '_').title()}"
            logger.info(f"Heuristic plan: browser.navigate -> {url}")
            return {
                "steps": [
                    {"action": "browser.navigate", "target": url, "expect": "page loaded"},
                    {"action": "browser.extract_text", "target": "", "expect": "page text extracted"},
                    {"action": "respond", "target": f"Summarize the wikipedia article about {query}", "expect": "summary"},
                ]
            }
            
        google_match = re.search(
            r'(?:search|google|look\s+up)\s+(?:on\s+)?(?:google\s+)?(?:for\s+)?(.+)',
            lower
        )
        if google_match and 'wiki' not in lower:
            query = google_match.group(1).strip()
            url = f"https://www.google.com/search?q={query.replace(' ', '+')}"
            logger.info(f"Heuristic plan: browser.navigate -> {url}")
            return {
                "steps": [
                    {"action": "browser.navigate", "target": url, "expect": "search results loaded"},
                    {"action": "browser.extract_text", "target": "", "expect": "results extracted"},
                    {"action": "respond", "target": f"Summarize search results for: {query}", "expect": "summary"},
                ]
            }
        
        # "go to URL", "navigate to URL", "open URL in browser"
        url_match = re.search(r'(?:go\s+to|navigate\s+to|visit|browse)\s+(https?://\S+|www\.\S+|\S+\.\S+)', lower)
        if url_match:
            url = url_match.group(1)
            return {
                "steps": [
                    {"action": "browser.navigate", "target": url, "expect": "page loaded"},
                ]
            }
        
        # --- LLM-assisted planning for commands that don't match heuristics ---
        # Only try this if the model is available and the input looks like an action request
        if self._available and self._model is not None:
            action_keywords = ['create', 'make', 'write', 'read', 'delete', 'run', 'execute', 
                             'check', 'open', 'search', 'find', 'navigate', 'go to', 'visit',
                             'install', 'show', 'list', 'download', 'copy', 'move', 'rename']
            if any(kw in lower for kw in action_keywords):
                try:
                    llm_plan = self._llm_plan(task_description, context)
                    if llm_plan and llm_plan.get("steps"):
                        first_action = llm_plan["steps"][0].get("action", "")
                        if first_action != "respond":
                            logger.info("LLM-assisted plan: %s", first_action)
                            return llm_plan
                except Exception as e:
                    logger.warning("LLM-assisted planning failed: %s", e)
        
        # --- Default: text generation (the model responds conversationally) ---
        logger.info("Heuristic plan: no tool pattern matched, using respond")
        return {
            "steps": [
                {
                    "action": "respond",
                    "target": task_description,
                    "value": "",
                    "expect": "",
                }
            ],
            "note": "Local model — heuristic planner",
        }

    def _llm_plan(self, task_description: str, context: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """Ask the local LLM to generate a tool plan in JSON format."""
        
        failure_msg = ""
        if context and context.get("previous_result"):
            failure_msg = f"\n\nWARNING: Your previous plan failed with this result:\n{context['previous_result']}\nYou MUST change your plan to fix this error."

        import platform
        import os
        sys_info = f"Current OS: {platform.system()} | Home directory: {os.path.expanduser('~')}"
        
        plan_prompt = f"""You are a computer control agent. Given a user task, produce a JSON plan using these tools:
- file.write(target, value): Write content to a file path
- file.read(target): Read a file
- file.delete(target): Delete a file
- terminal.run(target): Run a shell command
- browser.navigate(target): Open a URL
- browser.extract_text(): Extract text from the browser page
- app.launch(target): Launch an application
- respond(target): Reply with text (ONLY if no tool is needed)

CRITICAL RULES:
1. If the user's intent is ambiguous or you are missing critical context, ALWAYS use the 'respond' tool to ask a clarifying question before guessing.
2. {sys_info}. Always use absolute paths for file.write and file.read if a specific location (like desktop) is requested.
3. Return ONLY valid JSON.

Example:
{{"steps": [{{"action": "terminal.run", "target": "python --version", "value": "", "expect": "version output"}}]}}

Task: """ + task_description + failure_msg + "\n\nJSON plan:"

        try:
            output = self._model.create_chat_completion(
                messages=[
                    {"role": "system", "content": "You are a JSON-only planner. Output ONLY valid JSON, no explanation."},
                    {"role": "user", "content": plan_prompt}
                ],
                max_tokens=300,
                temperature=0.1,
            )
            result_text = output["choices"][0]["message"]["content"].strip()
            
            # Extract JSON from response
            start = result_text.find("{")
            end = result_text.rfind("}") + 1
            if start >= 0 and end > start:
                plan = json.loads(result_text[start:end])
                if "steps" in plan and isinstance(plan["steps"], list):
                    return plan
        except Exception as e:
            logger.debug("LLM plan JSON parsing failed: %s", e)
        
        return None

    async def reason(self, prompt: str, context: dict[str, Any] | None = None) -> str:
        """Simple reasoning for non-complex tasks."""
        if not self._available or self._model is None:
            return "Local model not available. Please configure a model path."

        try:
            system_prompt = "You are NewGen, a helpful and friendly AI assistant. Answer questions accurately and concisely. Use any background memory or context provided to personalize your response."
            if context:
                ctx_str = json.dumps(context, indent=2, default=str)
                system_prompt += f"\n\nContext:\n{ctx_str[:4000]}"

            prompt, reply_tokens = self._fit_prompt(prompt, system_prompt, 500)
            output = self._model.create_chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=reply_tokens,
                temperature=0.7,
            )
            return output["choices"][0]["message"]["content"].strip()
        except Exception as e:
            return f"Local reasoning failed: {e}"

    def _fit_prompt(self, prompt: str, system_prompt: str, max_tokens: int) -> tuple[str, int]:
        """Make the prompt fit the model's context window instead of failing.

        Keeps the start (instructions) and the end (the user's request and any selected
        text) and drops the middle (older memory) when the prompt is too long. Returns
        (prompt, max_tokens), shrinking the reply budget a little for small windows.
        """
        model = self._model
        try:
            n_ctx = int(model.n_ctx()) if hasattr(model, "n_ctx") else self._n_ctx
            tokenize = model.tokenize
        except Exception:
            return prompt, max_tokens
        reply = min(max_tokens, max(256, n_ctx // 4))
        overhead = 48  # chat template tokens
        try:
            sys_len = len(tokenize(system_prompt.encode("utf-8"), add_bos=False))
            tokens = tokenize(prompt.encode("utf-8"), add_bos=False)
        except Exception:
            return prompt, reply
        room = n_ctx - sys_len - overhead - reply
        if len(tokens) <= room:
            return prompt, reply
        if room < 64:
            return prompt[-400:], reply
        head, tail = int(room * 0.35), room - int(room * 0.35) - 12
        try:
            detok = model.detokenize
            start = detok(tokens[:head]).decode("utf-8", errors="ignore")
            end = detok(tokens[-tail:]).decode("utf-8", errors="ignore")
        except Exception:
            ratio = room / max(1, len(tokens))
            keep = int(len(prompt) * ratio)
            start, end = prompt[: int(keep * 0.35)], prompt[-int(keep * 0.65):]
        logger.info("Local prompt trimmed from %d to ~%d tokens to fit ctx=%d", len(tokens), room, n_ctx)
        return f"{start}\n…(older context trimmed to fit the local model)…\n{end}", reply

    async def generate_stream(self, prompt: str):
        """Stream text generation."""
        if not self._available or self._model is None:
            yield "Local model not available."
            return

        import asyncio
        import threading
        
        q = asyncio.Queue()
        loop = asyncio.get_event_loop()
        
        # Build a system prompt that instructs the model to use memory context
        system_prompt = (
            "You are NewGen, a helpful, friendly, and intelligent AI assistant. "
            "You remember previous conversations using the provided Background Memory. "
            "CRITICAL RULES: "
            "1. Be conversational and human-like. "
            "2. DO NOT repeat raw system logs, URLs, IP addresses, or tracking codes to the user. "
            "3. If a previous task result contains technical jargon or long URLs, summarize it naturally in one sentence. "
            "4. DO NOT greet the user by name in every single message. Only use their name if specifically asked. "
            "5. Be concise but warm."
        )
        prompt, reply_tokens = self._fit_prompt(prompt, system_prompt, 500)

        def _generate():
            try:
                output = self._model.create_chat_completion(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=reply_tokens,
                    temperature=0.7,
                    stream=True
                )
                for chunk in output:
                    delta = chunk["choices"][0].get("delta", {})
                    if "content" in delta:
                        loop.call_soon_threadsafe(q.put_nowait, delta["content"])
                loop.call_soon_threadsafe(q.put_nowait, None)
            except Exception as e:
                loop.call_soon_threadsafe(q.put_nowait, e)

        threading.Thread(target=_generate, daemon=True).start()

        while True:
            chunk = await q.get()
            if chunk is None:
                break
            if isinstance(chunk, Exception):
                logger.error("Local generation stream failed: %s", chunk)
                raise chunk
            yield chunk

    async def generate(self, prompt: str) -> str:
        """Simple text generation."""
        if not self._available or self._model is None:
            return "Local model not available."

        try:
            system_prompt = (
                "You are NewGen, a helpful, friendly, and intelligent AI assistant. "
                "You remember previous conversations. If the user's message includes "
                "'Background Memory' or 'Recent Interactions' or 'User Preferences', "
                "use that information to provide personalized and context-aware responses. "
                "Be concise but warm."
            )
            prompt, reply_tokens = self._fit_prompt(prompt, system_prompt, 500)
            output = self._model.create_chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=reply_tokens,
                temperature=0.7,
            )
            return output["choices"][0]["message"]["content"].strip()
        except Exception as e:
            return f"Generation failed: {e}"

    def get_name(self) -> str:
        """Return provider name."""
        return "local-llama-cpp"

    def is_available(self) -> bool:
        """Check if the local model is loaded."""
        return self._available

    def _heuristic_classify(self, text: str) -> dict[str, Any]:
        """Rule-based fallback when model is not available."""
        lower = text.strip().lower()

        if lower == "open" or lower.startswith("open "):
            return {
                "intent_category": "computer_action",
                "confidence": 0.95,
                "escalate": False,
                "reason": "heuristic: app launch pattern",
            }

        screen_phrases = [
            "what's on my screen", "whats on my screen", "what is on my screen",
            "what's this", "describe screen", "read screen",
        ]
        if any(p in lower for p in screen_phrases):
            return {
                "intent_category": "screen_query",
                "confidence": 0.9,
                "escalate": False,
                "reason": "heuristic: screen query pattern",
            }

        if lower in ("quit", "exit", "help", "status"):
            return {
                "intent_category": "system_command",
                "confidence": 1.0,
                "escalate": False,
                "reason": "heuristic: system command",
            }
        
        # File/terminal/browser patterns should be classified as computer_action
        import re
        if re.search(r'(?:create|make|write|read|delete)\s+(?:a\s+)?file', lower):
            return {
                "intent_category": "computer_action",
                "confidence": 0.95,
                "escalate": False,
                "reason": "heuristic: file operation",
            }
        if re.search(r'(?:run|execute)\s+(?:command|cmd)', lower) or re.search(r'(?:check|show|get|what)\s+.+\s+version', lower):
            return {
                "intent_category": "computer_action",
                "confidence": 0.95,
                "escalate": False,
                "reason": "heuristic: terminal operation",
            }
        if re.search(r'(?:search|look up|browse|navigate|visit)\s+', lower):
            return {
                "intent_category": "computer_action",
                "confidence": 0.90,
                "escalate": False,
                "reason": "heuristic: browser operation",
            }

        return {
            "intent_category": "unknown",
            "confidence": 0.3,
            "escalate": True,
            "reason": "heuristic: unknown intent, needs cloud reasoning",
        }

