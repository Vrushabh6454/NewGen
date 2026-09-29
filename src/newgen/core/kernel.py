"""Agent Kernel — central orchestrator for NewGen (TRD §3.2).

Owns the lifecycle of every task. The kernel loop:
    understand → context → route → plan → policy check → execute → observe → verify
                                                                          ↓
                                                              success → respond
                                                              fail → diagnose → replan

Task states are first-class from Phase 0:
    PENDING → RUNNING → PAUSED → RESUMED → COMPLETED | FAILED | CANCELLED

Interrupt handling is built in from day one — retrofitting it later is expensive.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from newgen.core.contracts import (
    AuditRecord,
    Intent,
    IntentCategory,
    Observation,
    Plan,
    PlanStep,
    RouteDecision,
    TaskState,
    TaskStatus,
)
from newgen.core.context_engine import ContextEngine
from newgen.core.router import ModelRouter
from newgen.core.verifier import Verifier
from newgen.events.event_bus import Event, EventBus, EventType
from newgen.executor.screen_actions import ScreenExecutor
from newgen.memory.working import TaskSummary, WorkingMemory
from newgen.perception.accessibility import AccessibilityPerception
from newgen.perception.ocr import OCRPerception
from newgen.security.audit_log import AuditLog
from newgen.security.policy_gate import PolicyDecision, PolicyGate

logger = logging.getLogger(__name__)


class AgentKernel:
    """The central orchestrator — wires all components and runs the task loop.

    Usage:
        kernel = AgentKernel()
        kernel.initialize()
        result = await kernel.process("open Chrome")
    """

    def __init__(
        self,
        router: ModelRouter | None = None,
        policy_gate: PolicyGate | None = None,
        screen_executor: ScreenExecutor | None = None,
        accessibility: AccessibilityPerception | None = None,
        ocr: OCRPerception | None = None,
        context_engine: ContextEngine | None = None,
        verifier: Verifier | None = None,
        working_memory: WorkingMemory | None = None,
        event_bus: EventBus | None = None,
        audit_log: AuditLog | None = None,
        llm_provider: Any = None,
        vision_provider: Any = None,
    ) -> None:
        # Core components
        self._router = router or ModelRouter()
        self._policy_gate = policy_gate or PolicyGate()
        self._verifier = verifier or Verifier()
        self._event_bus = event_bus or EventBus()
        
        # Tool Registry
        from newgen.core.tool_registry import ToolRegistry
        self._tool_registry = ToolRegistry()
        
        # Decision Fabric
        from newgen.decision.decision_fabric import DecisionFabric
        self._decision_fabric = DecisionFabric()

        # Perception
        self._accessibility = accessibility or AccessibilityPerception()
        self._ocr = ocr or OCRPerception()

        # Execution
        self._screen_executor = screen_executor or ScreenExecutor(
            accessibility=self._accessibility
        )

        # Context & Memory
        from newgen.memory.memory_manager import MemoryManager
        self._memory = MemoryManager()
        self._context_engine = context_engine or ContextEngine(
            memory_manager=self._memory
        )

        # Audit
        self._audit_log = audit_log or AuditLog()

        # Providers (set via configure_providers)
        self._primary_llm: Any = llm_provider
        self._fallback_llm: Any = None
        self._vision_provider = vision_provider

        # Active tasks
        self._tasks: dict[str, TaskState] = {}
        self._primary_cooldown_until = 0.0
        
        # Callbacks
        self._confirmation_callback = None

    def set_confirmation_callback(self, callback) -> None:
        """Set an async callback to request user confirmation for gated actions.
        Callback signature: async def confirm(action: str, target: str) -> bool
        """
        self._confirmation_callback = callback

    def get_task(self, task_id: str) -> TaskState | None:
        """Get a task by its ID."""
        return self._tasks.get(task_id)

    def shutdown(self) -> None:
        """Shutdown the kernel and safely close resources."""
        if hasattr(self, "_memory"):
            self._memory.shutdown()
        logger.info("AgentKernel shut down.")

    def initialize(self) -> None:
        """Initialize all subsystems."""
        self._audit_log.initialize()
        self._register_builtin_tools()
        import os
        from newgen.decision.jev_decision_provider import JevDecisionProvider
        from newgen.decision.decision_cache_provider import DecisionCacheProvider
        
        # Wire up L1 Decision Cache
        self._decision_fabric.register_provider(DecisionCacheProvider())
        
        # Wire up the real TypeSafe AI Jev model as the L2 provider
        jev_provider = JevDecisionProvider(api_key=os.getenv("TYPESAFE_API_KEY"))
        self._decision_fabric.register_provider(jev_provider)
            
        logger.info("Agent Kernel initialized")
        
    def _register_builtin_tools(self) -> None:
        """Register Phase 0 built-in screen tools and Phase 2 file/terminal tools."""
        # 1. Screen Tools
        for name, func in [
            ("app.launch", self._screen_executor.launch_app),
            ("screen.click", self._screen_executor.click),
            ("screen.type", self._screen_executor.type_text),
            ("screen.scroll", self._screen_executor.scroll),
        ]:
            desc = self._screen_executor.get_tool_descriptor(name)
            if desc:
                # Wrap sync screen_executor methods to handle returned result object
                def make_handler(f):
                    def handler(*args, **kwargs):
                        res = f(*args, **kwargs)
                        return res.message if hasattr(res, "message") else str(res)
                    return handler
                self._tool_registry.register(desc, make_handler(func))
                
        # 2. File Tools
        from newgen.executor.file_actions import FileExecutor
        self._file_executor = FileExecutor()
        for desc in self._file_executor.get_tool_descriptors():
            if desc.name == "file.read":
                self._tool_registry.register(desc, self._file_executor.read_file)
            elif desc.name == "file.write":
                self._tool_registry.register(desc, self._file_executor.write_file)
            elif desc.name == "file.delete":
                self._tool_registry.register(desc, self._file_executor.delete_file)
            elif desc.name == "file.list":
                self._tool_registry.register(desc, self._file_executor.list_directory)
                
        # 3. Terminal Tools
        from newgen.executor.terminal_actions import TerminalExecutor
        self._terminal_executor = TerminalExecutor()
        for desc in self._terminal_executor.get_tool_descriptors():
            if desc.name == "terminal.run":
                self._tool_registry.register(desc, self._terminal_executor.run_command)
                
        # 4. Browser Tools
        from newgen.executor.browser_actions import BrowserExecutor
        self._browser_executor = BrowserExecutor()
        for desc in self._browser_executor.get_tool_descriptors():
            if desc.name == "browser.navigate":
                self._tool_registry.register(desc, self._browser_executor.navigate)
            elif desc.name == "browser.click":
                self._tool_registry.register(desc, self._browser_executor.click)
            elif desc.name == "browser.type":
                self._tool_registry.register(desc, self._browser_executor.type_text)
            elif desc.name == "browser.extract_text":
                self._tool_registry.register(desc, self._browser_executor.extract_text)
            elif desc.name == "browser.close":
                self._tool_registry.register(desc, self._browser_executor.close)

    async def process(self, raw_input: str) -> str:
        """Process a user input through the full kernel loop.

        This is the main entry point for all user requests.

        Args:
            raw_input: The raw text input from the user.

        Returns:
            Response string to show the user.
        """
        start_time = time.monotonic()

        # Create task
        task = TaskState(raw_input=raw_input)
        task.update_status(TaskStatus.RUNNING)
        self._tasks[task.id] = task

        await self._event_bus.publish(
            Event(type=EventType.TASK_STARTED, data={"task_id": task.id})
        )

        try:
            result = await self._execute_task(task, start_time)
            return result
        except Exception as e:
            logger.error("Task %s failed with exception: %s", task.id, e)
            task.error = str(e)
            task.update_status(TaskStatus.FAILED)
            await self._record_audit(task, start_time, success=False)
            await self._event_bus.publish(
                Event(
                    type=EventType.TASK_FAILED,
                    data={"task_id": task.id, "error": str(e)},
                )
            )
            return f"Error: {e}"
        finally:
            self._memory.working.clear_temp(task.id)

    async def process_stream(self, raw_input: str):
        """Process a user input through the full kernel loop, streaming the final response."""
        start_time = time.monotonic()
        task = TaskState(raw_input=raw_input)
        task.update_status(TaskStatus.RUNNING)
        self._tasks[task.id] = task

        await self._event_bus.publish(
            Event(type=EventType.TASK_STARTED, data={"task_id": task.id})
        )

        try:
            full_result = ""
            async for chunk in self._execute_task_stream(task, start_time):
                full_result += chunk
                yield chunk
            task.result = full_result
        except Exception as e:
            logger.error("Task %s failed with exception: %s", task.id, e)
            task.error = str(e)
            task.update_status(TaskStatus.FAILED)
            await self._record_audit(task, start_time, success=False)
            await self._event_bus.publish(
                Event(type=EventType.TASK_FAILED, data={"task_id": task.id, "error": str(e)})
            )
            yield f"Error: {e}"
        finally:
            self._memory.working.clear_temp(task.id)

    async def _execute_task(self, task: TaskState, start_time: float) -> str:
        """Execute the full kernel loop for a task.

        understand → context → route → plan → policy → execute → verify
        """
        # --- Step 1: Pre-classification routing (deterministic fast path) ---
        pre_route = self._router.route_raw(task.raw_input)

        if pre_route == RouteDecision.DETERMINISTIC:
            det_res = await self._handle_deterministic(task, start_time)
            if det_res is not None:
                return det_res

        # --- Step 2: Classify intent (local model) ---
        intent = await self._classify_intent(task)
        task.intent = intent

        # --- Step 3: Assemble context ---
        context = self._context_engine.assemble(task)

        # Add screen state if the task needs it
        if self._context_engine.needs_screen_state(intent):
            screen_desc = self._get_screen_description()
            self._context_engine.add_screen_context(context, screen_desc)

        # --- Step 4: Route ---
        from newgen.decision.decision_request import DecisionRequest
        
        req = DecisionRequest(
            task_state=task,
            question="Should this task be routed locally or to the cloud?",
            context={"intent": intent.model_dump() if intent else None}
        )
        decision_result = await self._decision_fabric.decide(req)
        
        if decision_result.decision == "cloud" or (not decision_result.decision and self._router.route(intent) == RouteDecision.CLOUD):
            route = RouteDecision.CLOUD
        elif decision_result.decision == "local" or (not decision_result.decision and self._router.route(intent) == RouteDecision.LOCAL):
            route = RouteDecision.LOCAL
        else:
            route = self._router.route(intent)
            
        if route == RouteDecision.DETERMINISTIC:
            det_res = await self._handle_deterministic(task, start_time)
            if det_res is not None:
                return det_res
            # If deterministic router failed to handle it, treat as LOCAL
            route = RouteDecision.LOCAL

        # --- Step 5: Plan ---
        plan = await self._create_plan(task, route, context)
        task.plan = plan

        # --- Step 6: Execute plan steps ---
        result = await self._execute_plan(task, plan)
        task.result = result
        task.update_status(TaskStatus.COMPLETED)

        # --- Record audit & memory ---
        await self._record_audit(task, start_time, success=True)
        self._memory.record_turn(task.raw_input, task.result, task.id, success=True)

        await self._event_bus.publish(
            Event(
                type=EventType.TASK_COMPLETED,
                data={"task_id": task.id, "result": result},
            )
        )

        return result

    async def _execute_task_stream(self, task: TaskState, start_time: float):
        """Execute the full kernel loop, yielding streamed responses."""
        pre_route = self._router.route_raw(task.raw_input)
        if pre_route == RouteDecision.DETERMINISTIC:
            det_res = await self._handle_deterministic(task, start_time)
            if det_res is not None:
                yield det_res
                return

        intent = await self._classify_intent(task)
        task.intent = intent

        context = self._context_engine.assemble(task)
        if self._context_engine.needs_screen_state(intent):
            screen_desc = self._get_screen_description()
            self._context_engine.add_screen_context(context, screen_desc)

        from newgen.decision.decision_request import DecisionRequest
        
        req = DecisionRequest(
            task_state=task,
            question="Should this task be routed locally or to the cloud?",
            context={"intent": intent.model_dump() if intent else None}
        )
        decision_result = await self._decision_fabric.decide(req)
        
        if decision_result.decision == "cloud" or (not decision_result.decision and self._router.route(intent) == RouteDecision.CLOUD):
            route = RouteDecision.CLOUD
        elif decision_result.decision == "local" or (not decision_result.decision and self._router.route(intent) == RouteDecision.LOCAL):
            route = RouteDecision.LOCAL
        else:
            route = self._router.route(intent)
            
        if route == RouteDecision.DETERMINISTIC:
            det_res = await self._handle_deterministic(task, start_time)
            if det_res is not None:
                yield det_res
                return
            route = RouteDecision.LOCAL

        max_replans = 3
        replan_count = 0
        full_result = ""
        
        while replan_count < max_replans:
            plan = await self._create_plan(task, route, context)
            task.plan = plan

            full_result = ""
            replan_requested = False
            async for chunk in self._execute_plan_stream(task, plan):
                full_result += chunk
                if "[REPLAN_REQUIRED]" in chunk:
                    replan_requested = True
                else:
                    yield chunk
            
            if not replan_requested:
                break
                
            replan_count += 1
            if replan_count < max_replans:
                logger.info("Replanning %d/%d", replan_count, max_replans)
                context["previous_result"] = full_result
                task.update_status(TaskStatus.REPLANNING)
            else:
                logger.warning("Max replans reached. Aborting.")

        task.result = full_result
        if task.status != TaskStatus.FAILED:
            task.update_status(TaskStatus.COMPLETED)
            
        await self._record_audit(task, start_time, success=True)
        logger.info("MEMORY: Recording task result (%d chars): '%s'", len(full_result), full_result[:80])
        self._memory.record_turn(task.raw_input, full_result, task.id, success=True)

        await self._event_bus.publish(
            Event(
                type=EventType.TASK_COMPLETED,
                data={"task_id": task.id, "result": task.result},
            )
        )

    async def _handle_deterministic(
        self, task: TaskState, start_time: float
    ) -> str:
        """Handle a deterministic action — no model call needed.

        This is the fast path. Target: < 800ms total.
        """
        raw = task.raw_input.strip()
        raw_lower = raw.lower()

        # System commands
        if raw_lower in ("quit", "exit"):
            task.update_status(TaskStatus.COMPLETED)
            return "__EXIT__"

        if raw_lower == "help":
            task.update_status(TaskStatus.COMPLETED)
            return self._get_help_text()

        if raw_lower == "status":
            task.update_status(TaskStatus.COMPLETED)
            return self._get_status_text()

        # App launch: "open <app>"
        if raw_lower == "open" or raw_lower.startswith("open "):
            app_name = raw[4:].strip() if raw_lower.startswith("open") else ""
            if not app_name:
                return "Please specify an application name. Example: 'open Chrome'"

            # Policy check
            tool_desc = self._tool_registry.get_descriptor("app.launch")
            if tool_desc:
                decision = self._policy_gate.check(tool_desc)
                if decision == PolicyDecision.BLOCK:
                    return f"Blocked: launching '{app_name}' is not allowed."
                if decision == PolicyDecision.CONFIRM:
                    if self._confirmation_callback:
                        confirmed = await self._confirmation_callback("app.launch", app_name)
                        if not confirmed:
                            return f"Cancelled: user denied permission to launch '{app_name}'."
                    else:
                        logger.info(f"Auto-confirming 'app.launch' (no callback wired)")

            # Execute
            result = self._screen_executor.launch_app(app_name)

            # Record
            task.intent = Intent(
                raw_input=raw,
                intent_category=IntentCategory.COMPUTER_ACTION,
                confidence=1.0,
                escalate=False,
            )
            task.plan = Plan(
                steps=[PlanStep(
                    step=1,
                    action="app.launch",
                    target=app_name,
                    expect=f"app.is_running({app_name}) == True",
                )],
                source=RouteDecision.DETERMINISTIC,
            )

            if result.success:
                task.result = result.message
                task.update_status(TaskStatus.COMPLETED)
                await self._record_audit(task, start_time, success=True)
                self._memory.record_turn(task.raw_input, task.result, task.id, success=True)
                return result.message
            else:
                task.error = result.message
                task.update_status(TaskStatus.FAILED)
                await self._record_audit(task, start_time, success=False)
                return result.message

        # "what's on my screen" and variants
        if any(
            phrase in raw_lower
            for phrase in ["what's on my screen", "whats on my screen", "what is on my screen", "what's this", "describe screen"]
        ):
            return await self._handle_screen_query(task, start_time)

        # If we reach here, it's not a known deterministic command
        return None

    async def _handle_screen_query(
        self, task: TaskState, start_time: float
    ) -> str:
        """Handle 'what's on my screen' — perception-first, cloud vision last resort."""
        task.intent = Intent(
            raw_input=task.raw_input,
            intent_category=IntentCategory.SCREEN_QUERY,
            confidence=1.0,
        )

        # 1. Try accessibility tree first (cheapest)
        screen_desc = self._get_screen_description()

        if screen_desc and "not available" not in screen_desc.lower():
            task.result = f"Here's what I can see on your screen:\n\n{screen_desc}"
            task.update_status(TaskStatus.COMPLETED)
            await self._record_audit(task, start_time, success=True)
            self._memory.record_turn(task.raw_input, task.result, task.id, success=True)
            return task.result

        # 2. Try OCR
        screenshot_bytes = self._screen_executor.capture_screenshot()
        if screenshot_bytes and self._ocr.is_available:
            from PIL import Image
            import io

            image = Image.open(io.BytesIO(screenshot_bytes))
            ocr_text = self._ocr.extract_text(image)

            if ocr_text.strip():
                task.result = f"Here's what I can read on your screen (via OCR):\n\n{ocr_text}"
                task.update_status(TaskStatus.COMPLETED)
                await self._record_audit(task, start_time, success=True)
                self._memory.record_turn(task.raw_input, task.result, task.id, success=True)
                return task.result

        # 3. Cloud vision as LAST RESORT
        if screenshot_bytes and self._vision_provider is not None:
            try:
                description = await self._vision_provider.describe_screen(
                    screenshot_bytes, task.raw_input
                )
                task.result = f"Here's what I see on your screen:\n\n{description}"
                task.update_status(TaskStatus.COMPLETED)
                await self._record_audit(task, start_time, success=True)
                self._memory.record_turn(task.raw_input, task.result, task.id, success=True)
                return task.result
            except Exception as e:
                logger.error("Cloud vision failed: %s", e)

        # 4. All perception failed
        task.result = "I couldn't read your screen. The accessibility tree and OCR were unavailable, and cloud vision could not be reached."
        task.update_status(TaskStatus.FAILED)
        await self._record_audit(task, start_time, success=False)
        return task.result

    def _is_primary_available(self) -> bool:
        if self._primary_llm is None:
            return False
        import time
        return time.time() >= self._primary_cooldown_until

    def _mark_primary_failed(self) -> None:
        import time
        self._primary_cooldown_until = time.time() + 300  # 5 minutes cooldown
        logger.warning("Primary LLM marked offline for 5 minutes due to failure.")

    async def _classify_intent(self, task: TaskState) -> Intent:
        """Classify intent using the local model (or fallback to heuristics).
        
        Target: < 300ms on the local fast path.
        """
        if self._is_primary_available():
            try:
                result = await self._primary_llm.classify(task.raw_input)
                return Intent(
                    raw_input=task.raw_input,
                    intent_category=IntentCategory(
                        result.get("intent_category", "unknown")
                    ),
                    confidence=float(result.get("confidence", 0.5)),
                    escalate=bool(result.get("escalate", False)),
                    reason=str(result.get("reason", "")),
                )
            except Exception as e:
                logger.warning("Primary LLM classification failed, attempting fallback: %s", e)
                self._mark_primary_failed()
                
        if self._fallback_llm is not None:
            try:
                result = await self._fallback_llm.classify(task.raw_input)
                return Intent(
                    raw_input=task.raw_input,
                    intent_category=IntentCategory(
                        result.get("intent_category", "unknown")
                    ),
                    confidence=float(result.get("confidence", 0.5)),
                    escalate=bool(result.get("escalate", False)),
                    reason=str(result.get("reason", "")),
                )
            except Exception as fe:
                logger.warning("Fallback LLM classification failed, using heuristic: %s", fe)

        # Heuristic fallback when no LLM provider is configured or all fail
        return self._heuristic_classify(task.raw_input)

    def _heuristic_classify(self, raw_input: str) -> Intent:
        """Simple rule-based intent classification fallback.

        Used when the local LLM is not available or fails.
        """
        lower = raw_input.strip().lower()

        # App launch
        if lower == "open" or lower.startswith("open "):
            return Intent(
                raw_input=raw_input,
                intent_category=IntentCategory.COMPUTER_ACTION,
                confidence=0.95,
            )

        # Screen queries
        screen_phrases = [
            "what's on my screen", "whats on my screen", "what is on my screen",
            "what's this", "describe screen", "read screen",
        ]
        if any(p in lower for p in screen_phrases):
            return Intent(
                raw_input=raw_input,
                intent_category=IntentCategory.SCREEN_QUERY,
                confidence=0.9,
            )

        # System commands
        if lower in ("quit", "exit", "help", "status"):
            return Intent(
                raw_input=raw_input,
                intent_category=IntentCategory.SYSTEM_COMMAND,
                confidence=1.0,
            )

        # Unknown — escalate to cloud
        return Intent(
            raw_input=raw_input,
            intent_category=IntentCategory.UNKNOWN,
            confidence=0.3,
            escalate=True,
            reason="heuristic classifier: unknown intent",
        )

    async def _create_plan(
        self,
        task: TaskState,
        route: RouteDecision,
        context: dict[str, Any],
    ) -> Plan:
        """Create an execution plan using the appropriate model.

        Deterministic tasks get a single-step plan without a model call.
        Complex tasks get a multi-step plan from Gemini (or fallback).
        """
        # --- CLOUD route: try Gemini first, then local fallback ---
        if route == RouteDecision.CLOUD:
            if self._is_primary_available():
                try:
                    plan_data = await self._primary_llm.plan(task.raw_input, context)
                    steps = [
                        PlanStep(
                            step=i + 1,
                            action=s.get("action", ""),
                            target=s.get("target", ""),
                            value=s.get("value", ""),
                            expect=s.get("expect", ""),
                        )
                        for i, s in enumerate(plan_data.get("steps", []))
                    ]
                    return Plan(steps=steps, source=RouteDecision.CLOUD)
                except Exception as e:
                    logger.error("Primary LLM planning failed: %s", e)
                    self._mark_primary_failed()
        
        # --- LOCAL route OR cloud failed: use the local model's heuristic planner ---
        if self._fallback_llm is not None:
            logger.info("Using local/fallback LLM for planning...")
            try:
                plan_data = await self._fallback_llm.plan(task.raw_input, context)
                steps = [
                    PlanStep(
                        step=i + 1,
                        action=s.get("action", ""),
                        target=s.get("target", ""),
                        value=s.get("value", ""),
                        expect=s.get("expect", ""),
                    )
                    for i, s in enumerate(plan_data.get("steps", []))
                ]
                return Plan(steps=steps, source=RouteDecision.LOCAL)
            except Exception as fe:
                logger.error("Fallback LLM planning failed: %s", fe)

        # Absolute fallback: simple single-step respond plan
        return Plan(
            steps=[PlanStep(
                step=1,
                action="respond",
                target=task.raw_input,
            )],
            source=route,
        )

    async def _execute_plan(self, task: TaskState, plan: Plan) -> str:
        """Execute all steps in a plan with verification."""
        results: list[str] = []

        for step in plan.steps:
            task.current_step = step.step

            # Policy check for each step
            tool_desc = self._tool_registry.get_descriptor(step.action)
            if tool_desc:
                decision = self._policy_gate.check(tool_desc)
                if decision == PolicyDecision.BLOCK:
                    return f"Blocked: action '{step.action}' is not allowed (risk tier: CRITICAL)."
                if decision == PolicyDecision.CONFIRM:
                    if self._confirmation_callback:
                        confirmed = await self._confirmation_callback(step.action, step.target)
                        if not confirmed:
                            return f"Cancelled: user denied permission for '{step.action}'."
                    else:
                        logger.info("Action '%s' requires confirmation (auto-confirming)", step.action)

            # Execute step
            before_state: dict[str, Any] = {}
            result = await self._execute_step(step)
            after_state: dict[str, Any] = {"result": result}

            # Verify
            observation = self._verifier.verify(step, before_state, after_state)
            task.observations.append(observation)

            if not observation.success and self._verifier.should_retry(0):
                logger.info("Retrying step %d with adjusted grounding", step.step)
                result = await self._execute_step(step)
                retry_obs = self._verifier.verify(step, before_state, {"result": result})
                task.observations.append(retry_obs)

                if not retry_obs.success:
                    return f"Step {step.step} failed after retry: {retry_obs.error}"

            results.append(result)

        return "\n".join(results) if results else "Task completed."

    async def _execute_plan_stream(self, task: TaskState, plan: Plan):
        """Execute all steps in a plan, streaming results if supported."""
        from newgen.task.task_graph import TaskGraph
        from newgen.task.task_step import TaskStep as JevTaskStep
        from newgen.task.task_state import TaskState as JevTaskState, TaskStatus as JevTaskStatus
        from newgen.task.task_orchestrator import TaskOrchestrator
        
        graph = TaskGraph()
        prev_step_id = None
        for p_step in plan.steps:
            j_step = JevTaskStep(
                type=p_step.action,
                inputs={"target": p_step.target, "value": p_step.value},
                expected_result=p_step.expect,
            )
            j_step.metadata["original_plan_step"] = p_step
            if prev_step_id:
                j_step.dependencies.append(prev_step_id)
            graph.add_step(j_step)
            prev_step_id = j_step.step_id
            
        j_state = JevTaskState(raw_input=task.raw_input)
        j_state.update_status(JevTaskStatus.CREATED)
        
        async def orchestrator_execute(j_step: JevTaskStep):
            p_step = j_step.metadata["original_plan_step"]
            task.current_step = p_step.step
            
            tool_desc = self._tool_registry.get_descriptor(j_step.type)
            if tool_desc:
                decision = self._policy_gate.check(tool_desc)
                if decision == PolicyDecision.BLOCK:
                    raise Exception(f"Blocked: action '{j_step.type}' is not allowed.")
                if decision == PolicyDecision.CONFIRM:
                    if self._confirmation_callback:
                        target_arg = j_step.inputs.get("target", "")
                        confirmed = await self._confirmation_callback(j_step.type, target_arg)
                        if not confirmed:
                            raise Exception(f"Cancelled: user denied permission for '{j_step.type}'.")
                    else:
                        logger.info("Auto-confirming '%s' (no confirmation callback wired)", j_step.type)

            if j_step.type == "respond":
                return self._execute_respond_stream(p_step)
            else:
                # Phase 14: Connect TaskGraph accurately to tool registry execution
                # We filter out empty string arguments to allow default kwargs to apply
                # However, for file.write, if it generated an empty string, it's better to pass it.
                # Actually, let's just pass all keys that are present in the inputs.
                exec_kwargs = {k: v for k, v in j_step.inputs.items() if v != "" or k in tool_desc.inputs if tool_desc}
                if not tool_desc:
                    exec_kwargs = j_step.inputs
                    
                before_state: dict[str, Any] = {}
                
                # Execute dynamically via ToolRegistry
                full_result = await self._tool_registry.execute(j_step.type, **exec_kwargs)
                
                after_state: dict[str, Any] = {"result": full_result}
                observation = self._verifier.verify(p_step, before_state, after_state)
                task.observations.append(observation)
                return full_result

        def orchestrator_execute_sync(j_step: JevTaskStep):
            p_step = j_step.metadata["original_plan_step"]
            if j_step.type == "respond":
                return self._execute_respond_stream(p_step)
            else:
                return orchestrator_execute(j_step)
            
        orchestrator = TaskOrchestrator(orchestrator_execute_sync, decision_fabric=self._decision_fabric)
        
        try:
            async for chunk in orchestrator.tick(j_state, graph):
                if chunk != "\nTask fully completed.":
                    yield chunk
        except Exception as e:
            yield f"\nTask failed: {e}"

    async def _execute_step(self, step: PlanStep) -> str:
        """Execute a single plan step."""
        action = step.action

        await self._event_bus.publish(
            Event(
                type=EventType.TOOL_EXECUTING,
                data={"action": action, "target": step.target},
            )
        )

        try:
            if action == "respond":
                # Inject working memory context into the prompt
                prompt = step.target
                try:
                    bg_context = self._memory.get_context_for_prompt(step.target)
                    if bg_context:
                        prompt = f"{bg_context}\n\nUser: {step.target}"
                except Exception:
                    pass

                # Use LLM to generate a response
                if self._is_primary_available():
                    try:
                        return await self._primary_llm.generate(prompt)
                    except Exception as e:
                        logger.error("Primary LLM generation failed: %s", e)
                        self._mark_primary_failed()
                        
                if self._fallback_llm is not None:
                    logger.info("Attempting fallback LLM for generation...")
                    try:
                        return await self._fallback_llm.generate(prompt)
                    except Exception as fe:
                        logger.error("Fallback LLM generation failed: %s", fe)
                        return f"Generation failed (primary & fallback): {e if 'e' in locals() else ''} | {fe}"
                        
                return f"I received your request: '{prompt}'. Cloud reasoning is needed but not yet configured."

            elif action == "verify":
                return "Verification step"

            else:
                # Dynamic execution via ToolRegistry
                if step.target and step.value:
                    return await self._tool_registry.execute(action, target=step.target, value=step.value)
                elif step.target:
                    return await self._tool_registry.execute(action, target=step.target)
                elif step.value:
                    return await self._tool_registry.execute(action, value=step.value)
                else:
                    return await self._tool_registry.execute(action)

        except Exception as e:
            logger.error("Step execution failed: %s", e)
            await self._event_bus.publish(
                Event(
                    type=EventType.TOOL_FAILED,
                    data={"action": action, "error": str(e)},
                )
            )
            return f"Failed: {e}"

    async def _execute_respond_stream(self, step: PlanStep):
        """Execute a respond step by streaming from the LLM."""
        action = step.action
        await self._event_bus.publish(
            Event(type=EventType.TOOL_EXECUTING, data={"action": action, "target": step.target})
        )
        try:
            prompt = step.target
            
            # Step 4: Intent override
            import re
            READ_ALOUD = re.compile(r"\b(read (it |this )?(out|aloud)?|tell me everything|explain in detail)\b", re.I)
            override_msg = ""
            if READ_ALOUD.search(step.target):
                override_msg = "\nUser wants full speech: put everything in <speak>."
                
            # Step 1: System prompt update
            instruction = f"""INSTRUCTION: You are a voice assistant.
- Start every reply with <speak>...</speak> containing what should be spoken aloud.
- Short answers (facts, confirmations, chit-chat): put the full answer inside <speak>.
- Long content (code, lists, tables, steps): <speak> = 1-2 sentence summary ending with "details are on your screen". Put the full content AFTER the tag.
- Never put code, URLs, or markdown inside <speak>.
- Never repeat or paraphrase the user's question inside <speak>. It must contain the answer.

Examples:
User: What's 3.5 times 2?
Assistant: <speak>3.5 times 2 is 7.</speak>

User: Write a Python function to sort a list.
Assistant: <speak>Here's a sort function, the code is on your screen.</speak>
```python
def sort_list(l):
    return sorted(l)
```
{override_msg}"""
            
            try:
                bg_context = self._memory.get_context_for_prompt(step.target)
                if bg_context:
                    prompt = f"{instruction}\n\n{bg_context}\n\nUser: {step.target}"
                    logger.info("MEMORY INJECT: Injected %d chars of context into prompt", len(bg_context))
                else:
                    prompt = f"{instruction}\n\nUser: {step.target}"
                    logger.info("MEMORY INJECT: No background context available")
            except Exception as mem_err:
                prompt = f"{instruction}\n\nUser: {step.target}"
                logger.warning("MEMORY INJECT failed: %s", mem_err)

            if self._is_primary_available():
                try:
                    async for chunk in self._primary_llm.generate_stream(prompt):
                        yield chunk
                    return
                except Exception as e:
                    logger.error("Primary LLM generation stream failed: %s", e)
                    self._mark_primary_failed()
                    
            if self._fallback_llm is not None:
                logger.info("Attempting fallback LLM for generation stream...")
                try:
                    async for chunk in self._fallback_llm.generate_stream(prompt):
                        yield chunk
                    return
                except Exception as fe:
                    logger.error("Fallback LLM generation stream failed: %s", fe)
                    yield f"Generation failed (primary & fallback): {e if 'e' in locals() else ''} | {fe}"
                    return
            yield "Generation stream failed: No available models."
            return
        except Exception as e:
            logger.error("Step execution failed: %s", e)
            await self._event_bus.publish(
                Event(type=EventType.TOOL_FAILED, data={"action": action, "error": str(e)})
            )
            yield f"Failed: {e}"

    async def _handle_with_model(
        self, task: TaskState, start_time: float, route: RouteDecision
    ) -> str:
        """Handle a task that needs model reasoning."""
        intent = task.intent or await self._classify_intent(task)
        task.intent = intent

        context = self._context_engine.assemble(task)
        plan = await self._create_plan(task, route, context)
        task.plan = plan

        result = await self._execute_plan(task, plan)
        task.result = result
        task.update_status(TaskStatus.COMPLETED)

        await self._record_audit(task, start_time, success=True)
        self._memory.record_turn(task.raw_input, task.result, task.id, success=True)
        return result

    def _get_screen_description(self) -> str:
        """Get screen description via accessibility tree (cheapest source)."""
        return self._accessibility.describe_screen()

    async def _record_audit(
        self, task: TaskState, start_time: float, success: bool
    ) -> None:
        """Record a complete audit trace for the task."""
        latency_ms = (time.monotonic() - start_time) * 1000

        record = AuditRecord(
            task_id=task.id,
            raw_input=task.raw_input,
            intent_category=(
                task.intent.intent_category if task.intent else IntentCategory.UNKNOWN
            ),
            route_decision=(
                task.plan.source if task.plan else RouteDecision.DETERMINISTIC
            ),
            plan_steps=len(task.plan.steps) if task.plan else 0,
            tool_calls=[
                obs.expected_postcondition for obs in task.observations
            ],
            observations_count=len(task.observations),
            success=success,
            result_summary=task.result[:200] if task.result else "",
            error=task.error,
            latency_ms=latency_ms,
        )

        try:
            self._audit_log.record(record)
        except Exception as e:
            logger.error("Failed to record audit: %s", e)



    def _get_help_text(self) -> str:
        """Help text for the text interface."""
        return (
            "NewGen — Phase 0 Commands:\n"
            "  open <app>              Launch an application (e.g., 'open Chrome')\n"
            "  what's on my screen     Describe current screen content\n"
            "  status                  Show system status\n"
            "  help                    Show this help\n"
            "  quit / exit             Shut down NewGen\n"
            "\n"
            "Any other input will be classified and routed to the appropriate handler."
        )

    def _get_status_text(self) -> str:
        """System status text."""
        parts = [
            "NewGen Status:",
            f"  Accessibility API: {'available' if self._accessibility.is_available else 'unavailable'}",
            f"  OCR (Tesseract):   {'available' if self._ocr.is_available else 'unavailable'}",
            f"  Primary LLM:       {self._primary_llm.get_name() if self._primary_llm else 'not configured'}",
            f"  Fallback LLM:      {self._fallback_llm.get_name() if self._fallback_llm else 'not configured'}",
            f"  Vision Provider:   {self._vision_provider.get_name() if self._vision_provider else 'not configured'}",
            f"  Online:            {'yes' if self._router.is_online else 'no (offline mode)'}",
            f"  Tasks in memory:   {self._memory.working.task_count}",
        ]
        return "\n".join(parts)

    def configure_providers(
        self,
        llm_provider: Any = None,
        fallback_llm: Any = None,
        vision_provider: Any = None,
    ) -> None:
        """Configure AI providers after initialization.

        Args:
            llm_provider: Primary LLMProvider implementation (e.g., Cloud).
            fallback_llm: Fallback LLMProvider implementation (e.g., Local).
            vision_provider: VisionProvider implementation.
        """
        if llm_provider is not None:
            self._primary_llm = llm_provider
            logger.info("Primary LLM provider configured: %s", llm_provider.get_name())
        if fallback_llm is not None:
            self._fallback_llm = fallback_llm
            logger.info("Fallback LLM provider configured: %s", fallback_llm.get_name())
        if vision_provider is not None:
            self._vision_provider = vision_provider
            logger.info("Vision provider configured: %s", vision_provider.get_name())
