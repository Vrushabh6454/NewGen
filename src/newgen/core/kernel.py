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

        # Perception
        self._accessibility = accessibility or AccessibilityPerception()
        self._ocr = ocr or OCRPerception()

        # Execution
        self._screen_executor = screen_executor or ScreenExecutor(
            accessibility=self._accessibility
        )

        # Context & Memory
        self._working_memory = working_memory or WorkingMemory()
        self._context_engine = context_engine or ContextEngine(
            working_memory=self._working_memory
        )

        # Audit
        self._audit_log = audit_log or AuditLog()

        # Providers (set via configure_providers)
        self._llm_provider = llm_provider
        self._vision_provider = vision_provider

        # Active tasks
        self._tasks: dict[str, TaskState] = {}

    def initialize(self) -> None:
        """Initialize all subsystems."""
        self._audit_log.initialize()
        logger.info("Agent Kernel initialized")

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
            self._working_memory.clear_temp(task.id)

    async def _execute_task(self, task: TaskState, start_time: float) -> str:
        """Execute the full kernel loop for a task.

        understand → context → route → plan → policy → execute → verify
        """
        # --- Step 1: Pre-classification routing (deterministic fast path) ---
        pre_route = self._router.route_raw(task.raw_input)

        if pre_route == RouteDecision.DETERMINISTIC:
            return await self._handle_deterministic(task, start_time)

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
        route = self._router.route(intent)

        if route == RouteDecision.DETERMINISTIC:
            return await self._handle_deterministic(task, start_time)

        # --- Step 5: Plan ---
        plan = await self._create_plan(task, route, context)
        task.plan = plan

        # --- Step 6: Execute plan steps ---
        result = await self._execute_plan(task, plan)
        task.result = result
        task.update_status(TaskStatus.COMPLETED)

        # --- Record audit & memory ---
        await self._record_audit(task, start_time, success=True)
        self._record_memory(task)

        await self._event_bus.publish(
            Event(
                type=EventType.TASK_COMPLETED,
                data={"task_id": task.id, "result": result},
            )
        )

        return result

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
            tool_desc = self._screen_executor.get_tool_descriptor("app.launch")
            if tool_desc:
                decision = self._policy_gate.check(tool_desc)
                if decision == PolicyDecision.BLOCK:
                    return f"Blocked: launching '{app_name}' is not allowed."
                if decision == PolicyDecision.CONFIRM:
                    return f"Confirmation required to launch '{app_name}'. (Auto-confirmed in Phase 0)"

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
                self._record_memory(task)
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

        # If we reach here on deterministic path, fall through to local model
        return await self._handle_with_model(task, start_time, RouteDecision.LOCAL)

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
            self._record_memory(task)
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
                self._record_memory(task)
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
                self._record_memory(task)
                return task.result
            except Exception as e:
                logger.error("Cloud vision failed: %s", e)

        # 4. All perception failed
        task.result = "I couldn't read your screen. The accessibility tree and OCR were unavailable, and cloud vision could not be reached."
        task.update_status(TaskStatus.FAILED)
        await self._record_audit(task, start_time, success=False)
        return task.result

    async def _classify_intent(self, task: TaskState) -> Intent:
        """Classify intent using the local model (or fallback to heuristics).

        Target: < 300ms on the local fast path.
        """
        if self._llm_provider is not None:
            try:
                result = await self._llm_provider.classify(task.raw_input)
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
                logger.warning("LLM classification failed, using heuristic: %s", e)

        # Heuristic fallback when no LLM provider is configured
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
        Complex tasks get a multi-step plan from Gemini.
        """
        if route == RouteDecision.CLOUD and self._llm_provider is not None:
            # Use the cloud provider (or the primary LLM) for planning
            try:
                # Try the cloud-capable provider for planning
                plan_data = await self._llm_provider.plan(task.raw_input, context)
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
                logger.error("Cloud planning failed: %s", e)

        # Fallback: simple single-step plan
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
            tool_desc = self._screen_executor.get_tool_descriptor(step.action)
            if tool_desc:
                decision = self._policy_gate.check(tool_desc)
                if decision == PolicyDecision.BLOCK:
                    return f"Blocked: action '{step.action}' is not allowed (risk tier: CRITICAL)."
                if decision == PolicyDecision.CONFIRM:
                    logger.info("Action '%s' requires confirmation", step.action)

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
            if action == "app.launch":
                result = self._screen_executor.launch_app(step.target)
                return result.message

            elif action == "screen.click":
                result = self._screen_executor.click(step.target)
                return result.message

            elif action == "screen.type":
                result = self._screen_executor.type_text(step.value)
                return result.message

            elif action == "screen.scroll":
                result = self._screen_executor.scroll(step.target or "down")
                return result.message

            elif action == "respond":
                # Use LLM to generate a response
                if self._llm_provider is not None:
                    return await self._llm_provider.generate(step.target)
                return f"I received your request: '{step.target}'. Cloud reasoning is needed but not yet configured."

            elif action == "verify":
                return "Verification step"

            else:
                return f"Unknown action: {action}"

        except Exception as e:
            logger.error("Step execution failed: %s", e)
            await self._event_bus.publish(
                Event(
                    type=EventType.TOOL_FAILED,
                    data={"action": action, "error": str(e)},
                )
            )
            return f"Failed: {e}"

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
        self._record_memory(task)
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

    def _record_memory(self, task: TaskState) -> None:
        """Record task summary in working memory."""
        summary = TaskSummary(
            task_id=task.id,
            raw_input=task.raw_input,
            result_summary=task.result[:100] if task.result else "",
            success=task.status == TaskStatus.COMPLETED,
        )
        self._working_memory.add_task_summary(summary)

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
            f"  LLM Provider:      {self._llm_provider.get_name() if self._llm_provider else 'not configured'}",
            f"  Vision Provider:   {self._vision_provider.get_name() if self._vision_provider else 'not configured'}",
            f"  Online:            {'yes' if self._router.is_online else 'no (offline mode)'}",
            f"  Tasks in memory:   {self._working_memory.task_count}",
        ]
        return "\n".join(parts)

    def configure_providers(
        self,
        llm_provider: Any = None,
        vision_provider: Any = None,
    ) -> None:
        """Configure AI providers after initialization.

        Args:
            llm_provider: LLMProvider implementation.
            vision_provider: VisionProvider implementation.
        """
        if llm_provider is not None:
            self._llm_provider = llm_provider
            logger.info("LLM provider configured: %s", llm_provider.get_name())
        if vision_provider is not None:
            self._vision_provider = vision_provider
            logger.info("Vision provider configured: %s", vision_provider.get_name())
