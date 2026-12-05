"""Task Orchestrator for driving the Jev Execution Loop."""

from __future__ import annotations

import logging
from typing import AsyncGenerator

from newgen.task.task_state import TaskState, TaskStatus
from newgen.task.task_step import TaskStep, StepStatus
from newgen.task.task_graph import TaskGraph
from newgen.task.dependency_resolver import DependencyResolver

logger = logging.getLogger(__name__)


class TaskOrchestrator:
    """Drives the execution loop over a TaskGraph."""

    def __init__(self, execute_callback, decision_fabric=None) -> None:
        """Initialize the orchestrator.
        
        Args:
            execute_callback: Async callable (step) -> (result_string)
            decision_fabric: DecisionFabric instance to make orchestration decisions
        """
        self._execute = execute_callback
        self._decision_fabric = decision_fabric

    async def tick(self, state: TaskState, graph: TaskGraph) -> AsyncGenerator[str, None]:
        """Run the core orchestration loop."""
        
        # We need DecisionRequest to call the fabric
        from newgen.decision.decision_request import DecisionRequest
        
        if state.status == TaskStatus.CREATED:
            state.update_status(TaskStatus.READY)
            
        while state.status not in (TaskStatus.COMPLETED, TaskStatus.FAILED):
            
            # 1. Get ready steps
            ready_steps = DependencyResolver.get_ready_steps(graph)
            
            if not ready_steps:
                if graph.is_all_complete():
                    if self._decision_fabric:
                        logger.info("All steps complete. Asking Jev if task goal was met.")
                        
                        # Collect results of all steps
                        step_results = {s.step_id: s.execution_result for s in graph.steps.values()}
                        
                        req = DecisionRequest(
                            task_state=state,
                            question="Are all steps complete and the overall user goal met successfully?",
                            context={"step_results": step_results, "ready_steps": ["yes", "no"]}
                        )
                        completion_decision = await self._decision_fabric.decide(req)
                        
                        if completion_decision:
                            decision_lower = completion_decision.decision.lower()
                            if decision_lower == "no":
                                logger.warning(f"Jev decided task goal is not met (Reason: {completion_decision.reason}). Moving to REPLANNING.")
                                state.update_status(TaskStatus.REPLANNING)
                                
                                summary = "Task execution failed. Step results:\n"
                                for step in graph.steps.values():
                                    if step.execution_result:
                                        summary += f"[{step.type}]: {str(step.execution_result).strip()[:200]}\n"
                                        
                                yield f"[REPLAN_REQUIRED] Reason: {completion_decision.reason}\n{summary}"
                                break
                            elif decision_lower == "fail":
                                logger.error(f"Goal evaluation escalated to FAIL (Reason: {completion_decision.reason}).")
                                state.update_status(TaskStatus.FAILED)
                                
                                summary_res = ""
                                final_steps = list(graph.steps.values())
                                if final_steps:
                                    last_useful = [s for s in final_steps if s.execution_result and s.type != "respond"]
                                    if last_useful:
                                        outputs = []
                                        for step in last_useful:
                                            res_str = str(step.execution_result).strip()
                                            if res_str:
                                                if len(res_str) > 300:
                                                    res_str = res_str[:297] + "..."
                                                outputs.append(f"[{step.type}]: {res_str}")
                                        summary_res = "\n".join(outputs)
                                        if len(summary_res) > 1000:
                                            summary_res = summary_res[:997] + "..."
                                            
                                if summary_res:
                                    yield f"<speak>Task failed: {completion_decision.reason}</speak>\n\nHere is what I found during execution:\n{summary_res}"
                                else:
                                    yield f"Task failed: {completion_decision.reason}"
                                break
                            
                    logger.info("Task fully complete and verified.")
                    state.update_status(TaskStatus.COMPLETED)
                    
                    # If we never yielded any text (no respond step), yield the final useful outputs
                    # so the user isn't just left with a blank "Done" toast.
                    final_steps = list(graph.steps.values())
                    if final_steps:
                        last_useful = [s for s in final_steps if s.execution_result and s.type != "respond"]
                        if last_useful:
                            outputs = []
                            for step in last_useful:
                                res_str = str(step.execution_result).strip()
                                if res_str:
                                    if len(res_str) > 300:
                                        res_str = res_str[:297] + "..."
                                    outputs.append(f"[{step.type}]: {res_str}")
                            
                            summary_res = "\n".join(outputs)
                            if len(summary_res) > 1000:
                                summary_res = summary_res[:997] + "..."
                            yield f"\nTask complete. Execution summary:\n{summary_res}"
                    break
                elif graph.get_failed_steps():
                    logger.warning("Graph contains failed steps and no more steps are ready.")
                    state.update_status(TaskStatus.FAILED)
                    break
                else:
                    logger.error("Deadlock: Graph has pending steps but none are ready!")
                    state.update_status(TaskStatus.FAILED)
                    break
                    
            # 2. Check for missing information using QuestionManager
            from newgen.question.question_manager import QuestionManager
            q_manager = QuestionManager(self._decision_fabric)
            
            # For simplicity, we check the first ready step
            missing_info_question = q_manager.check_missing_information(state, ready_steps[0])
            
            if missing_info_question:
                logger.info("Missing information detected: %s", missing_info_question)
                state.update_status(TaskStatus.WAITING_FOR_USER)
                yield f"[QUESTION] {missing_info_question}"
                return
                
            # 3. Select next step using Decision Fabric if available
            current_step = None
            if self._decision_fabric and len(ready_steps) > 1:
                # Ask Jev/Fabric which step to run next
                req = DecisionRequest(
                    task_state=state,
                    question="Which of the ready steps should be executed next?",
                    context={"ready_steps": [s.step_id for s in ready_steps]}
                )
                result = await self._decision_fabric.decide(req)
                if result and result.decision in [s.step_id for s in ready_steps]:
                    current_step = next(s for s in ready_steps if s.step_id == result.decision)
                    logger.info("Jev picked next step: %s", current_step.step_id)
            
            # Fallback or simplified selection
            if not current_step:
                current_step = ready_steps[0]
                
            current_step.update_status(StepStatus.EXECUTING)
            state.current_step_id = current_step.step_id
            state.update_status(TaskStatus.EXECUTING)
            
            logger.info("Orchestrator executing step: %s (Type: %s)", current_step.step_id, current_step.type)
            
            # 3. Execute
            try:
                # In Phase 4, we directly execute. Later this will invoke DecisionFabric.
                if current_step.type == "respond":
                    # If it's a generator, yield from it
                    async for chunk in self._execute(current_step):
                        yield chunk
                    current_step.execution_result = "Responded"
                else:
                    result = await self._execute(current_step)
                    current_step.execution_result = result
                
                # 4. Update status
                current_step.update_status(StepStatus.COMPLETED)
            except Exception as e:
                logger.error("Step execution failed: %s", e)
                
                # Use RecoveryManager to decide how to handle the failure
                from newgen.recovery.recovery_manager import RecoveryManager
                recovery_manager = RecoveryManager(self._decision_fabric)
                await recovery_manager.handle_step_failure(state, graph, current_step, str(e))
                
                if state.status == TaskStatus.FAILED:
                    break
                elif state.status == TaskStatus.REPLANNING:
                    # Return control to kernel to replan
                    yield "[REPLAN_REQUIRED]"
                    break
                
                # If it's READY, the loop will just continue and pick it up again
        if state.status == TaskStatus.COMPLETED:
            yield "\nTask fully completed."
