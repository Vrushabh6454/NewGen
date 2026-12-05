# Memory Graph Visualization

```mermaid
graph LR
    src__newgen____init___py["__init__.py"]
    src__newgen__config____init___py["__init__.py"]
    src__newgen__config__settings_py["settings.py"]
    src__newgen__core____init___py["__init__.py"]
    src__newgen__core__context_engine_py["context_engine.py"]
    src__newgen__core__contracts_py["contracts.py"]
    src__newgen__core__kernel_py["kernel.py"]
    src__newgen__core__router_py["router.py"]
    src__newgen__core__verifier_py["verifier.py"]
    src__newgen__events____init___py["__init__.py"]
    src__newgen__events__event_bus_py["event_bus.py"]
    src__newgen__executor____init___py["__init__.py"]
    src__newgen__executor__screen_actions_py["screen_actions.py"]
    src__newgen__experience____init___py["__init__.py"]
    src__newgen__experience__text_interface_py["text_interface.py"]
    src__newgen__governance____init___py["__init__.py"]
    src__newgen__governance__cost_budget_py["cost_budget.py"]
    src__newgen__main_py["main.py"]
    src__newgen__memory____init___py["__init__.py"]
    src__newgen__memory__working_py["working.py"]
    src__newgen__perception____init___py["__init__.py"]
    src__newgen__perception__accessibility_py["accessibility.py"]
    src__newgen__perception__frame_buffer_py["frame_buffer.py"]
    src__newgen__perception__ocr_py["ocr.py"]
    src__newgen__perception__vision_gateway_py["vision_gateway.py"]
    src__newgen__providers____init___py["__init__.py"]
    src__newgen__providers__gemini____init___py["__init__.py"]
    src__newgen__providers__gemini__llm_py["llm.py"]
    src__newgen__providers__gemini__vision_py["vision.py"]
    src__newgen__providers__interfaces_py["interfaces.py"]
    src__newgen__providers__local____init___py["__init__.py"]
    src__newgen__providers__local__llm_py["llm.py"]
    src__newgen__security____init___py["__init__.py"]
    src__newgen__security__audit_log_py["audit_log.py"]
    src__newgen__security__policy_gate_py["policy_gate.py"]
    src__newgen__security__risk_tiers_py["risk_tiers.py"]
    tests____init___py["__init__.py"]
    tests__test_contracts_py["test_contracts.py"]
    tests__test_kernel_py["test_kernel.py"]
    tests__test_policy_gate_py["test_policy_gate.py"]
    tests__test_router_py["test_router.py"]
    tests__test_verifier_py["test_verifier.py"]
    download_voice_py["download_voice.py"]
    test_audio_thread_py["test_audio_thread.py"]
    test_gemini_key_py["test_gemini_key.py"]
    test_tts_py["test_tts.py"]
    src__newgen__core__tool_registry_py["tool_registry.py"]
    src__newgen__decision__decision_cache_provider_py["decision_cache_provider.py"]
    src__newgen__decision__decision_fabric_py["decision_fabric.py"]
    src__newgen__decision__decision_provider_py["decision_provider.py"]
    src__newgen__decision__decision_request_py["decision_request.py"]
    src__newgen__decision__decision_result_py["decision_result.py"]
    src__newgen__decision__jev_decision_provider_py["jev_decision_provider.py"]
    src__newgen__decision____init___py["__init__.py"]
    src__newgen__executor__browser_actions_py["browser_actions.py"]
    src__newgen__executor__file_actions_py["file_actions.py"]
    src__newgen__executor__terminal_actions_py["terminal_actions.py"]
    src__newgen__experience__audio_manager_py["audio_manager.py"]
    src__newgen__experience__desktop__app_py["app.py"]
    src__newgen__experience__desktop__bridge_py["bridge.py"]
    src__newgen__experience__desktop__dialogs_py["dialogs.py"]
    src__newgen__experience__desktop__hotkey_py["hotkey.py"]
    src__newgen__experience__desktop__overlay_py["overlay.py"]
    src__newgen__experience__desktop__tray_py["tray.py"]
    src__newgen__experience__desktop__ui_state_py["ui_state.py"]
    src__newgen__experience__desktop____init___py["__init__.py"]
    src__newgen__memory__conversation_store_py["conversation_store.py"]
    src__newgen__memory__fact_extractor_py["fact_extractor.py"]
    src__newgen__memory__fact_memory_py["fact_memory.py"]
    src__newgen__memory__memory_manager_py["memory_manager.py"]
    src__newgen__perception__dom_py["dom.py"]
    src__newgen__providers__local__stt_py["stt.py"]
    src__newgen__providers__local__tts_py["tts.py"]
    src__newgen__question__question_manager_py["question_manager.py"]
    src__newgen__recovery__recovery_manager_py["recovery_manager.py"]
    src__newgen__task__dependency_resolver_py["dependency_resolver.py"]
    src__newgen__task__task_graph_py["task_graph.py"]
    src__newgen__task__task_orchestrator_py["task_orchestrator.py"]
    src__newgen__task__task_state_py["task_state.py"]
    src__newgen__task__task_step_py["task_step.py"]
    src__newgen__task____init___py["__init__.py"]
    src__newgen__main_py -- "imports" --> src__newgen__experience__text_interface_py
    src__newgen__core__context_engine_py -- "imports" --> src__newgen__core__contracts_py
    src__newgen__core__kernel_py -- "imports" --> src__newgen__core__contracts_py
    src__newgen__core__kernel_py -- "imports" --> src__newgen__core__context_engine_py
    src__newgen__core__kernel_py -- "imports" --> src__newgen__core__router_py
    src__newgen__core__kernel_py -- "imports" --> src__newgen__core__verifier_py
    src__newgen__core__kernel_py -- "imports" --> src__newgen__events__event_bus_py
    src__newgen__core__kernel_py -- "imports" --> src__newgen__executor__screen_actions_py
    src__newgen__core__kernel_py -- "imports" --> src__newgen__memory__working_py
    src__newgen__core__kernel_py -- "imports" --> src__newgen__perception__accessibility_py
    src__newgen__core__kernel_py -- "imports" --> src__newgen__perception__ocr_py
    src__newgen__core__kernel_py -- "imports" --> src__newgen__security__audit_log_py
    src__newgen__core__kernel_py -- "imports" --> src__newgen__security__policy_gate_py
    src__newgen__core__router_py -- "imports" --> src__newgen__core__contracts_py
    src__newgen__core__verifier_py -- "imports" --> src__newgen__core__contracts_py
    src__newgen__executor__screen_actions_py -- "imports" --> src__newgen__core__contracts_py
    src__newgen__executor__screen_actions_py -- "imports" --> src__newgen__perception__accessibility_py
    src__newgen__experience__text_interface_py -- "imports" --> src__newgen__core__kernel_py
    src__newgen__experience__text_interface_py -- "imports" --> src__newgen__config__settings_py
    src__newgen__experience__text_interface_py -- "imports" --> src__newgen__providers__gemini__llm_py
    src__newgen__experience__text_interface_py -- "imports" --> src__newgen__providers__gemini__vision_py
    src__newgen__experience__text_interface_py -- "imports" --> src__newgen__providers__local__llm_py
    src__newgen__perception__vision_gateway_py -- "imports" --> src__newgen__core__contracts_py
    src__newgen__perception__vision_gateway_py -- "imports" --> src__newgen__perception__frame_buffer_py
    src__newgen__perception__vision_gateway_py -- "imports" --> src__newgen__providers__interfaces_py
    src__newgen__providers__gemini__llm_py -- "imports" --> src__newgen__providers__interfaces_py
    src__newgen__providers__gemini__vision_py -- "imports" --> src__newgen__providers__interfaces_py
    src__newgen__providers__local__llm_py -- "imports" --> src__newgen__providers__interfaces_py
    src__newgen__security__audit_log_py -- "imports" --> src__newgen__core__contracts_py
    src__newgen__security__policy_gate_py -- "imports" --> src__newgen__core__contracts_py
    src__newgen__security__policy_gate_py -- "imports" --> src__newgen__security__risk_tiers_py
    src__newgen__security__risk_tiers_py -- "imports" --> src__newgen__core__contracts_py
```
