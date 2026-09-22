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
