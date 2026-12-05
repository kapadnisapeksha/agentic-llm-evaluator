# Autonomous LLM Evaluation & Edge-Case Testing Agent

An automated Gen AI evaluation pipeline built with **Python**, **LangChain (LCEL)**, and **Pydantic** to audit LLM responses for safety guardrails, hallucination prevention, and policy compliance.

## Key Features
- **YAML-Driven Test Suites:** Decouples test scenarios and compliance rules from application logic.
- **LLM-as-a-Judge Architecture:** Uses a deterministic evaluator chain (`temperature=0`) to audit target model outputs.
- **Structured Reporting:** Leverages Pydantic `with_structured_output` to generate machine-readable JSON audit logs with pass/fail status, risk levels, and remediation suggestions.

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Set your API key: `set OPENAI_API_KEY=your_key` (Windows)
3. Run the pipeline: `python evaluator_agent.py`