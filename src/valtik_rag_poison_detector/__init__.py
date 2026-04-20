"""valtik-rag-poison-detector.

Read-only scanner for production vector databases. Detects poisoned
documents, prompt-injection payloads, invisible Unicode attacks, and
AgentPoison-style backdoor triggers.

Copyright (c) 2026 Valtik Studios LLC. MIT License.
"""

__version__ = "0.1.0"
__user_agent__ = f"valtik-rag-poison-detector/{__version__}"

from .report import Finding, Report, Severity

__all__ = ["Finding", "Report", "Severity", "__version__", "__user_agent__"]
