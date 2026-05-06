"""
Abstract summary generator interface.

Follows the same pluggable pattern as InferenceBackend:
    - GeminiProvider for cloud API (V1)
    - LocalLLMProvider for offline (future)
    - System works if GenAI is completely disabled

The summarizer transforms structured session data into
natural language behavioral analysis. This is the "Lytx Edge"
feature that demonstrates GenAI integration.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List


class SummaryGenerator(ABC):
    """Abstract interface for behavioral summary generation."""

    @abstractmethod
    async def generate_summary(
        self,
        session_data: Dict[str, Any],
        recent_events: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Generate a natural language behavioral summary.

        Args:
            session_data: Session-level metrics (PERCLOS, microsleeps, etc.)
            recent_events: Recent pipeline events for context.

        Returns:
            Dict with: summary, risk_assessment, recommendations, generated_at
        """
        ...
