"""
Gemini API provider for behavioral summary generation.

Uses Google's Gemini API to transform structured DMS session data
into natural language driver coaching summaries.

Example output:
    "During this 45-minute session, the driver exhibited signs of
    moderate fatigue with a PERCLOS of 0.38. Two microsleep events
    were detected at minutes 12 and 31. Phone usage was observed
    3 times, totaling approximately 8 seconds."

Why Gemini API:
    - Low-token, deterministic-ish task (structured → NL).
    - No local GPU needed (critical for CPU-first strategy).
    - Fast iteration for demo-ready output.
    - Easily swappable via SummaryGenerator interface.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from .base import SummaryGenerator

logger = logging.getLogger(__name__)

# System prompt for driver coaching persona
SYSTEM_PROMPT = """You are a Driver Safety Analyst AI. Your role is to analyze 
driving session data from a Driver Monitoring System (DMS) and produce clear, 
actionable safety reports.

Given structured data about a driving session including:
- PERCLOS (percentage of eye closure over time)
- Microsleep events (eyes closed > 1.5 seconds)
- Phone usage events
- Distraction events (eyes off road)
- Risk scores and alert history

Produce a professional safety analysis with:
1. A concise summary of driver behavior (2-3 sentences)
2. A risk assessment (LOW / MODERATE / HIGH / CRITICAL)
3. 2-4 specific, actionable recommendations

Keep your tone professional but direct. Be specific with numbers.
Do NOT be overly dramatic or alarmist for low-risk sessions."""


class GeminiProvider(SummaryGenerator):
    """Google Gemini API-based summary generator.

    Usage:
        provider = GeminiProvider(api_key="your-key")
        result = await provider.generate_summary(session_data, events)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-2.0-flash",
    ):
        self.api_key = api_key
        self.model = model
        self._client = None

    def _ensure_client(self):
        """Lazy-init the Gemini client."""
        if self._client is not None:
            return

        if not self.api_key:
            raise ValueError(
                "Gemini API key required. Set GEMINI_API_KEY env var "
                "or pass api_key to GeminiProvider."
            )

        try:
            import google.generativeai as genai

            genai.configure(api_key=self.api_key)
            self._client = genai.GenerativeModel(
                self.model,
                system_instruction=SYSTEM_PROMPT,
            )
            logger.info(f"[Gemini] Client initialized (model={self.model})")
        except ImportError:
            raise ImportError(
                "google-generativeai is required. "
                "Install with: pip install google-generativeai"
            )

    async def generate_summary(
        self,
        session_data: Dict[str, Any],
        recent_events: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Generate behavioral summary using Gemini API."""
        try:
            self._ensure_client()

            # Build structured prompt
            prompt = self._build_prompt(session_data, recent_events)

            # Call Gemini (sync wrapper — Gemini SDK is sync)
            response = self._client.generate_content(prompt)
            text = response.text

            # Parse response into structured output
            return self._parse_response(text)

        except Exception as e:
            logger.error(f"[Gemini] Generation failed: {e}")
            return self._fallback_summary(session_data)

    def _build_prompt(
        self,
        session_data: Dict[str, Any],
        recent_events: List[Dict[str, Any]],
    ) -> str:
        """Build a structured prompt for Gemini."""
        # Extract key metrics
        duration = session_data.get("duration_sec", 0)
        perclos = session_data.get("avg_perclos", 0)
        microsleeps = session_data.get("microsleeps", 0)
        phone_events = session_data.get("phone_events", 0)
        total_alerts = session_data.get("total_alerts", 0)
        avg_risk = session_data.get("avg_risk_score", 0)
        peak_risk = session_data.get("peak_risk_score", 0)
        risk_dist = session_data.get("risk_distribution", {})

        # Count alert types from recent events
        alert_types: Dict[str, int] = {}
        for event in recent_events:
            for alert in event.get("alerts", []):
                atype = alert.get("alert_type", "UNKNOWN")
                alert_types[atype] = alert_types.get(atype, 0) + 1

        prompt = f"""Analyze this driving session data:

SESSION METRICS:
- Duration: {duration:.0f} seconds ({duration/60:.1f} minutes)
- Average PERCLOS: {perclos:.3f} (threshold: 0.40)
- Microsleep events: {microsleeps}
- Phone usage events: {phone_events}
- Total alerts fired: {total_alerts}
- Average risk score: {avg_risk:.2f} / 10
- Peak risk score: {peak_risk:.2f} / 10
- Risk distribution: {risk_dist}

ALERT BREAKDOWN:
{self._format_alert_types(alert_types)}

Provide your analysis in this exact format:
SUMMARY: [2-3 sentence behavioral summary]
RISK: [LOW/MODERATE/HIGH/CRITICAL]
RECOMMENDATIONS:
- [recommendation 1]
- [recommendation 2]
- [recommendation 3]"""

        return prompt

    @staticmethod
    def _format_alert_types(alert_types: Dict[str, int]) -> str:
        if not alert_types:
            return "- No alerts recorded"
        return "\n".join(f"- {k}: {v} occurrences" for k, v in alert_types.items())

    def _parse_response(self, text: str) -> Dict[str, Any]:
        """Parse Gemini's response into structured output."""
        summary = ""
        risk = "MODERATE"
        recommendations = []

        lines = text.strip().split("\n")
        current_section = None

        for line in lines:
            line = line.strip()
            if line.startswith("SUMMARY:"):
                current_section = "summary"
                summary = line[len("SUMMARY:"):].strip()
            elif line.startswith("RISK:"):
                current_section = "risk"
                risk = line[len("RISK:"):].strip()
            elif line.startswith("RECOMMENDATIONS:"):
                current_section = "recommendations"
            elif current_section == "summary" and line:
                summary += " " + line
            elif current_section == "recommendations" and line.startswith("-"):
                recommendations.append(line[1:].strip())

        return {
            "summary": summary or text[:500],
            "risk_assessment": risk,
            "recommendations": recommendations or ["Review session data for details."],
            "generated_at": time.time(),
        }

    @staticmethod
    def _fallback_summary(session_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a rule-based summary when API fails."""
        perclos = session_data.get("avg_perclos", 0)
        microsleeps = session_data.get("microsleeps", 0)
        phone = session_data.get("phone_events", 0)
        duration = session_data.get("duration_sec", 0)

        # Rule-based risk
        if microsleeps >= 3 or perclos > 0.45:
            risk = "HIGH"
        elif microsleeps >= 1 or perclos > 0.30 or phone >= 3:
            risk = "MODERATE"
        else:
            risk = "LOW"

        parts = []
        parts.append(
            f"During this {duration/60:.0f}-minute session"
        )

        if perclos > 0.30:
            parts.append(
                f"the driver showed signs of fatigue (PERCLOS: {perclos:.2f})"
            )
        else:
            parts.append("the driver maintained adequate alertness")

        if microsleeps > 0:
            parts.append(f"with {microsleeps} microsleep event(s) detected")

        if phone > 0:
            parts.append(f"and {phone} phone usage incident(s)")

        summary = ", ".join(parts) + "."

        recommendations = []
        if perclos > 0.30:
            recommendations.append("Consider taking a break to combat fatigue.")
        if microsleeps > 0:
            recommendations.append(
                "Microsleeps detected — pull over if safe to do so."
            )
        if phone > 0:
            recommendations.append("Avoid phone usage while driving.")
        if not recommendations:
            recommendations.append("Continue maintaining safe driving habits.")

        return {
            "summary": summary,
            "risk_assessment": risk,
            "recommendations": recommendations,
            "generated_at": time.time(),
        }
