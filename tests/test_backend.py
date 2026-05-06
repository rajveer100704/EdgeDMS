"""
Tests for Phase 3–4: Backend, GenAI, and EventBridge.
"""

import time
import pytest


# ── FastAPI Backend ────────────────────────────────────────

from src.backend.app import create_app, EventStore, DMSEvent, ConnectionManager


class TestEventStore:
    def test_add_and_retrieve(self):
        store = EventStore()
        event = DMSEvent(timestamp=time.time(), risk_level="LOW", risk_score=1.5)
        store.add_event(event)
        events = store.get_events(limit=10)
        assert len(events) == 1
        assert events[0]["risk_level"] == "LOW"

    def test_max_events_cap(self):
        store = EventStore(max_events=5)
        for i in range(10):
            store.add_event(
                DMSEvent(timestamp=float(i), risk_score=float(i))
            )
        events = store.get_events(limit=100)
        assert len(events) == 5

    def test_alert_extraction(self):
        store = EventStore()
        event = DMSEvent(
            timestamp=time.time(),
            alerts=[
                {"alert_type": "DROWSY", "severity": "WARNING", "message": "test"}
            ],
        )
        store.add_event(event)
        alerts = store.get_alerts()
        assert len(alerts) == 1
        assert alerts[0]["alert_type"] == "DROWSY"

    def test_session_summary(self):
        store = EventStore()
        for i in range(5):
            store.add_event(
                DMSEvent(
                    timestamp=float(i),
                    risk_score=float(i),
                    risk_level="MEDIUM" if i > 2 else "LOW",
                    driver_state={"perclos": 0.2 + i * 0.05, "session_id": "test"},
                )
            )
        summary = store.get_session_summary()
        assert summary.total_events == 5
        assert summary.avg_risk_score > 0
        assert summary.risk_distribution.get("MEDIUM", 0) == 2

    def test_filter_by_risk_level(self):
        store = EventStore()
        store.add_event(DMSEvent(timestamp=1.0, risk_level="LOW"))
        store.add_event(DMSEvent(timestamp=2.0, risk_level="HIGH"))
        store.add_event(DMSEvent(timestamp=3.0, risk_level="LOW"))

        high = store.get_events(event_type="HIGH")
        assert len(high) == 1
        assert high[0]["risk_level"] == "HIGH"


class TestConnectionManager:
    def test_init_empty(self):
        manager = ConnectionManager()
        assert len(manager.active) == 0


# ── FastAPI Endpoints ──────────────────────────────────────

from fastapi.testclient import TestClient


class TestFastAPIEndpoints:
    def setup_method(self):
        self.app = create_app()
        self.client = TestClient(self.app)

    def test_health_check(self):
        resp = self.client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert "uptime_sec" in data

    def test_ingest_event(self):
        event = {
            "timestamp": time.time(),
            "risk_level": "MEDIUM",
            "risk_score": 3.5,
        }
        resp = self.client.post("/events", json=event)
        assert resp.status_code == 201

    def test_get_events(self):
        # Ingest first
        self.client.post(
            "/events",
            json={"timestamp": time.time(), "risk_level": "LOW"},
        )
        resp = self.client.get("/events?limit=10")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) >= 1

    def test_get_alerts(self):
        resp = self.client.get("/alerts")
        assert resp.status_code == 200

    def test_session_analytics(self):
        resp = self.client.get("/analytics/session")
        assert resp.status_code == 200

    def test_genai_no_provider(self):
        """GenAI endpoint should return placeholder without provider."""
        resp = self.client.post(
            "/genai/summary",
            json={"recent_events": 10},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "summary" in data


# ── GenAI Summarizer ───────────────────────────────────────

from src.backend.summarizer.gemini_provider import GeminiProvider


class TestGeminiProvider:
    def test_fallback_summary_low_risk(self):
        """Fallback should generate a rule-based summary."""
        result = GeminiProvider._fallback_summary({
            "avg_perclos": 0.15,
            "microsleeps": 0,
            "phone_events": 0,
            "duration_sec": 1800,
        })
        assert result["risk_assessment"] == "LOW"
        assert "summary" in result
        assert len(result["recommendations"]) > 0

    def test_fallback_summary_high_risk(self):
        result = GeminiProvider._fallback_summary({
            "avg_perclos": 0.50,
            "microsleeps": 4,
            "phone_events": 2,
            "duration_sec": 2700,
        })
        assert result["risk_assessment"] == "HIGH"
        assert "fatigue" in result["summary"].lower()

    def test_fallback_summary_moderate(self):
        result = GeminiProvider._fallback_summary({
            "avg_perclos": 0.35,
            "microsleeps": 1,
            "phone_events": 1,
            "duration_sec": 900,
        })
        assert result["risk_assessment"] == "MODERATE"

    def test_prompt_building(self):
        provider = GeminiProvider(api_key="test")
        prompt = provider._build_prompt(
            {"duration_sec": 1800, "avg_perclos": 0.25, "microsleeps": 1},
            [{"alerts": [{"alert_type": "DROWSY"}]}],
        )
        assert "PERCLOS" in prompt
        assert "1800" in prompt or "30.0" in prompt


# ── DMSEvent Pydantic Model ───────────────────────────────

class TestDMSEvent:
    def test_minimal_event(self):
        event = DMSEvent(timestamp=time.time())
        assert event.status == "ok"
        assert event.risk_level == "NONE"

    def test_full_event(self):
        event = DMSEvent(
            timestamp=time.time(),
            status="ok",
            faces_detected=1,
            has_driver=True,
            risk_score=5.5,
            risk_level="HIGH",
            alerts=[{"alert_type": "DROWSY", "severity": "CRITICAL"}],
        )
        assert event.risk_score == 5.5
        assert len(event.alerts) == 1
