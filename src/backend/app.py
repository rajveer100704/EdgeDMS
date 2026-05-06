"""
FastAPI backend for the DMS analytics platform.

Provides:
    1. WebSocket /ws — Real-time event streaming to dashboard.
    2. POST /events — Ingest DMS events from the pipeline.
    3. GET /events — Query historical events.
    4. GET /analytics — Aggregated risk metrics.
    5. GET /session — Current session summary.
    6. POST /genai/summary — Generate AI behavioral summary.

Design:
    - In-memory event store for V1 (swap for SQLite/Postgres later).
    - WebSocket broadcast to all connected dashboard clients.
    - CORS enabled for local dashboard development.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from typing import Any, Dict, List, Optional, Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ── Pydantic Models ────────────────────────────────────────────────


class DMSEvent(BaseModel):
    """A single DMS event from the pipeline."""

    timestamp: float
    status: str = "ok"
    faces_detected: int = 0
    has_driver: bool = False
    eye_state: Optional[Dict[str, Any]] = None
    phone_detected: bool = False
    driver_state: Optional[Dict[str, Any]] = None
    risk_score: float = 0.0
    risk_level: str = "NONE"
    alerts: List[Dict[str, Any]] = Field(default_factory=list)
    latency_ms: float = 0.0


class SessionSummary(BaseModel):
    """Session-level analytics."""

    session_id: str = ""
    duration_sec: float = 0.0
    total_events: int = 0
    total_alerts: int = 0
    avg_risk_score: float = 0.0
    peak_risk_score: float = 0.0
    avg_perclos: float = 0.0
    microsleeps: int = 0
    phone_events: int = 0
    distraction_events: int = 0
    risk_distribution: Dict[str, int] = Field(default_factory=dict)


class GenAIRequest(BaseModel):
    """Request for GenAI behavioral summary."""

    session_data: Optional[Dict[str, Any]] = None
    recent_events: int = 50


class GenAIResponse(BaseModel):
    """AI-generated behavioral analysis."""

    summary: str
    risk_assessment: str
    recommendations: List[str]
    generated_at: float


# ── WebSocket Manager ──────────────────────────────────────────────


class ConnectionManager:
    """Manages WebSocket connections for real-time broadcast."""

    def __init__(self):
        self.active: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.add(ws)
        logger.info(f"[WS] Client connected. Total: {len(self.active)}")

    def disconnect(self, ws: WebSocket):
        self.active.discard(ws)
        logger.info(f"[WS] Client disconnected. Total: {len(self.active)}")

    async def broadcast(self, data: dict):
        """Send data to all connected clients."""
        if not self.active:
            return

        dead = set()
        payload = json.dumps(data)

        for ws in self.active:
            try:
                await ws.send_text(payload)
            except Exception:
                dead.add(ws)

        self.active -= dead


# ── Event Store ────────────────────────────────────────────────────


class EventStore:
    """In-memory event store with rolling window.

    Keeps the last N events for analytics. In production,
    swap this for SQLite or a proper time-series DB.
    """

    def __init__(self, max_events: int = 5000):
        self._events: deque = deque(maxlen=max_events)
        self._alerts: deque = deque(maxlen=1000)
        self._session_start = time.time()

    def add_event(self, event: DMSEvent):
        self._events.append(event)
        for alert in event.alerts:
            self._alerts.append(alert)

    def get_events(
        self,
        limit: int = 100,
        event_type: Optional[str] = None,
    ) -> List[dict]:
        events = list(self._events)
        if event_type:
            events = [
                e for e in events
                if e.risk_level == event_type
            ]
        return [e.model_dump() for e in events[-limit:]]

    def get_alerts(self, limit: int = 50) -> List[dict]:
        return list(self._alerts)[-limit:]

    def get_session_summary(self) -> SessionSummary:
        events = list(self._events)
        if not events:
            return SessionSummary()

        risk_scores = [e.risk_score for e in events]
        perclos_vals = [
            e.driver_state.get("perclos", 0)
            for e in events
            if e.driver_state
        ]

        risk_dist: Dict[str, int] = {}
        for e in events:
            risk_dist[e.risk_level] = risk_dist.get(e.risk_level, 0) + 1

        latest_state = None
        for e in reversed(events):
            if e.driver_state:
                latest_state = e.driver_state
                break

        return SessionSummary(
            session_id=latest_state.get("session_id", "") if latest_state else "",
            duration_sec=round(time.time() - self._session_start, 1),
            total_events=len(events),
            total_alerts=len(list(self._alerts)),
            avg_risk_score=round(sum(risk_scores) / len(risk_scores), 2) if risk_scores else 0,
            peak_risk_score=round(max(risk_scores), 2) if risk_scores else 0,
            avg_perclos=round(sum(perclos_vals) / len(perclos_vals), 4) if perclos_vals else 0,
            microsleeps=latest_state.get("microsleep_count", 0) if latest_state else 0,
            phone_events=latest_state.get("phone_event_count", 0) if latest_state else 0,
            risk_distribution=risk_dist,
        )


# ── Application ────────────────────────────────────────────────────


def create_app(
    genai_provider=None,
) -> FastAPI:
    """Create the FastAPI application.

    Args:
        genai_provider: Optional SummaryGenerator for GenAI endpoint.
    """
    app = FastAPI(
        title="DMS Analytics API",
        description="Real-time Driver Monitoring System analytics backend",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    ws_manager = ConnectionManager()
    event_store = EventStore()

    # Store references on app for external access
    app.state.ws_manager = ws_manager
    app.state.event_store = event_store
    app.state.genai_provider = genai_provider

    # ── WebSocket ──────────────────────────────────────────────────

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await ws_manager.connect(ws)
        try:
            while True:
                # Keep connection alive; receive pings
                data = await ws.receive_text()
                if data == "ping":
                    await ws.send_text("pong")
        except WebSocketDisconnect:
            ws_manager.disconnect(ws)

    # ── Event Ingestion ────────────────────────────────────────────

    @app.post("/events", status_code=201)
    async def ingest_event(event: DMSEvent):
        """Ingest a DMS event from the pipeline."""
        event_store.add_event(event)
        await ws_manager.broadcast(event.model_dump())
        return {"status": "accepted"}

    # ── Event Query ────────────────────────────────────────────────

    @app.get("/events")
    async def get_events(limit: int = 100, risk_level: Optional[str] = None):
        """Query historical events."""
        return event_store.get_events(limit=limit, event_type=risk_level)

    @app.get("/alerts")
    async def get_alerts(limit: int = 50):
        """Get recent alerts."""
        return event_store.get_alerts(limit=limit)

    # ── Analytics ──────────────────────────────────────────────────

    @app.get("/analytics/session", response_model=SessionSummary)
    async def get_session_analytics():
        """Get session-level analytics summary."""
        return event_store.get_session_summary()

    # ── GenAI ──────────────────────────────────────────────────────

    @app.post("/genai/summary", response_model=GenAIResponse)
    async def generate_summary(request: GenAIRequest):
        """Generate AI behavioral analysis from session data."""
        provider = app.state.genai_provider

        if provider is None:
            return GenAIResponse(
                summary="GenAI provider not configured.",
                risk_assessment="N/A",
                recommendations=["Configure a GenAI provider."],
                generated_at=time.time(),
            )

        session = request.session_data or event_store.get_session_summary().model_dump()
        recent = event_store.get_events(limit=request.recent_events)

        result = await provider.generate_summary(session, recent)
        return result

    # ── Health ─────────────────────────────────────────────────────

    @app.get("/health")
    async def health_check():
        return {
            "status": "healthy",
            "uptime_sec": round(time.time() - event_store._session_start, 1),
            "total_events": len(event_store._events),
            "ws_connections": len(ws_manager.active),
        }

    return app
