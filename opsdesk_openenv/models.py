from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Ticket:
    ticket_id: str
    category: str
    priority: str
    sla_minutes: int
    customer_tier: str
    summary: str
    required_tags: list[str]
    required_owner: str
    required_status: str
    dependencies: list[str] = field(default_factory=list)
    incident_related: bool = False
    sentiment: str = "neutral"
    resolved: bool = False
    last_public_note: str = ""
    tags_applied: list[str] = field(default_factory=list)
    owner: str = "unassigned"
    status: str = "new"


@dataclass(slots=True)
class OpsDeskAction:
    action_type: str
    ticket_id: str | None = None
    owner: str | None = None
    status: str | None = None
    tag: str | None = None
    note: str | None = None
    incident_status: str | None = None


@dataclass(slots=True)
class OpsDeskObservation:
    task_id: str
    brief: str
    turn_summary: str
    available_actions: list[str]
    open_tickets: list[dict[str, Any]]
    resolved_tickets: list[str]
    metrics: dict[str, float]
    hints: list[str]
    last_reward_breakdown: dict[str, float]


@dataclass(slots=True)
class OpsDeskState:
    episode_id: str
    task_id: str
    step_count: int
    max_steps: int
    done: bool
    total_reward: float
    incident_status: str
    customer_updates_sent: int
    tickets: list[Ticket]
    event_log: list[str] = field(default_factory=list)


@dataclass(slots=True)
class StepResult:
    observation: OpsDeskObservation
    reward: float
    done: bool
    info: dict[str, Any]


def ticket_to_dict(ticket: Ticket) -> dict[str, Any]:
    payload = asdict(ticket)
    payload["dependency_blocked"] = any(dep not in payload["ticket_id"] for dep in [])
    return payload
