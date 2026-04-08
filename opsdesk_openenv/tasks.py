from __future__ import annotations

from copy import deepcopy
from typing import Any

from .models import Ticket


TASKS: dict[str, dict[str, Any]] = {
    "easy_inbox": {
        "difficulty": "easy",
        "max_steps": 10,
        "brief": (
            "You are the on-call support operator for a B2B SaaS product. "
            "Clear the queue by assigning owners, adding the right tags, "
            "and resolving tickets in SLA order."
        ),
        "incident_status": "none",
        "expected_updates": 0,
        "tickets": [
            Ticket(
                ticket_id="T-101",
                category="billing",
                priority="medium",
                sla_minutes=120,
                customer_tier="standard",
                summary="Customer needs an invoice corrected for tax region.",
                required_tags=["billing"],
                required_owner="finance_ops",
                required_status="resolved",
            ),
            Ticket(
                ticket_id="T-102",
                category="access",
                priority="high",
                sla_minutes=45,
                customer_tier="vip",
                summary="VP of customer success cannot access admin dashboard.",
                required_tags=["access", "vip"],
                required_owner="identity_team",
                required_status="resolved",
                sentiment="frustrated",
            ),
        ],
    },
    "medium_incident": {
        "difficulty": "medium",
        "max_steps": 12,
        "brief": (
            "There is a payment API degradation. You need to keep customers informed, "
            "escalate the incident correctly, and resolve the affected tickets."
        ),
        "incident_status": "investigating",
        "expected_updates": 1,
        "tickets": [
            Ticket(
                ticket_id="T-201",
                category="payments",
                priority="critical",
                sla_minutes=20,
                customer_tier="enterprise",
                summary="Checkout is failing for enterprise renewals.",
                required_tags=["payments", "incident"],
                required_owner="incident_commander",
                required_status="resolved",
                incident_related=True,
                sentiment="urgent",
            ),
            Ticket(
                ticket_id="T-202",
                category="payments",
                priority="high",
                sla_minutes=30,
                customer_tier="vip",
                summary="VIP account reports duplicate charge errors.",
                required_tags=["payments", "incident", "vip"],
                required_owner="incident_commander",
                required_status="resolved",
                incident_related=True,
            ),
        ],
    },
    "hard_backlog": {
        "difficulty": "hard",
        "max_steps": 16,
        "brief": (
            "You are finishing a messy shift handoff. Balance SLA pressure, a live incident, "
            "and a dependency-blocked queue without wasting actions."
        ),
        "incident_status": "investigating",
        "expected_updates": 2,
        "tickets": [
            Ticket(
                ticket_id="T-301",
                category="database",
                priority="critical",
                sla_minutes=15,
                customer_tier="enterprise",
                summary="Primary analytics export job is failing for all enterprise tenants.",
                required_tags=["incident", "database", "enterprise"],
                required_owner="incident_commander",
                required_status="resolved",
                incident_related=True,
                sentiment="urgent",
            ),
            Ticket(
                ticket_id="T-302",
                category="api",
                priority="high",
                sla_minutes=35,
                customer_tier="vip",
                summary="Partner API timeouts observed after schema rollout.",
                required_tags=["incident", "api", "vip"],
                required_owner="incident_commander",
                required_status="resolved",
                incident_related=True,
                dependencies=["T-301"],
            ),
            Ticket(
                ticket_id="T-303",
                category="billing",
                priority="medium",
                sla_minutes=180,
                customer_tier="standard",
                summary="Refund requested for double-billed sandbox add-on.",
                required_tags=["billing"],
                required_owner="finance_ops",
                required_status="resolved",
            ),
        ],
    },
}


def build_task(task_id: str) -> dict[str, Any]:
    if task_id not in TASKS:
        raise KeyError(f"Unknown task_id: {task_id}")
    task = deepcopy(TASKS[task_id])
    task["tickets"] = deepcopy(task["tickets"])
    return task


def list_task_ids() -> list[str]:
    return list(TASKS.keys())
