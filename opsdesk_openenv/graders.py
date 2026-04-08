from __future__ import annotations

from dataclasses import asdict

from .models import OpsDeskState
from .tasks import TASKS


def _ticket_score(ticket: dict) -> float:
    score = 0.0
    expected_tags = set(ticket["required_tags"])
    actual_tags = set(ticket["tags_applied"])

    if ticket["owner"] == ticket["required_owner"]:
        score += 0.3
    if ticket["status"] == ticket["required_status"]:
        score += 0.4
    if expected_tags:
        score += 0.2 * (len(expected_tags & actual_tags) / len(expected_tags))
    if ticket["last_public_note"]:
        score += 0.1
    return min(score, 1.0)


def grade_state(state: OpsDeskState) -> float:
    config = TASKS[state.task_id]
    tickets = [asdict(ticket) for ticket in state.tickets]
    if not tickets:
        return 0.0

    base = sum(_ticket_score(ticket) for ticket in tickets) / len(tickets)

    expected_updates = config.get("expected_updates", 0)
    if expected_updates > 0:
        update_ratio = min(state.customer_updates_sent / expected_updates, 1.0)
        base = 0.85 * base + 0.15 * update_ratio

    if state.incident_status == "resolved" and any(ticket.incident_related for ticket in state.tickets):
        base = min(base + 0.05, 1.0)

    return round(max(0.0, min(base, 1.0)), 4)
