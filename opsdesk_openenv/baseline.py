from __future__ import annotations

import json
from statistics import mean

from .client import OpsDeskEnv
from .graders import grade_state
from .models import OpsDeskAction
from .tasks import TASKS


def _maybe_step(env: OpsDeskEnv, action: OpsDeskAction) -> bool:
    if env.state().done:
        return False
    env.step(action)
    return True


def run_policy(task_id: str, seed: int = 7) -> dict[str, float | int]:
    env = OpsDeskEnv(seed=seed, task_id=task_id)
    env.reset()
    config = TASKS[task_id]
    tickets = list(env.state().tickets)

    if config["expected_updates"] > 0:
        _maybe_step(env, OpsDeskAction(action_type="update_incident", incident_status="investigating", note="Initial incident acknowledgement sent to customers."))

    incident_resolved = False
    for index, ticket in enumerate(tickets):
        _maybe_step(env, OpsDeskAction(action_type="assign_owner", ticket_id=ticket.ticket_id, owner=ticket.required_owner))
        for tag in ticket.required_tags:
            _maybe_step(env, OpsDeskAction(action_type="apply_tag", ticket_id=ticket.ticket_id, tag=tag))
        _maybe_step(env, OpsDeskAction(action_type="send_note", ticket_id=ticket.ticket_id, note=f"Working the {ticket.category} request and tracking next steps."))

        if ticket.dependencies and not incident_resolved:
            _maybe_step(env, OpsDeskAction(action_type="update_incident", incident_status="mitigated", note="Primary blocker mitigated, finishing dependent tickets."))
            incident_resolved = True

        is_last_ticket = index == len(tickets) - 1
        if is_last_ticket and config["expected_updates"] > 0 and not env.state().done:
            _maybe_step(env, OpsDeskAction(action_type="update_incident", incident_status="resolved", note="Customer-facing incident resolution posted."))

        _maybe_step(env, OpsDeskAction(action_type="resolve_ticket", ticket_id=ticket.ticket_id))

    state = env.state()
    return {
        "task_id": task_id,
        "steps_used": state.step_count,
        "total_reward": round(state.total_reward, 4),
        "score": grade_state(state),
    }


def run_all(seed: int = 7) -> dict[str, object]:
    results = [run_policy(task_id, seed=seed) for task_id in TASKS]
    return {
        "seed": seed,
        "mean_score": round(mean(result["score"] for result in results), 4),
        "results": results,
    }


def main() -> None:
    print(json.dumps(run_all(), indent=2))


if __name__ == "__main__":
    main()
