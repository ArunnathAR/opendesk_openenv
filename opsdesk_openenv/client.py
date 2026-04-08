from __future__ import annotations

import random
import uuid
from dataclasses import asdict

from .graders import grade_state
from .models import OpsDeskAction, OpsDeskObservation, OpsDeskState, StepResult, Ticket
from .tasks import build_task, list_task_ids


class OpsDeskEnv:
    """A deterministic, OpenEnv-style support operations environment."""

    def __init__(self, seed: int = 7, task_id: str = "easy_inbox") -> None:
        self.random = random.Random(seed)
        self.seed = seed
        self.task_id = task_id
        self._state: OpsDeskState | None = None
        self._last_reward_breakdown: dict[str, float] = {}

    def reset(self, task_id: str | None = None) -> StepResult:
        if task_id is not None:
            self.task_id = task_id
        task = build_task(self.task_id)
        episode_id = str(uuid.uuid4())
        self._state = OpsDeskState(
            episode_id=episode_id,
            task_id=self.task_id,
            step_count=0,
            max_steps=task["max_steps"],
            done=False,
            total_reward=0.0,
            incident_status=task["incident_status"],
            customer_updates_sent=0,
            tickets=task["tickets"],
            event_log=["Episode reset."],
        )
        observation = self._build_observation("Environment reset and ready.")
        return StepResult(observation=observation, reward=0.0, done=False, info={"task_id": self.task_id})

    def state(self) -> OpsDeskState:
        if self._state is None:
            raise RuntimeError("Environment has not been reset.")
        return self._state

    def step(self, action: OpsDeskAction) -> StepResult:
        if self._state is None:
            raise RuntimeError("Environment has not been reset.")
        if self._state.done:
            raise RuntimeError("Episode already finished.")

        self._state.step_count += 1
        reward, message, breakdown = self._apply_action(action)
        self._state.total_reward += reward
        self._last_reward_breakdown = breakdown
        self._state.event_log.append(message)

        score = grade_state(self._state)
        done = self._check_done(score)
        self._state.done = done
        observation = self._build_observation(message)
        info = {"score": score, "reward_breakdown": breakdown}
        return StepResult(observation=observation, reward=reward, done=done, info=info)

    def available_tasks(self) -> list[str]:
        return list_task_ids()

    def _check_done(self, score: float) -> bool:
        assert self._state is not None
        if self._state.step_count >= self._state.max_steps:
            return True
        if score >= 0.99:
            return True
        return False

    def _get_ticket(self, ticket_id: str | None) -> Ticket | None:
        assert self._state is not None
        if ticket_id is None:
            return None
        for ticket in self._state.tickets:
            if ticket.ticket_id == ticket_id:
                return ticket
        return None

    def _dependencies_met(self, ticket: Ticket) -> bool:
        if not ticket.dependencies:
            return True
        assert self._state is not None
        resolved_ids = {item.ticket_id for item in self._state.tickets if item.resolved}
        return all(dep in resolved_ids for dep in ticket.dependencies)

    def _apply_action(self, action: OpsDeskAction) -> tuple[float, str, dict[str, float]]:
        assert self._state is not None
        reward = -0.02
        breakdown = {
            "base_action_cost": -0.02,
            "owner_alignment": 0.0,
            "tag_progress": 0.0,
            "status_progress": 0.0,
            "note_quality": 0.0,
            "incident_progress": 0.0,
            "penalty": 0.0,
        }

        if action.action_type == "update_incident":
            if action.incident_status in {"investigating", "mitigated", "resolved"}:
                if action.note:
                    self._state.customer_updates_sent += 1
                    breakdown["note_quality"] += 0.08
                    reward += 0.08
                if self._state.incident_status != action.incident_status:
                    self._state.incident_status = action.incident_status
                    bonus = 0.2 if action.incident_status in {"mitigated", "resolved"} else 0.05
                    breakdown["incident_progress"] += bonus
                    reward += bonus
                return reward, f"Incident updated to {self._state.incident_status}.", breakdown
            breakdown["penalty"] -= 0.12
            reward -= 0.12
            return reward, "Invalid incident update.", breakdown

        ticket = self._get_ticket(action.ticket_id)
        if ticket is None:
            breakdown["penalty"] -= 0.15
            reward -= 0.15
            return reward, "Ticket not found.", breakdown

        if action.action_type == "assign_owner":
            if action.owner:
                ticket.owner = action.owner
                if action.owner == ticket.required_owner:
                    breakdown["owner_alignment"] += 0.18
                    reward += 0.18
                else:
                    breakdown["penalty"] -= 0.05
                    reward -= 0.05
                return reward, f"{ticket.ticket_id} assigned to {ticket.owner}.", breakdown

        if action.action_type == "apply_tag":
            if action.tag:
                if action.tag not in ticket.tags_applied:
                    ticket.tags_applied.append(action.tag)
                    if action.tag in ticket.required_tags:
                        breakdown["tag_progress"] += 0.12
                        reward += 0.12
                    else:
                        breakdown["penalty"] -= 0.03
                        reward -= 0.03
                    return reward, f"Tag {action.tag} applied to {ticket.ticket_id}.", breakdown
                breakdown["penalty"] -= 0.04
                reward -= 0.04
                return reward, f"Tag {action.tag} already present on {ticket.ticket_id}.", breakdown

        if action.action_type == "send_note":
            if action.note:
                ticket.last_public_note = action.note
                bonus = 0.1 if len(action.note.split()) >= 4 else 0.04
                breakdown["note_quality"] += bonus
                reward += bonus
                return reward, f"Public note sent for {ticket.ticket_id}.", breakdown

        if action.action_type == "resolve_ticket":
            if not self._dependencies_met(ticket):
                breakdown["penalty"] -= 0.2
                reward -= 0.2
                return reward, f"{ticket.ticket_id} is dependency blocked.", breakdown
            ticket.status = "resolved"
            ticket.resolved = True
            if ticket.owner == ticket.required_owner and set(ticket.required_tags).issubset(ticket.tags_applied):
                breakdown["status_progress"] += 0.35
                reward += 0.35
            else:
                breakdown["status_progress"] += 0.12
                reward += 0.12
            return reward, f"{ticket.ticket_id} resolved.", breakdown

        breakdown["penalty"] -= 0.12
        reward -= 0.12
        return reward, "Action had no effect.", breakdown

    def _build_observation(self, turn_summary: str) -> OpsDeskObservation:
        assert self._state is not None
        open_tickets = []
        resolved_tickets = []
        for ticket in self._state.tickets:
            record = asdict(ticket)
            record["dependency_blocked"] = not self._dependencies_met(ticket)
            if ticket.resolved:
                resolved_tickets.append(ticket.ticket_id)
            else:
                open_tickets.append(record)

        metrics = {
            "open_count": float(len(open_tickets)),
            "resolved_count": float(len(resolved_tickets)),
            "completion_ratio": len(resolved_tickets) / max(len(self._state.tickets), 1),
            "customer_updates_sent": float(self._state.customer_updates_sent),
            "score_proxy": grade_state(self._state),
        }
        hints = [
            "Resolve critical and VIP tickets first.",
            "Incident-related tickets often need both incident tags and a status update.",
            "Dependency-blocked tickets should wait until blockers are resolved.",
        ]
        return OpsDeskObservation(
            task_id=self._state.task_id,
            brief=build_task(self._state.task_id)["brief"],
            turn_summary=turn_summary,
            available_actions=[
                "assign_owner",
                "apply_tag",
                "send_note",
                "resolve_ticket",
                "update_incident",
            ],
            open_tickets=open_tickets,
            resolved_tickets=resolved_tickets,
            metrics=metrics,
            hints=hints,
            last_reward_breakdown=self._last_reward_breakdown,
        )
