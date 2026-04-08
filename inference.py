from __future__ import annotations

import json
import os
import textwrap
from dataclasses import asdict

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - local fallback when dependency is not installed yet
    OpenAI = None  # type: ignore[assignment]

from opsdesk_openenv.client import OpsDeskEnv
from opsdesk_openenv.models import OpsDeskAction, StepResult
from opsdesk_openenv.tasks import TASKS


API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")

TASK_NAME = os.getenv("TASK_NAME") or os.getenv("OPSDESK_TASK", "easy_inbox")
BENCHMARK = os.getenv("BENCHMARK") or os.getenv("OPS_DESK_BENCHMARK", "opsdesk-openenv")
SEED = int(os.getenv("OPSDESK_SEED", "7"))


SYSTEM_PROMPT = textwrap.dedent(
    """
    You are controlling a support operations environment.
    Choose the single best next action from the provided candidates.
    Return valid JSON only in this format:
    {"choice": <integer>, "reason": "<short reason>"}
    """
).strip()


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: str | None) -> None:
    error_value = error if error else "null"
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} "
        f"done={str(done).lower()} error={error_value}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: list[float]) -> None:
    rewards_str = ",".join(f"{reward:.2f}" for reward in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.2f} rewards={rewards_str}",
        flush=True,
    )


def action_to_log_string(action: OpsDeskAction) -> str:
    payload: list[str] = [f"action_type={action.action_type}"]
    if action.ticket_id is not None:
        payload.append(f"ticket_id={action.ticket_id}")
    if action.owner is not None:
        payload.append(f"owner={action.owner}")
    if action.tag is not None:
        payload.append(f"tag={action.tag}")
    if action.note is not None:
        payload.append(f"note={action.note}")
    if action.incident_status is not None:
        payload.append(f"incident_status={action.incident_status}")
    return "|".join(payload)


def build_candidates(result: StepResult) -> list[OpsDeskAction]:
    task_id = result.observation.task_id
    task_config = TASKS[task_id]
    candidates: list[OpsDeskAction] = []
    open_tickets = result.observation.open_tickets
    expected_updates = int(task_config.get("expected_updates", 0))
    customer_updates = int(result.observation.metrics.get("customer_updates_sent", 0))

    if task_config["incident_status"] != "none":
        if customer_updates == 0:
            candidates.append(
                OpsDeskAction(
                    action_type="update_incident",
                    incident_status="investigating",
                    note="We are investigating the incident and coordinating mitigation.",
                )
            )

    incident_tickets_remaining = [ticket for ticket in open_tickets if ticket["incident_related"]]
    if (
        expected_updates > 1
        and len(open_tickets) == 1
        and not incident_tickets_remaining
        and customer_updates >= 1
        and customer_updates < expected_updates
    ):
        candidates.append(
            OpsDeskAction(
                action_type="update_incident",
                incident_status="resolved",
                note="Issue resolved and final customer communication has been posted.",
            )
        )

    for ticket in open_tickets:
        ticket_id = ticket["ticket_id"]
        if ticket["owner"] != ticket["required_owner"]:
            candidates.append(
                OpsDeskAction(
                    action_type="assign_owner",
                    ticket_id=ticket_id,
                    owner=ticket["required_owner"],
                )
            )
            continue

        missing_tags = [tag for tag in ticket["required_tags"] if tag not in ticket["tags_applied"]]
        if missing_tags:
            candidates.append(
                OpsDeskAction(
                    action_type="apply_tag",
                    ticket_id=ticket_id,
                    tag=missing_tags[0],
                )
            )
            continue

        if not ticket["last_public_note"]:
            note = (
                f"Investigating the {ticket['category']} issue and tracking next steps for resolution."
            )
            candidates.append(
                OpsDeskAction(
                    action_type="send_note",
                    ticket_id=ticket_id,
                    note=note,
                )
            )
            continue

        if not ticket["dependency_blocked"]:
            candidates.append(
                OpsDeskAction(
                    action_type="resolve_ticket",
                    ticket_id=ticket_id,
                )
            )

    resolved_count = int(result.observation.metrics.get("resolved_count", 0))
    open_count = len(open_tickets)

    if expected_updates > 1 and customer_updates < expected_updates and resolved_count > 0:
        candidates.append(
            OpsDeskAction(
                action_type="update_incident",
                incident_status="mitigated",
                note="Primary blocker mitigated. Completing dependent customer work now.",
            )
        )

    if expected_updates > 0 and open_count == 1 and customer_updates >= 1 and customer_updates < expected_updates:
        candidates.append(
            OpsDeskAction(
                action_type="update_incident",
                incident_status="resolved",
                note="Issue resolved and final customer communication has been posted.",
            )
        )

    return candidates


def choose_with_model(client: "OpenAI", result: StepResult, candidates: list[OpsDeskAction]) -> OpsDeskAction:
    prompt = {
        "task_id": result.observation.task_id,
        "brief": result.observation.brief,
        "turn_summary": result.observation.turn_summary,
        "metrics": result.observation.metrics,
        "open_tickets": result.observation.open_tickets,
        "candidates": [
            {"index": index, "action": asdict(candidate)} for index, candidate in enumerate(candidates)
        ],
    }
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(prompt)},
        ],
        temperature=0.0,
        max_tokens=120,
        response_format={"type": "json_object"},
    )
    content = (response.choices[0].message.content or "").strip()
    payload = json.loads(content)
    choice = int(payload["choice"])
    if choice < 0 or choice >= len(candidates):
        raise ValueError(f"Model returned invalid choice index: {choice}")
    return candidates[choice]


def choose_action(client: "OpenAI | None", result: StepResult) -> OpsDeskAction:
    candidates = build_candidates(result)
    if not candidates:
        raise RuntimeError("No valid actions available for the current observation.")

    if client is None:
        return candidates[0]

    try:
        return choose_with_model(client, result, candidates)
    except Exception:
        return candidates[0]


def main() -> None:
    env = OpsDeskEnv(seed=SEED, task_id=TASK_NAME)
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY) if API_KEY and OpenAI is not None else None

    rewards: list[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    result = env.reset(task_id=TASK_NAME)

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        while not result.done and steps_taken < env.state().max_steps:
            action = choose_action(client, result)
            result = env.step(action)
            steps_taken += 1
            reward = float(result.reward)
            rewards.append(reward)
            raw_score = float(result.info.get("score", 0.0))
            score = min(max(raw_score, 0.0), 1.0)
            success = score >= 0.99
            log_step(
                step=steps_taken,
                action=action_to_log_string(action),
                reward=reward,
                done=result.done,
                error=None,
            )
    except Exception as exc:
        log_step(
            step=max(steps_taken, 1),
            action="exception",
            reward=0.0,
            done=True,
            error=str(exc),
        )
        success = False
    finally:
        final_score = float(score if rewards else 0.0)
        log_end(
            success=success,
            steps=steps_taken,
            score=min(max(final_score, 0.0), 1.0),
            rewards=rewards,
        )


if __name__ == "__main__":
    main()
