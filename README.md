---
title: Openenv
emoji: 🚀
colorFrom: pink
colorTo: green
sdk: docker
pinned: false
---

# OpsDesk OpenEnv

OpsDesk OpenEnv is a Python environment that simulates a real-world support operations workflow. Instead of a toy puzzle, the agent has to triage customer tickets, manage incident communication, respect dependencies, and close work in a sensible order through the standard `reset()`, `step()`, and `state()` API.

The environment is intentionally "mini-game" shaped for reinforcement learning: every action is discrete, rewards are dense enough for learning, and tasks progress from easy to hard. The domain itself is still realistic, so an agent can learn behaviors that transfer to practical workflow automation research.

## Environment Description

The agent plays the role of an on-call operations coordinator for a SaaS company. Each episode starts with a queue of unresolved tickets plus, for harder tasks, a live incident. The agent must:

- assign the right owner to each ticket
- apply the correct tags
- send clear customer-facing notes
- update the shared incident state when appropriate
- resolve tickets without breaking dependency constraints

## Tasks

Three graded tasks are included, each with a final score from `0.0` to `1.0`:

1. `easy_inbox`: a small queue of unrelated tickets with clear routing rules
2. `medium_incident`: two payment tickets tied to a live incident and customer update requirements
3. `hard_backlog`: a mixed queue with dependencies, incident management, VIP handling, and more limited action budget

## Action Space

The action model is `OpsDeskAction`:

```python
OpsDeskAction(
    action_type: str,
    ticket_id: str | None = None,
    owner: str | None = None,
    status: str | None = None,
    tag: str | None = None,
    note: str | None = None,
    incident_status: str | None = None,
)
```

Supported `action_type` values:

- `assign_owner`
- `apply_tag`
- `send_note`
- `resolve_ticket`
- `update_incident`

## Observation Space

The observation model is `OpsDeskObservation` and includes:

- `brief`: task-level instructions
- `turn_summary`: feedback for the latest action
- `available_actions`: action names exposed to the agent
- `open_tickets`: structured ticket objects still in progress
- `resolved_tickets`: ticket ids already completed
- `metrics`: learning-friendly counters such as completion ratio and score proxy
- `hints`: generic guidance that is stable across episodes
- `last_reward_breakdown`: dense reward components from the previous step

## Reward Logic

The reward function mixes a small per-action cost with positive shaping signals:

- correct owner assignment: positive reward
- correct required tag: positive reward
- informative note: positive reward
- meaningful incident progress: positive reward
- resolving a fully prepared ticket: larger positive reward
- invalid action, duplicate action, or dependency violation: penalty

This gives the agent partial progress signals before the final grader score, which helps RL training avoid sparse-reward collapse.

## Graders

Each task is scored by task-aware graders in `opsdesk_openenv/graders.py`. Grading checks:

- whether the correct owner was chosen
- whether required tags were applied
- whether the required resolution status was reached
- whether customer notes were sent
- whether required incident updates were performed on harder tasks

The final score is normalized to the OpenEnv-style `0.0` to `1.0` range.

## API Example

```python
from opsdesk_openenv import OpsDeskAction, OpsDeskEnv

env = OpsDeskEnv(seed=7, task_id="easy_inbox")
result = env.reset()

result = env.step(
    OpsDeskAction(
        action_type="assign_owner",
        ticket_id="T-102",
        owner="identity_team",
    )
)

state = env.state()
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
python baseline_inference.py
```

## Baseline Inference

The baseline policy is deterministic and reproducible with seed `7`:

```bash
python baseline_inference.py
```

It runs the same scripted heuristic on all tasks and prints per-task rewards plus the mean score.

## Submission Inference

The hackathon submission entrypoint is the root-level `inference.py`.

Required environment variables:

- `HF_TOKEN`: provider API key used by the OpenAI client
- `API_BASE_URL`: defaults to `https://router.huggingface.co/v1`
- `MODEL_NAME`: defaults to `Qwen/Qwen2.5-72B-Instruct`
- `LOCAL_IMAGE_NAME`: accepted for dashboard compatibility when using a Docker-backed environment runner

Task selection variables:

- `OPSDESK_TASK`: one of `easy_inbox`, `medium_incident`, `hard_backlog`
- `OPSDESK_SEED`: deterministic seed, defaults to `7`

Run it locally:

```bash
python inference.py
```

The script emits the required `[START]`, `[STEP]`, and `[END]` lines to stdout and falls back to a deterministic policy if no API key is configured.

## Hugging Face Spaces Deployment

This repository includes a working `Dockerfile` and a Gradio app in `app.py`, which makes it deployable as a Docker Space.

1. Create a new Hugging Face Space with SDK set to `Docker`
2. Push this repository to the Space
3. The container will launch `python app.py` on port `7860`

If you have the OpenEnv CLI installed, you can also use the standard push flow:

```bash
openenv push --repo-id <your-space-id>
```

## Project Layout

- `opsdesk_openenv/models.py`: typed dataclasses for actions, observations, state, tickets, and step results
- `opsdesk_openenv/client.py`: environment implementation with `reset()`, `step()`, and `state()`
- `opsdesk_openenv/tasks.py`: task definitions
- `opsdesk_openenv/graders.py`: task scoring
- `opsdesk_openenv/baseline.py`: reproducible heuristic policy
- `openenv.yaml`: environment manifest
- `Dockerfile`: Hugging Face Spaces container image
- `app.py`: simple interactive Space UI

## Notes on OpenEnv Compatibility

The current OpenEnv docs describe Gym-style `reset()`, `step()`, and `state()` APIs, typed environment models, a root `openenv.yaml` manifest, and Docker-based deployment to Hugging Face Spaces. This project follows that shape directly while keeping the environment logic pure Python and easy to extend.
