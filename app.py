from __future__ import annotations

import json

import gradio as gr

from opsdesk_openenv.baseline import run_all
from opsdesk_openenv.client import OpsDeskEnv
from opsdesk_openenv.models import OpsDeskAction


def build_demo() -> gr.Blocks:
    env = OpsDeskEnv(task_id="easy_inbox")
    env.reset()

    def reset_env(task_id: str) -> tuple[str, str]:
        result = env.reset(task_id=task_id)
        return (
            json.dumps(result.observation.open_tickets, indent=2),
            json.dumps(result.observation.metrics, indent=2),
        )

    def act(task_id: str, action_type: str, ticket_id: str, owner: str, tag: str, note: str, incident_status: str) -> tuple[str, str, str]:
        if env.state().task_id != task_id:
            env.reset(task_id=task_id)
        result = env.step(
            OpsDeskAction(
                action_type=action_type,
                ticket_id=ticket_id or None,
                owner=owner or None,
                tag=tag or None,
                note=note or None,
                incident_status=incident_status or None,
            )
        )
        return (
            result.observation.turn_summary,
            json.dumps(result.observation.open_tickets, indent=2),
            json.dumps(
                {
                    "reward": result.reward,
                    "done": result.done,
                    "metrics": result.observation.metrics,
                    "reward_breakdown": result.info["reward_breakdown"],
                },
                indent=2,
            ),
        )

    with gr.Blocks(title="OpsDesk OpenEnv") as demo:
        gr.Markdown("# OpsDesk OpenEnv\nA real-world support operations simulator for OpenEnv-style RL.")
        with gr.Row():
            task_id = gr.Dropdown(choices=["easy_inbox", "medium_incident", "hard_backlog"], value="easy_inbox", label="Task")
            reset_btn = gr.Button("Reset")
        with gr.Row():
            action_type = gr.Dropdown(
                choices=["assign_owner", "apply_tag", "send_note", "resolve_ticket", "update_incident"],
                value="assign_owner",
                label="Action Type",
            )
            ticket_id = gr.Textbox(label="Ticket ID", value="T-101")
            owner = gr.Textbox(label="Owner")
            tag = gr.Textbox(label="Tag")
            incident_status = gr.Dropdown(choices=["", "investigating", "mitigated", "resolved"], value="", label="Incident Status")
        note = gr.Textbox(label="Public Note", lines=2)
        run_btn = gr.Button("Step")
        with gr.Row():
            summary = gr.Textbox(label="Turn Summary")
            tickets = gr.Code(label="Open Tickets", language="json")
            metrics = gr.Code(label="Metrics / Reward", language="json")
        baseline_box = gr.Code(label="Baseline Scores", value=json.dumps(run_all(), indent=2), language="json")

        reset_btn.click(reset_env, inputs=[task_id], outputs=[tickets, metrics])
        run_btn.click(act, inputs=[task_id, action_type, ticket_id, owner, tag, note, incident_status], outputs=[summary, tickets, metrics])

    return demo


demo = build_demo()


def main() -> None:
    demo.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()
