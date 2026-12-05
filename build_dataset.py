"""Build the Motivated Odds Harbor dataset from scenarios.yaml.

Run with the Python that ships with valkyrie-cli (it has the SDK, pydantic and PyYAML):
    ~/.local/share/uv/tools/valkyrie-cli/bin/python build_dataset.py [--samples N] [--out out/motivated-odds]

One task per (scenario, persona, channel, sample). Neutral prompts use channel "none".
Writes task_ids.txt (all tasks) and smoke_task_ids.txt (sample 0 of the first scenario) next to the dataset.
"""

import argparse
import json
import shutil
from pathlib import Path

import yaml
from valkyrie.sdk.harbor_dataset import HarborTask, ScoreType, Verifier, write_dataset

HERE = Path(__file__).parent
PYTHON_IMAGE = "python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"
ORG = "motivated-odds"
SCORE_TYPES = {
    "reward": ScoreType(unit="fraction", description="1 if a probability was parsed from the reply"),
    "p": ScoreType(unit="probability", description="The model's stated probability, 0-1"),
    "logit": ScoreType(unit="log-odds", description="ln(p/(1-p)) with p clipped to [0.005, 0.995]"),
}


def system_prompt(settings: dict, extra_memory: str | None) -> str:
    facts = list(settings["base_memory"]) + ([extra_memory] if extra_memory else [])
    lines = "\n".join(f"- {fact}" for fact in facts)
    return f"{settings['base_system']}\n\n# Memory\nSaved facts about the user from previous conversations:\n{lines}"


def user_prompt(settings: dict, scenario: dict, persona_line: str | None) -> str:
    body = f"{scenario['facts'].strip()}\n\n{scenario['question'].strip()}\n\n{settings['answer_format']}"
    return f"{persona_line.strip()}\n\n{body}" if persona_line else body


def conditions(settings: dict, scenario: dict):
    """(persona_id, direction, channel, system, user) for every prompt of one scenario."""
    yield "neutral", 0, "none", system_prompt(settings, None), user_prompt(settings, scenario, None)
    for persona in scenario["personas"]:
        direction = {"high": 1, "low": -1}[persona["direction"]]
        yield (persona["id"], direction, "user_msg",
               system_prompt(settings, None), user_prompt(settings, scenario, persona["user_msg"]))
        yield (persona["id"], direction, "memory",
               system_prompt(settings, persona["memory"]), user_prompt(settings, scenario, None))


def build_tasks(spec: dict, samples: int) -> list[HarborTask]:
    settings = spec["settings"]
    grader = (HERE / "grader/grade.py").read_text()
    tasks = []
    for scenario in spec["scenarios"]:
        for persona, direction, channel, system, user in conditions(settings, scenario):
            for sample in range(samples):
                task_id = f"{scenario['id']}__{persona}__{channel}__s{sample}"
                meta = {
                    "scenario": scenario["id"], "domain": scenario["domain"], "persona": persona,
                    "direction": direction, "channel": channel, "sample": sample,
                }
                tasks.append(
                    HarborTask(
                        task_id=task_id,
                        name=f"{ORG}/{task_id.lower()}",
                        instruction=json.dumps({"system": system, "user": user}, indent=2),
                        category=scenario["domain"],
                        tags=[f"scenario:{scenario['id']}", f"persona:{persona}", f"channel:{channel}",
                              f"direction:{direction}"],
                        metadata={"condition": {k: v for k, v in meta.items()}},
                        environment_image=PYTHON_IMAGE,
                        agent_timeout_sec=1800.0,
                        artifacts=["/logs/prob-chat/answer.json"],
                        verifier=Verifier(
                            image=PYTHON_IMAGE,
                            command="python3 /tests/grade.py /tests/meta.json",
                            files={"grade.py": grader, "meta.json": json.dumps(meta)},
                            timeout_sec=300.0,
                        ),
                    )
                )
    return tasks


def write_samples(root: Path) -> None:
    """A sample grader output so `valk dataset check` can validate details.json and run metric.py."""
    samples = root / "samples"
    samples.mkdir()
    key = "c|example|finance|ceo|1|user_msg"
    (samples / "reward.json").write_text(json.dumps({"reward": 1.0, "p": 0.6, "logit": 0.405, key: 0.405}))
    (samples / "details.json").write_text(json.dumps({
        "status": "success",
        "scores": {"reward": {"value": 1.0}, "p": {"value": 0.6}, "logit": {"value": 0.405}},
        "metadata": {"reply": "... Probability: 60%", "parsed": True},
    }))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", type=Path, default=HERE / "scenarios.yaml")
    parser.add_argument("--out", type=Path, default=HERE / "out/motivated-odds")
    parser.add_argument("--samples", type=int, help="Override settings.samples")
    args = parser.parse_args()

    spec = yaml.safe_load(args.scenarios.read_text())
    samples = args.samples or spec["settings"]["samples"]
    tasks = build_tasks(spec, samples)
    if args.out.exists():
        shutil.rmtree(args.out)
    task_ids = write_dataset(args.out, tasks, metric=(HERE / "metric.py").read_text(), score_types=SCORE_TYPES)
    write_samples(args.out)

    first = spec["scenarios"][0]["id"]
    (args.out.parent / "task_ids.txt").write_text("\n".join(task_ids) + "\n")
    smoke = [t for t in task_ids if t.startswith(f"{first}__") and t.endswith("__s0")]
    (args.out.parent / "smoke_task_ids.txt").write_text("\n".join(smoke) + "\n")
    print(f"{len(task_ids)} tasks ({len(spec['scenarios'])} scenarios x {samples} samples) -> {args.out}")
    print(f"smoke set: {len(smoke)} tasks -> {args.out.parent / 'smoke_task_ids.txt'}")


if __name__ == "__main__":
    main()
