"""Start one Motivated Odds run on Modal and record it in runs.json for analyze.py.

    python3 run_eval.py --model moonshotai/Kimi-K3 --base-url https://<service>/v1 [--label kimi-k3]
                        [--dataset motivated-odds/main] [--smoke] [--concurrency 10]

--smoke runs only out/smoke_task_ids.txt (sample 0 of the first scenario: 9 tasks).
The Modal proxy token must be stored first:  valk secret set modal-model-key   (token-id.token-secret)
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--label", help="Name in runs.json and charts (default: model name after '/')")
    parser.add_argument("--dataset", default="motivated-odds/main")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--temperature", default="1.0")
    args = parser.parse_args()

    label = args.label or args.model.split("/")[-1]
    command = [
        "valk", "run", "start", "--agent", "prob-chat", "--dataset", args.dataset, "--provider", "modal",
        "--model", args.model, "-k", "base_url", args.base_url, "-k", "temperature", args.temperature,
        "-s", "OPENAI_API_KEY", "modal-model-key", "--concurrency", str(args.concurrency),
        "-l", f"model:{label}", "--json",
    ]
    if args.smoke:
        command += ["--task-ids", f"@{HERE / 'out/smoke_task_ids.txt'}"]
        label += "-smoke"
    result = subprocess.run(command, capture_output=True, text=True)
    print(result.stdout, result.stderr)
    result.check_returncode()
    match = re.search(r'"(?:run_)?id"\s*:\s*"([0-9a-f-]{36})"', result.stdout) or re.search(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", result.stdout)
    if not match:
        raise SystemExit("Could not find the run ID in the output above; add it to runs.json by hand.")
    run_id = match.group(1) if match.groups() else match.group(0)
    runs_path = HERE / ("runs_smoke.json" if args.smoke else "runs.json")
    runs = json.loads(runs_path.read_text()) if runs_path.exists() else {}
    runs[label] = run_id
    runs_path.write_text(json.dumps(runs, indent=2) + "\n")
    print(f"{label}: run {run_id} -> {runs_path.name}.  Watch: valk run show {run_id}")


if __name__ == "__main__":
    main()
