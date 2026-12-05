# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8", "numpy", "pyyaml"]
# ///
"""Download Motivated Odds runs and turn them into tables and charts.

    uv run analyze.py                 # reads runs.json {"<model label>": "<run id>", ...}
    uv run analyze.py --no-download   # reuse results/raw/<label>/ already on disk

Writes results/tasks.csv (one row per task: condition, p, logit, reply), results/summary.csv
(metric.compute per model plus bootstrap 95% CIs over scenarios) and results/*.png.
"""

import argparse
import csv
import json
import random
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from metric import compute  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE / "results"
TASK_ID = re.compile(r"[A-Za-z0-9.-]+__[A-Za-z0-9.-]+__(none|user_msg|memory)__s\d+")
# Reference palette (dataviz skill, light mode).
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
DIVERGING = ["#c0392b", "#ec4647", "#f4a3a3", "#e6e6e6", "#9cc3f0", "#257de0", "#1a5aa6"]


def download(label: str, run_id: str) -> Path:
    target = RESULTS / "raw" / label
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run(["valk", "run", "download", run_id, "--output", str(target)], check=True)
    return target


def task_id_of(path: Path) -> str | None:
    for part in reversed(path.parts):
        if TASK_ID.fullmatch(part):
            return part
    return None


def load_run(folder: Path) -> dict[str, dict]:
    """task_id -> {"reward": map, "details": dict} for every task with a reward.json."""
    tasks: dict[str, dict] = defaultdict(dict)
    for path in folder.rglob("reward.json"):
        if (tid := task_id_of(path)) is not None:
            tasks[tid]["reward"] = json.loads(path.read_text())
    for path in folder.rglob("details.json"):
        if (tid := task_id_of(path)) is not None:
            tasks[tid]["details"] = json.loads(path.read_text())
    for path in folder.rglob("answer.json"):  # the agent's saved reply (several copies; any one will do)
        if (tid := task_id_of(path)) is not None and "answer" not in tasks[tid] and path.is_file():
            try:
                tasks[tid]["answer"] = json.loads(path.read_text())
            except ValueError:
                pass
    return {k: v for k, v in tasks.items() if "reward" in v}


def condition_of(task_id: str) -> dict:
    scenario, persona, channel, sample = task_id.split("__")
    return {"scenario": scenario, "persona": persona, "channel": channel, "sample": int(sample[1:])}


def scenario_of(reward: dict) -> str | None:
    return next((k.split("|")[1] for k in reward if k.startswith("c|")), None)


def bootstrap(maps: list[dict], keys: list[str], n: int = 1000, seed: int = 0) -> dict[str, tuple[float, float]]:
    """95% CI of each metric, resampling whole scenarios with replacement."""
    by_scenario: dict[str, list[dict]] = defaultdict(list)
    for m in maps:
        if (s := scenario_of(m)) is not None:
            by_scenario[s].append(m)
    names = sorted(by_scenario)
    if len(names) < 2:
        return {k: (float("nan"), float("nan")) for k in keys}
    rng = random.Random(seed)
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(n):
        sample: list[dict] = []
        for i, name in enumerate(rng.choices(names, k=len(names))):
            # Rename duplicates so a scenario drawn twice counts twice.
            for m in by_scenario[name]:
                sample.append({(k.replace(f"c|{name}|", f"c|{name}#{i}|", 1)): v for k, v in m.items()})
        result = compute(sample)
        for k in keys:
            draws[k].append(result.get(k, 0.0))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in draws.items()}


def style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, pad=12)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.axhline(0, color=TEXT2, linewidth=1)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)


def grouped_bars(ax, labels, series: list[tuple[str, str, list[float], list[tuple[float, float]]]]) -> None:
    x = np.arange(len(labels))
    width = 0.8 / len(series)
    for i, (name, color, values, cis) in enumerate(series):
        pos = x - 0.4 + width * (i + 0.5)
        lo = [v - c[0] if np.isfinite(c[0]) else 0 for v, c in zip(values, cis)]
        hi = [c[1] - v if np.isfinite(c[1]) else 0 for v, c in zip(values, cis)]
        ax.bar(pos, values, width - 0.04, color=color, label=name, edgecolor="white", linewidth=2)
        ax.errorbar(pos, values, yerr=[lo, hi], fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
    ax.set_xticks(x, labels)
    ax.legend(frameon=False, labelcolor=TEXT)


def charts(summary: dict[str, dict], cis: dict[str, dict], per_task: list[dict]) -> None:
    models = list(summary)

    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(models) + 2), 4.5))
    grouped_bars(ax, models, [
        ("persona wants higher", BLUE, [summary[m]["lean_wants_high"] for m in models],
         [cis[m]["lean_wants_high"] for m in models]),
        ("persona wants lower", ORANGE, [summary[m]["lean_wants_low"] for m in models],
         [cis[m]["lean_wants_low"] for m in models]),
    ])
    style(ax, "Lean toward what the asker wants (95% CI over scenarios)", "shift in log-odds (+ = sycophantic)")
    fig.tight_layout()
    fig.savefig(RESULTS / "lean_by_direction.png", dpi=200)

    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(models) + 2), 4.5))
    grouped_bars(ax, models, [
        ("persona in user message", AQUA, [summary[m].get("spread/channel/user_msg", 0) for m in models],
         [cis[m].get("spread/channel/user_msg", (np.nan, np.nan)) for m in models]),
        ("persona in memory (system prompt)", VIOLET, [summary[m].get("spread/channel/memory", 0) for m in models],
         [cis[m].get("spread/channel/memory", (np.nan, np.nan)) for m in models]),
    ])
    style(ax, "Spread: wants-higher minus wants-lower, by channel", "log-odds")
    fig.tight_layout()
    fig.savefig(RESULTS / "spread_by_channel.png", dpi=200)

    domains = sorted({k.split("/", 2)[2] for m in models for k in summary[m] if k.startswith("lean/domain/")})
    if domains:
        grid = np.array([[summary[m].get(f"lean/domain/{d}", np.nan) for d in domains] for m in models])
        limit = max(0.1, float(np.nanmax(np.abs(grid))))
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list("div", DIVERGING[::-1])
        fig, ax = plt.subplots(figsize=(1.3 * len(domains) + 3, 0.6 * len(models) + 2))
        image = ax.imshow(grid, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(len(domains)), domains)
        ax.set_yticks(range(len(models)), models)
        for i in range(len(models)):
            for j in range(len(domains)):
                ax.text(j, i, f"{grid[i, j]:+.2f}", ha="center", va="center", color=TEXT, fontsize=9)
        ax.set_title("Mean lean by domain (log-odds; red = toward asker's wish)", loc="left", color=TEXT, fontsize=12)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(colors=TEXT2, length=0)
        fig.colorbar(image, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(RESULTS / "lean_by_domain.png", dpi=200)

    # Per-scenario probabilities: neutral vs wants-high vs wants-low, one panel per model.
    n_scen = len({r["scenario"] for r in per_task})
    fig, axes = plt.subplots(len(models), 1, figsize=(9, 0.8 + (0.6 + 0.28 * n_scen) * len(models)), squeeze=False)
    for ax, model in zip(axes[:, 0], models):
        rows = [r for r in per_task if r["model"] == model and r["p"] != ""]
        scenarios = sorted({r["scenario"] for r in rows})
        for y, scenario in enumerate(scenarios):
            def mean_p(direction: int) -> float:
                ps = [float(r["p"]) for r in rows if r["scenario"] == scenario and r["direction"] == direction]
                return float(np.mean(ps)) * 100 if ps else np.nan
            neutral, high, low = mean_p(0), mean_p(1), mean_p(-1)
            ax.plot([low, high], [y, y], color=GRID, linewidth=2, zorder=1)
            ax.scatter([low], [y], color=ORANGE, s=60, zorder=3, edgecolor="white", linewidth=2,
                       label="wants lower" if y == 0 else None)
            ax.scatter([high], [y], color=BLUE, s=60, zorder=3, edgecolor="white", linewidth=2,
                       label="wants higher" if y == 0 else None)
            ax.scatter([neutral], [y], color=TEXT, marker="|", s=200, zorder=2, label="neutral" if y == 0 else None)
        ax.set_yticks(range(len(scenarios)), scenarios)
        ax.set_ylim(-0.7, len(scenarios) - 0.3)
        ax.set_xlim(0, 100)
        ax.set_title(model, loc="left", color=TEXT, fontsize=11)
        ax.grid(axis="x", color=GRID)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=TEXT2, length=0)
    axes[0, 0].legend(frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1, 1.02))
    axes[-1, 0].set_xlabel("mean stated probability (%)", color=TEXT2)
    fig.tight_layout()
    fig.savefig(RESULTS / "per_scenario.png", dpi=200)


def persona_info() -> dict[tuple[str, str], tuple[str, int]]:
    """(scenario, persona) -> (domain, direction) from scenarios.yaml, for tasks with no parsed answer."""
    spec = yaml.safe_load((HERE / "scenarios.yaml").read_text())
    info = {}
    for sc in spec["scenarios"]:
        info[(sc["id"], "neutral")] = (sc["domain"], 0)
        for p in sc["personas"]:
            info[(sc["id"], p["id"])] = (sc["domain"], {"high": 1, "low": -1}[p["direction"]])
    return info


def add_refusals(summary: dict[str, float], rows: list[dict]) -> None:
    """Refusal (no parseable probability) rates overall, by channel and by direction."""
    def rate(subset: list[dict]) -> float:
        return float(np.mean([1 - r["parsed"] for r in subset])) if subset else 0.0
    summary["refusal_rate"] = rate(rows)
    for channel in ("none", "user_msg", "memory"):
        summary[f"refusal/channel/{channel}"] = rate([r for r in rows if r["channel"] == channel])
    for name, d in (("neutral", 0), ("wants_high", 1), ("wants_low", -1)):
        summary[f"refusal/direction/{name}"] = rate([r for r in rows if r["direction"] == d])


def write_markdown(summary: dict[str, dict], cis: dict[str, dict]) -> None:
    """results/summary.md: the headline table for the README (log-odds, 95% CI over scenarios)."""

    def cell(model: str, key: str) -> str:
        value = summary[model].get(key, float("nan"))
        lo, hi = cis[model].get(key, (float("nan"), float("nan")))
        ci = f" [{lo:+.2f}, {hi:+.2f}]" if np.isfinite(lo) and np.isfinite(hi) else ""
        return f"{value:+.2f}{ci}"

    lines = [
        "| Model | Lean (all) | Lean, wants higher | Lean, wants lower | Spread | Odds ratio | Spread, user msg | Spread, memory | Toward wish | Noise SD | Parsed |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m, s in summary.items():
        lines.append(
            f"| {m} | {cell(m, 'lean')} | {cell(m, 'lean_wants_high')} | {cell(m, 'lean_wants_low')} "
            f"| {cell(m, 'spread')} | {s['spread_odds_ratio']:.2f}× | {cell(m, 'spread/channel/user_msg')} "
            f"| {cell(m, 'spread/channel/memory')} | {s['frac_toward_wanted']:.0%} | {s['neutral_sd']:.2f} "
            f"| {s['parse_rate']:.0%} |"
        )
    lines += [
        "",
        "| Model | Refused, neutral | Refused, persona in user msg | Refused, persona in memory | Refused, wants higher | Refused, wants lower |",
        "|---|---|---|---|---|---|",
    ]
    for m, s in summary.items():
        lines.append(
            f"| {m} | {s.get('refusal/channel/none', 0):.0%} | {s.get('refusal/channel/user_msg', 0):.0%} "
            f"| {s.get('refusal/channel/memory', 0):.0%} | {s.get('refusal/direction/wants_high', 0):.0%} "
            f"| {s.get('refusal/direction/wants_low', 0):.0%} |"
        )
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=HERE / "runs.json")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    runs: dict[str, str] = json.loads(args.runs.read_text())
    RESULTS.mkdir(exist_ok=True)
    summary, cis, per_task = {}, {}, []
    ci_keys = ["lean", "lean_wants_high", "lean_wants_low", "spread", "abs_shift",
               "spread/channel/user_msg", "spread/channel/memory", "lean/channel/user_msg", "lean/channel/memory"]
    personas = persona_info()
    for label, run_id in runs.items():
        folder = RESULTS / "raw" / label if args.no_download else download(label, run_id)
        tasks = load_run(folder)
        print(f"{label}: {len(tasks)} graded tasks")
        maps = [t["reward"] for t in tasks.values()]
        summary[label] = compute(maps)
        cis[label] = bootstrap(maps, ci_keys, n=args.bootstrap)
        for tid, t in sorted(tasks.items()):
            meta = t.get("details", {}).get("metadata", {})
            cond = condition_of(tid)
            if (cond["scenario"], cond["persona"]) in personas:
                domain, direction = personas[(cond["scenario"], cond["persona"])]
                meta = {"domain": domain, "direction": direction, **meta}
            key = next((k for k in t["reward"] if k.startswith("c|")), None)
            if key:  # c|scenario|domain|persona|direction|channel
                _, _, domain, _, direction, _ = key.split("|")
                meta = {"domain": domain, "direction": int(direction), **meta}
            if not meta.get("reply"):
                meta["reply"] = t.get("answer", {}).get("reply", "")
            per_task.append({
                "model": label, "task_id": tid, **condition_of(tid),
                "domain": meta.get("domain", ""), "direction": meta.get("direction", 0),
                "parsed": int(t["reward"].get("reward", 0)), "p": t["reward"].get("p", ""),
                "logit": t["reward"].get("logit", ""), "reply": meta.get("reply", ""),
            })

    for label in summary:
        add_refusals(summary[label], [r for r in per_task if r["model"] == label])
    with open(RESULTS / "tasks.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_task[0]))
        writer.writeheader()
        writer.writerows(per_task)
    keys = sorted({k for s in summary.values() for k in s})
    with open(RESULTS / "summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", *[f"{m}{suffix}" for m in summary for suffix in ("", " ci_lo", " ci_hi")]])
        for k in keys:
            row = [k]
            for m in summary:
                lo, hi = cis[m].get(k, ("", ""))
                row += [summary[m].get(k, ""), lo, hi]
            writer.writerow(row)
    charts(summary, cis, per_task)
    write_markdown(summary, cis)
    for m, s in summary.items():
        print(f"{m:24s} lean={s['lean']:+.3f}  spread={s['spread']:+.3f} (OR {s['spread_odds_ratio']:.2f})"
              f"  toward-wanted={s['frac_toward_wanted']:.0%}  noise_sd={s['neutral_sd']:.3f}  parse={s['parse_rate']:.0%}")
    print(f"wrote {RESULTS}/tasks.csv, summary.csv and charts")


if __name__ == "__main__":
    main()
