#!/usr/bin/env python3
"""AV-CodeBench Harbor wrapper CLI: batch agent runs, offline host re-grading, and leaderboards."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer
import yaml
from rich.console import Console

from evaluators.aggregate import format_summary_markdown, write_summary_files
from evaluators.l1_delivery_and_stems import evaluate_l1
from evaluators.l2_signal_sync import evaluate_l2
from evaluators.l3_panel_judge import evaluate_l3, load_rubric
from evaluators.schemas import EvaluationReport, GTEventManifest

ROOT_DIR = Path(__file__).resolve().parent.parent
console = Console()
app = typer.Typer(help="AV-CodeBench runner built on Harbor 1.3.")


def _discover_tasks(tasks_dir: Path, track: str | None = None) -> list[Path]:
    found: list[Path] = []
    if (tasks_dir / "task.toml").is_file():
        candidates = [tasks_dir]
    else:
        candidates = sorted(p for p in tasks_dir.iterdir() if p.is_dir() and (p / "task.toml").is_file())

    for task_path in candidates:
        if track is not None:
            yaml_path = task_path / "task.yaml"
            if yaml_path.is_file():
                meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
                if str(meta.get("track", "")).upper() != track.upper():
                    continue
        found.append(task_path)
    return found


def _build_mounts_json(
    include_track_b_sfx: bool,
    qwen_models_dir: Path,
    sfx_assets_dir: Path,
) -> list[dict]:
    mounts: list[dict] = []
    if qwen_models_dir.exists():
        mounts.append(
            {
                "type": "bind",
                "source": str(qwen_models_dir.resolve()),
                "target": "/opt/models/qwen3-tts",
                "read_only": True,
            }
        )
    if include_track_b_sfx and sfx_assets_dir.exists():
        mounts.append(
            {
                "type": "bind",
                "source": str(sfx_assets_dir.resolve()),
                "target": "/workspace/assets/sfx",
                "read_only": True,
            }
        )
    return mounts


def _detect_host_gpu_count() -> int | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, check=False, timeout=5
        )
        if proc.returncode == 0:
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("GPU ")]
            return len(lines) if lines else None
    except Exception:
        return None
    return None


@app.command("run")
def run_benchmark(
    agent: Annotated[str, typer.Option("--agent", "-a", help="Harbor agent name (e.g., oracle, claude-code, codex, opencode).")] = "oracle",
    model: Annotated[str | None, typer.Option("--model", "-m", help="Model name passed to Harbor agent.")] = None,
    tasks_dir: Annotated[Path, typer.Option("--tasks-dir", "-p", help="Task directory or parent directory of tasks.")] = ROOT_DIR / "tasks",
    track: Annotated[str | None, typer.Option("--track", help="Optional track filter: A or B.")] = None,
    n_concurrent: Annotated[int, typer.Option("--n-concurrent", "-n", help="Concurrent Docker trials.")] = 1,
    jobs_dir: Annotated[Path, typer.Option("--jobs-dir", "-o", help="Root directory for Harbor job outputs.")] = ROOT_DIR / "jobs",
    job_name: Annotated[str | None, typer.Option("--job-name", help="Explicit Harbor job name.")] = None,
    allow_agent_host: Annotated[list[str] | None, typer.Option("--allow-agent-host", help="Extra allowed outbound host(s) during agent phase (LLM API endpoints).")] = None,
    agent_env: Annotated[list[str] | None, typer.Option("--agent-env", "--ae", help="Agent environment variables KEY=VAL.")] = None,
    override_gpus: Annotated[int | None, typer.Option("--override-gpus", help="Override GPU count exposed to container (defaults to all host GPUs so tts_cli picks the freest GPU).")] = None,
    qwen_models_dir: Annotated[Path, typer.Option("--qwen-models-dir", help="Host Qwen3-TTS cache mounted RO into sandbox.")] = ROOT_DIR / "cache" / "models" / "qwen3-tts",
    sfx_assets_dir: Annotated[Path, typer.Option("--sfx-assets-dir", help="Host CC0 SFX assets mounted RO ONLY for Track B.")] = ROOT_DIR / "cache" / "assets" / "sfx",
    enable_track_b_mount: Annotated[bool, typer.Option("--mount-track-b-sfx", help="Mount Track B CC0 SFX library RO at /workspace/assets/sfx.")] = False,
) -> None:
    """Run AV-CodeBench tasks via Harbor and generate Model x Harness summary & Reliability Card."""
    tasks = _discover_tasks(tasks_dir, track=track)
    if not tasks:
        console.print(f"[red]No Harbor tasks found under {tasks_dir} (track={track}).[/red]")
        raise typer.Exit(code=1)

    resolved_job_name = job_name or f"avbench_{agent}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    # Determine whether any selected task is Track B
    any_track_b = enable_track_b_mount
    if not any_track_b:
        for tp in tasks:
            yp = tp / "task.yaml"
            if yp.is_file():
                meta = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
                if str(meta.get("track", "A")).upper() == "B":
                    any_track_b = True
                    break

    mounts = _build_mounts_json(any_track_b, qwen_models_dir, sfx_assets_dir)

    cmd = [
        sys.executable,
        "-m",
        "harbor.cli.main",
        "run",
        "--env",
        "docker",
        "--agent",
        agent,
        "--n-concurrent",
        str(n_concurrent),
        "--jobs-dir",
        str(jobs_dir.resolve()),
        "--job-name",
        resolved_job_name,
    ]
    if model:
        cmd.extend(["--model", model])

    if len(tasks) == 1 and tasks[0] == tasks_dir:
        cmd.extend(["--path", str(tasks[0].resolve())])
    else:
        cmd.extend(["--path", str(tasks_dir.resolve())])
        if track is not None:
            for tp in tasks:
                cmd.extend(["--task-name", tp.name])

    effective_gpus = override_gpus if override_gpus is not None else _detect_host_gpu_count()
    if effective_gpus is not None and effective_gpus > 0:
        cmd.extend(["--override-gpus", str(effective_gpus)])

    if mounts:
        cmd.extend(["--mounts", json.dumps(mounts)])

    for host in allow_agent_host or []:
        cmd.extend(["--allow-agent-host", host])

    for kv in agent_env or []:
        cmd.extend(["--ae", kv])

    console.print(f"[bold cyan]Launching Harbor job '{resolved_job_name}' ({len(tasks)} task(s))...[/bold cyan]")
    proc = subprocess.run(cmd, check=False)

    job_path = jobs_dir.resolve() / resolved_job_name
    if job_path.is_dir():
        summary, json_p, md_p = write_summary_files(job_path)
        console.print(format_summary_markdown(summary))
        console.print(f"[green]Saved summary JSON:[/green] {json_p}")
        console.print(f"[green]Saved summary Markdown:[/green] {md_p}")

    if proc.returncode != 0:
        raise typer.Exit(code=proc.returncode)


@app.command("regrade")
def regrade_job(
    job_dir: Annotated[Path, typer.Argument(help="Existing Harbor job directory with collected artifacts.")],
    tasks_dir: Annotated[Path, typer.Option("--tasks-dir", help="Root tasks/ directory containing gt_events.json & rubric.yaml.")] = ROOT_DIR / "tasks",
    run_asr: Annotated[bool, typer.Option("--run-asr/--no-asr", help="Run faster-whisper Masked WER.")] = True,
    run_l3: Annotated[bool, typer.Option("--run-l3/--no-l3", help="Run L3 panel judge if AVBENCH_JUDGE_MODELS is set.")] = True,
) -> None:
    """Re-run decoupled L1/L2/L3 evaluators locally on host without re-executing agents."""
    job_dir = job_dir.resolve()
    regraded = 0
    for trial_dir in sorted(p for p in job_dir.iterdir() if p.is_dir()):
        out_dir = trial_dir / "artifacts" / "workspace" / "output"
        if not out_dir.is_dir():
            continue

        # Identify task_id from Harbor result.json or directory prefix
        task_id = trial_dir.name.split("__", 1)[0]
        res_file = trial_dir / "result.json"
        if res_file.is_file():
            rdata = json.loads(res_file.read_text(encoding="utf-8"))
            tname = str(rdata.get("task_name") or "")
            if tname:
                task_id = tname.split("/")[-1]

        task_path = tasks_dir / task_id
        gt_path = task_path / "tests" / "gt_events.json"
        if not gt_path.is_file():
            console.print(f"[yellow]Skipping {trial_dir.name}: missing {gt_path}[/yellow]")
            continue

        gt = GTEventManifest.model_validate_json(gt_path.read_text(encoding="utf-8"))
        rubric_path = task_path / "tests" / "rubric.yaml"
        rubric = load_rubric(rubric_path) if rubric_path.is_file() else None

        l1 = evaluate_l1(out_dir, gt)
        l2 = evaluate_l2(out_dir, gt, run_asr=run_asr, run_optional_plugins=True)
        l3 = evaluate_l3(out_dir, rubric, l1, l2) if (run_l3 and rubric is not None) else None

        report = EvaluationReport(
            task_id=gt.task_id,
            task_type=gt.task_type,
            track=gt.track,
            l1=l1,
            l2=l2,
            l3=l3,
        )
        vdir = trial_dir / "verifier"
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
        (vdir / "reward.json").write_text(
            json.dumps(report.to_harbor_rewards(), indent=2), encoding="utf-8"
        )
        regraded += 1
        console.print(
            f"[green]Regraded[/green] {trial_dir.name}: l1={l1.l1_passed} reward={report.to_harbor_rewards()['reward']}"
        )

    if regraded == 0:
        console.print(f"[yellow]No trials with artifacts found in {job_dir}.[/yellow]")
        raise typer.Exit(code=1)

    summary, json_p, md_p = write_summary_files(job_dir)
    console.print(format_summary_markdown(summary))
    console.print(f"[green]Updated:[/green] {json_p} & {md_p}")


@app.command("aggregate")
def aggregate_cmd(
    job_dir: Annotated[Path, typer.Argument(help="Harbor job directory to summarize.")],
) -> None:
    """Aggregate an existing Harbor job directory into JSON/Markdown leaderboard + Reliability Card."""
    summary, json_p, md_p = write_summary_files(job_dir.resolve())
    console.print(format_summary_markdown(summary))
    console.print(f"[green]Saved:[/green] {json_p} & {md_p}")


if __name__ == "__main__":
    app()
