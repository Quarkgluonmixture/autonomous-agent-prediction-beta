#!/usr/bin/env python3
"""Local evaluation harness without Docker.

The official ``run_local_eval.py`` builds a ``DockerSandbox`` on
``gcr.io/kaggle-images/python`` (tens of GB). This runner substitutes a
subprocess sandbox in a temporary directory so the full agent loop —
compile, tools, budget, scoring, trace — runs end-to-end on the host.

Trade-off: agent commands execute unisolated with this machine's Python
environment (the project venv). Use it for fast iteration on our own agent;
keep the Docker path for final fidelity checks before uploading.

Usage:
    .venv/bin/python scripts/run_local_eval_nodocker.py \
        --submission-dir submissions/01_starter/agent --dataset train_01
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import pandas as pd
from adk_submission import ModelRegistry, compile_submission
from dotenv import load_dotenv
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from google.adk.models.lite_llm import LiteLlm
from kaggle_kaggle import (
    Evaluation,
    EventDisplay,
    print_results,
    save_trace,
)
from kaggle_kaggle.budget import PricingTable
from kaggle_kaggle.config import BudgetConfig, EvaluationConfig, ProblemConfig
from kaggle_kaggle.sandbox import CodeSandbox, ExecutionResult

REPO = Path(__file__).resolve().parent.parent
COMP = REPO / "competition_data"

load_dotenv(COMP / ".env")
load_dotenv(REPO / ".env")
os.environ.setdefault("ADK_SUPPRESS_GEMINI_LITELLM_WARNINGS", "true")

warnings.filterwarnings("ignore", module=r"authlib\.")
warnings.filterwarnings("ignore", message=r".*PLUGGABLE_AUTH.*", category=UserWarning)
warnings.filterwarnings("ignore", message=r".*Pydantic serializer warnings.*", category=UserWarning)


class LocalSandbox(CodeSandbox):
    """Subprocess-based CodeSandbox running in a temporary directory."""

    def __init__(self) -> None:
        self._root: str | None = None
        self._initial_files: dict[str, str | bytes] = {}
        env = os.environ.copy()
        venv_bin = str(Path(sys.executable).parent)
        env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
        # Keep sklearn/numpy from oversubscribing while the harness also runs.
        env.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 4) - 2)))
        self._env = env

    @property
    def work_dir(self) -> str:
        if self._root is None:
            raise RuntimeError("Sandbox is not running")
        return self._root

    def initialize(self, files: dict[str, str | bytes]) -> None:
        self._root = tempfile.mkdtemp(prefix="kk_local_sandbox_")
        self._initial_files = dict(files)
        for path, content in files.items():
            self.write_file(path, content)

    def run_command(self, command: str, timeout: int = 300) -> ExecutionResult:
        if self._root is None:
            return ExecutionResult(status="error", stderr="Sandbox is not running", exit_code=-1)
        started = time.perf_counter()
        try:
            proc = subprocess.run(
                ["sh", "-c", command],
                cwd=self._root,
                env=self._env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            duration = round(time.perf_counter() - started, 3)
            status = "ok" if proc.returncode == 0 else "error"
            return ExecutionResult(
                status=status,
                stdout=proc.stdout,
                stderr=proc.stderr,
                exit_code=proc.returncode,
                duration_seconds=duration,
            )
        except subprocess.TimeoutExpired as exc:
            duration = round(time.perf_counter() - started, 3)
            stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return ExecutionResult(
                status="timeout",
                stdout=stdout,
                stderr=stderr,
                exit_code=124,
                duration_seconds=duration,
            )
        except Exception as exc:  # mirror DockerSandbox: never raise from run_command
            duration = round(time.perf_counter() - started, 3)
            return ExecutionResult(status="error", stderr=str(exc), exit_code=-1, duration_seconds=duration)

    def write_file(self, path: str, content: str | bytes) -> None:
        full = self._safe_path(path)
        full.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            full.write_bytes(content)
        else:
            full.write_text(content, encoding="utf-8")

    def read_file(self, path: str) -> str:
        return self._safe_path(path).read_text(encoding="utf-8")

    def reset(self) -> None:
        if self._root is None:
            return
        for entry in Path(self._root).iterdir():
            shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
        for path, content in self._initial_files.items():
            self.write_file(path, content)

    def close(self) -> None:
        if self._root is not None:
            shutil.rmtree(self._root, ignore_errors=True)
            self._root = None

    def _safe_path(self, path: str) -> Path:
        if self._root is None:
            raise RuntimeError("Sandbox is not running")
        root = Path(self._root).resolve()
        full = (root / path).resolve()
        if not (full == root or root in full.parents):
            raise ValueError(f"Path escapes sandbox: {path!r}")
        return full


def build_model_registry(num_retries: int) -> ModelRegistry:
    proxy_url = os.environ.get("MODEL_PROXY_URL")
    proxy_key = os.environ.get("MODEL_PROXY_API_KEY")
    if bool(proxy_url) != bool(proxy_key):
        raise RuntimeError("MODEL_PROXY_URL and MODEL_PROXY_API_KEY must be set together")

    pricing_table = PricingTable.from_yaml(COMP / "models.yaml")
    models = ModelRegistry()
    for slug in pricing_table.model_ids:
        pricing = pricing_table.get(slug)
        path = pricing.path if pricing else f"openai/{slug}"
        if proxy_url and proxy_key:
            base_slug = path.removeprefix("openai/")
            models.register(
                slug,
                LiteLlm(model=f"openai/{base_slug}", api_base=proxy_url, api_key=proxy_key, num_retries=num_retries),
            )
        else:
            direct_model = f"gemini/{slug}" if path.startswith("openai/google/") else path
            models.register(slug, LiteLlm(model=direct_model, num_retries=num_retries))
    return models


async def run(args: argparse.Namespace) -> None:
    submission_dir = (REPO / args.submission_dir).resolve()
    dataset_dir = COMP / "data" / args.dataset
    for required in (submission_dir / "agent.yaml", dataset_dir / "train.csv"):
        if not required.exists():
            raise FileNotFoundError(required)

    sample_submission = pd.read_csv(dataset_dir / "sample_submission.csv")
    problem = ProblemConfig(
        problem_id=f"kaggle_in_kaggle_{args.dataset}",
        description="Predict the target column for the provided test.csv dataset.",
        id_column=str(sample_submission.columns[0]),
        train_path=str(dataset_dir / "train.csv"),
        test_path=str(dataset_dir / "test.csv"),
        sample_submission_path=str(dataset_dir / "sample_submission.csv"),
        solution_path=str(dataset_dir / "solution.csv"),
    )
    config = EvaluationConfig(
        problem=problem,
        budget=BudgetConfig(
            max_tool_calls=args.max_tool_calls,
            max_submissions=args.max_submissions,
            max_selections=2,
            max_exec_seconds=args.max_exec_seconds,
            max_stdout_chars=5000,
            max_budget_usd=args.max_budget_usd,
            max_llm_calls=args.max_llm_calls,
            max_time_minutes=args.max_time_minutes,
            num_retries=args.num_retries,
        ),
        models_yaml_path=str(COMP / "models.yaml"),
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=15, overlap_size=2, token_threshold=16384, event_retention_size=5
        ),
    )

    output_dir = submission_dir.parent / "output" / f"eval_{args.dataset}"
    output_dir.mkdir(parents=True, exist_ok=True)

    sandbox = LocalSandbox()
    sandbox.initialize({
        "train.csv": (dataset_dir / "train.csv").read_text(),
        "test.csv": (dataset_dir / "test.csv").read_text(),
        "sample_submission.csv": (dataset_dir / "sample_submission.csv").read_text(),
    })
    models = build_model_registry(args.num_retries)

    try:
        async with Evaluation(config, metric="roc_auc", sandbox=sandbox) as ev:
            agent = compile_submission(
                str(submission_dir),
                ev.tools,
                models,
                code_executor=ev.code_executor,
                script_timeout=config.budget.max_exec_seconds,
            )
            display = EventDisplay(evaluation=ev, problem_id=problem.problem_id, metric="roc_auc")
            with display:
                result = await ev.run(agent)
            saved = save_trace(result, output_dir=output_dir)
            if saved:
                print("\nTrace files saved:")
                for f in saved:
                    print(f"  {f}")
            print_results(result)
    finally:
        sandbox.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission-dir", default="submissions/01_starter/agent")
    parser.add_argument("--dataset", default="train_01")
    parser.add_argument("--max-tool-calls", type=int, default=1000)
    parser.add_argument("--max-submissions", type=int, default=30)
    parser.add_argument("--max-exec-seconds", type=int, default=3600)
    parser.add_argument("--max-budget-usd", type=float, default=2.0)
    parser.add_argument("--max-llm-calls", type=int, default=1000)
    parser.add_argument("--max-time-minutes", type=int, default=60)
    parser.add_argument("--num-retries", type=int, default=10)
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
