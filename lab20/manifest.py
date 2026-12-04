"""Block 3.4 — build, validate and freeze baseline_manifest.yaml (Gate 4)."""
from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from .common import BENCH_DIR, CONFIG, HARNESS_DIR, ROOT, SLICES, load_yaml
from .preflight import (check_lockfile, sha256_file, tree_sha256, verify_checksums, verify_harness_pin,
                        verify_pin)

SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ICT = timezone(timedelta(hours=7))


def harness_commit_sha(path: Path = HARNESS_DIR) -> dict:
    """Commit SHA of the team harness.
    * inside a git work tree whose top level is this lab folder: ``git rev-parse HEAD`` + ``dirty`` =
      tracked content differs from HEAD or non-ignored untracked files exist under the harness, source "git";
    * otherwise (e.g. a zip hand-out, or the lab unpacked inside some unrelated outer repository whose HEAD says
      nothing about this harness): sha1 of the tree_sha256 string of the harness folder, source "content-sha1",
      dirty False.
    Return {"sha": 40-hex, "source": ..., "dirty": bool}."""
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        if Path(top).resolve() != ROOT.resolve():
            raise subprocess.CalledProcessError(1, "git")
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        tracked_dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "."], cwd=path,
                                       check=False).returncode != 0
        untracked_dirty = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "--", "."],
                                         cwd=path, capture_output=True, text=True, check=True).stdout.strip() != ""
        dirty = tracked_dirty or untracked_dirty
        if SHA1_RE.match(sha):
            return {"sha": sha, "source": "git", "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"sha": hashlib.sha1(tree_sha256(path).encode()).hexdigest(), "source": "content-sha1", "dirty": False}


def compute_budget_cap(full_run_cost_usd: float, sprint_plan: dict) -> float:
    """Hard budget cap for N21-N23 = full_run_cost x (sum of sprint full_runs + regression_runs) x (1 + safety_margin),
    rounded UP to the next cent (beware float noise: round to 6 decimals before the ceiling)."""
    sprints = sprint_plan.get("sprints", {})
    full_runs = sum(int(v["full_runs"]) for v in sprints.values())
    runs = full_runs + int(sprint_plan["regression_runs"])
    raw = round(float(full_run_cost_usd) * runs * (1 + float(sprint_plan["safety_margin"])), 6)
    return math.ceil(raw * 100) / 100


def build_manifest(team_name: str, baseline: dict, exclusions: list[dict], k: int, n_trials: int,
                   harness: str = "team", simulator: str = "ref", model: str = "team",
                   frozen_at: str | None = None) -> dict:
    """Assemble the manifest following the template in the lab guide (same keys, same order).

    * benchmark.repo_commit_sha  <- PIN.json commit_sha (only if the tree hash still matches PIN.json, else raise)
    * benchmark.task_ids_sha256  <- sha256 of the ORIGINAL slices/retail_dev_task_ids.json (must match SHA256SUMS)
    * benchmark.total_tasks      <- number of ids in that file; also add evaluated_tasks (after exclusions)
    * harness.git_commit_sha     <- harness_commit_sha() (the team's own commit) + sha_source + dirty
    * harness.release_sha / release_tree_match <- agent_harness/PIN.json and verify_harness_pin(HARNESS_DIR)
    * harness.system_prompt_sha256 <- sha256 of the prompt file of the harness used for the baseline
    * models.*                   <- SNAPSHOT ids (never aliases) + params from config/models.yaml
    * protocol.hard_budget_cap_usd_n21_n23 <- compute_budget_cap(baseline full_run_cost_usd, sprint_plan)
    * baseline_metrics           <- rounded: rates 4 d.p., USD 4 d.p., seconds 2 d.p.
    * environment                <- python version, requirements.lock sha256 and the INSTALLED versions
                                    (check_lockfile); refuse to build if the lockfile check fails
    """
    registry = load_yaml(CONFIG / "models.yaml")
    guard = load_yaml(CONFIG / "eval_config.yaml")["guardrails"]
    pin = json.loads((BENCH_DIR / "PIN.json").read_text())
    rel = baseline["reliability"]
    econ = baseline["economics"]
    pin_check = verify_pin(BENCH_DIR)
    if not pin_check["ok"]:
        raise ValueError("refusing to freeze an unpinned benchmark")
    lock = check_lockfile(ROOT / "requirements.lock")
    if not lock["ok"]:
        raise ValueError("requirements.lock does not match installed packages: " + "; ".join(lock["mismatches"]))
    sums_file = SLICES / "SHA256SUMS"
    checksums = verify_checksums(sums_file)
    task_file = SLICES / "retail_dev_task_ids.json"
    task_hash = sha256_file(task_file)
    if not checksums.get("retail_dev_task_ids.json") or not all(checksums.values()):
        raise ValueError("slice files do not match SHA256SUMS")
    task_ids = json.loads(task_file.read_text(encoding="utf-8"))
    task_ids = task_ids["task_ids"] if isinstance(task_ids, dict) else task_ids
    harness_pin = verify_harness_pin(HARNESS_DIR)
    prompt_path = ROOT / registry["harnesses"][harness]["system_prompt"]
    team_harness = harness_commit_sha()
    sprint_plan = load_yaml(CONFIG / "sprint_plan.yaml")
    frozen_at = frozen_at or datetime.now(ICT).isoformat(timespec="seconds")
    ci_k = rel.get("pass_k_bootstrap_ci", [rel["pass_k"], rel["pass_k"]])
    excluded_ids = {e["id"] for e in exclusions}
    manifest = {
        "team_name": team_name,
        "frozen_at": frozen_at,
        "benchmark": {"name": "tau2-bench-retail", "repo_commit_sha": pin["commit_sha"],
                      "task_ids_sha256": task_hash, "total_tasks": len(task_ids),
                      "evaluated_tasks": sum(t not in excluded_ids for t in task_ids),
                      "audit_exclusions": exclusions},
        "harness": {"git_commit_sha": team_harness["sha"], "sha_source": team_harness["source"],
                    "dirty": team_harness["dirty"], "release": harness_pin["release_sha"],
                    "release_sha": harness_pin["release_sha"], "release_tree_match": harness_pin["ok"],
                    "system_prompt_sha256": sha256_file(prompt_path)},
        "models": {"target_model": registry["targets"][model]["snapshot"],
                   "user_simulator": registry["simulators"][simulator]["snapshot"],
                   "target_params": registry["targets"][model]["params"],
                   "simulator_params": registry["simulators"][simulator]["params"]},
        "protocol": {"k": k, "n_trials": n_trials, "harness": harness, "simulator": simulator, "model": model,
                     "max_turns": guard["max_turns"], "max_retries": guard["max_retries"],
                     "request_timeout_sec": guard["request_timeout_sec"],
                     "hard_budget_cap_usd_n21_n23": compute_budget_cap(econ["full_run_cost_usd"], sprint_plan)},
        "baseline_metrics": {"pass_1": round(rel["pass_1"], 4), "pass_k": round(rel["pass_k"], 4),
                             "ci_95_pass_k": [round(ci_k[0], 4), round(ci_k[1], 4)],
                             "cost_per_solved_task_usd": round(econ["cost_per_solved_task_usd"], 4),
                             "latency_per_solved_task_sec": round(econ["latency_per_solved_task_sec"], 2),
                             "p95_latency_sec": round(econ["p95_latency_sec"], 2),
                             "eval_overhead_usd": round(econ["eval_overhead_usd"], 4)},
        "environment": {"python": platform.python_version(),
                        "requirements_lock_sha256": sha256_file(ROOT / "requirements.lock"),
                        "installed_packages": lock["packages"]},
    }
    problems = validate_manifest(manifest)
    if problems:
        raise ValueError("manifest invalid:\n - " + "\n - ".join(problems))
    return manifest


def validate_manifest(m: dict) -> list[str]:
    """Gate 4 checks. Return problems (empty == OK):
      * team_name set and not a template placeholder (contains '<' or '>');
      * frozen_at parses as ISO-8601 WITH a timezone offset;
      * benchmark.repo_commit_sha and harness.git_commit_sha are 40 lowercase hex;
        benchmark.task_ids_sha256 and harness.system_prompt_sha256 are 64 lowercase hex;
      * models.target_model / models.user_simulator present and contain neither 'latest' nor 'preview';
      * protocol: 1 <= k <= n_trials (ints) and hard_budget_cap_usd_n21_n23 > 0;
      * baseline_metrics: pass_1, pass_k in [0, 1]; ci_95_pass_k = [lo, hi] with lo <= pass_k <= hi;
        cost/latency/overhead values >= 0;
      * every audit_exclusions entry has id and reason in {Ambiguous-Instruction, Checker-Bug}.
      * harness.dirty is not True: a manifest frozen from uncommitted harness changes is not reproducible.
    """
    problems = []
    if not isinstance(m, dict):
        return ["manifest must be a mapping"]
    def section(*names):
        cur = m
        for name in names:
            if not isinstance(cur, dict) or name not in cur:
                return None
            cur = cur[name]
        return cur
    team = section("team_name")
    if not isinstance(team, str) or not team.strip() or "<" in team or ">" in team:
        problems.append("team_name is missing or a template placeholder")
    try:
        stamp = datetime.fromisoformat(str(section("frozen_at")).replace("Z", "+00:00"))
        if stamp.tzinfo is None or stamp.utcoffset() is None:
            problems.append("frozen_at must include a timezone offset")
    except (TypeError, ValueError):
        problems.append("frozen_at must be ISO-8601 with a timezone offset")
    for path, regex, label in [(('benchmark', 'repo_commit_sha'), SHA1_RE, 'benchmark.repo_commit_sha'),
                               (('harness', 'git_commit_sha'), SHA1_RE, 'harness.git_commit_sha'),
                               (('benchmark', 'task_ids_sha256'), SHA256_RE, 'benchmark.task_ids_sha256'),
                               (('harness', 'system_prompt_sha256'), SHA256_RE, 'harness.system_prompt_sha256')]:
        value = section(*path)
        if not isinstance(value, str) or not regex.fullmatch(value):
            problems.append(f"{label} must be a valid lowercase hash")
    for key in ("target_model", "user_simulator"):
        value = section("models", key)
        if not isinstance(value, str) or not value.strip() or any(x in value.lower() for x in ("latest", "preview")):
            problems.append(f"models.{key} must be a pinned snapshot")
    k, n = section("protocol", "k"), section("protocol", "n_trials")
    if not isinstance(k, int) or isinstance(k, bool) or not isinstance(n, int) or isinstance(n, bool) or not 1 <= k <= n:
        problems.append("protocol requires integer 1 <= k <= n_trials")
    cap = section("protocol", "hard_budget_cap_usd_n21_n23")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or cap <= 0:
        problems.append("protocol.hard_budget_cap_usd_n21_n23 must be positive")
    base = section("baseline_metrics")
    if not isinstance(base, dict):
        problems.append("baseline_metrics is missing")
    else:
        for key in ("pass_1", "pass_k"):
            value = base.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1:
                problems.append(f"baseline_metrics.{key} must be in [0, 1]")
        ci, pk = base.get("ci_95_pass_k"), base.get("pass_k")
        if (not isinstance(ci, list) or len(ci) != 2 or
                any(not isinstance(x, (int, float)) or isinstance(x, bool) for x in ci) or
                ci[0] > ci[1] or not isinstance(pk, (int, float)) or not ci[0] <= pk <= ci[1]):
            problems.append("baseline_metrics.ci_95_pass_k must bracket pass_k")
        for key in ("cost_per_solved_task_usd", "latency_per_solved_task_sec", "p95_latency_sec", "eval_overhead_usd"):
            value = base.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
                problems.append(f"baseline_metrics.{key} must be nonnegative")
    exclusions = section("benchmark", "audit_exclusions")
    if not isinstance(exclusions, list):
        problems.append("benchmark.audit_exclusions must be a list")
    else:
        for i, entry in enumerate(exclusions):
            if not isinstance(entry, dict) or not entry.get("id") or entry.get("reason") not in {"Ambiguous-Instruction", "Checker-Bug"}:
                problems.append(f"benchmark.audit_exclusions[{i}] needs id and a supported reason")
    if section("harness", "dirty") is True:
        problems.append("harness is dirty")
    return problems


def write_manifest(m: dict, path: Path) -> None:
    problems = validate_manifest(m)
    if problems:
        raise ValueError("manifest invalid:\n - " + "\n - ".join(problems))
    path.write_text("# Frozen baseline contract — Milestone C-M1. Do NOT edit by hand after the freeze.\n"
                    + yaml.safe_dump(m, sort_keys=False, allow_unicode=True), encoding="utf-8")
