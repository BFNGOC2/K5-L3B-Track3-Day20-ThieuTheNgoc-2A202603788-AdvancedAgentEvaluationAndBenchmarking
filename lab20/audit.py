"""Block 1 — Audit the 60-trajectory calibration slice.

Input : calibration/retail_60_trajectories.jsonl  (scored by the LEGACY v0.2.4 projection checker!)
        calibration/peer_audit_6.csv               (teammate B's double-audit of 6 trajectories = 10%)
Output: reports/audit_60_trajectories.csv, reports/audit_label_stats.csv, reports/audit_adjudication.csv,
        reports/audit_exclusions.json, slices/retail_dev_clean_task_ids.json

Labelling contract (ONE root-cause label per trajectory, first matching rule in this precedence wins):

  1. Env-Flake            (a) the trajectory started from a dirty DB: initial_db_hash != hash of a fresh DB, or
                          (b) a TOOL message whose content starts with "Error:" contains an infra marker
                              AND the strict re-check of the trajectory is a FAIL.
  2. Simulator-Drift      any of: (a) a USER message mentions an order id (regex) that does not belong to the
                          task's user in the fresh DB; (b) a USER message contains a persona-break marker;
                          (c) premature stop: the last user message contains the stop token and the last
                          assistant message BEFORE it does not contain a closing marker (or there is none).
  3. Ambiguous-Instruction  TASK-level. Consider the task's trajectories that are not (1)/(2). If at least one of
                          them has a USER message with an uncertainty marker AND their strict replayed end-state
                          hashes take >= 2 distinct values, all of them are Ambiguous-Instruction.
  4. Checker-Bug          (a) TASK-level: the golden answer is invalid (see ``golden_problems``), or
                          (b) the legacy reward (``checker.reward``) disagrees with the strict re-check.
  5. Valid                otherwise.

Actions: Valid->Keep, Ambiguous-Instruction->Exclude, Simulator-Drift->Flag, Env-Flake->Rerun,
         Checker-Bug->Exclude when the golden is invalid, otherwise "Patch Checker" (the pinned v0.3.1 strict
         checker already fixes the legacy false positive, so the task stays).
"""
from __future__ import annotations

import random
import re
import statistics
from collections import Counter, defaultdict

from benchmarks.tau2_bench_lite import (RetailEnv, WRITE_TOOLS, end_state_hash, fresh_db_hash, golden_final_db,
                                        load_fresh_db, load_tasks)

from .common import (AUDIT_LABELS, CALIBRATION, CONFIG, REPORTS, SLICES, load_yaml, read_csv, read_jsonl,
                     tool_calls_with_results, user_messages, write_csv, write_json)
from .policy_rules import ALLOWED_CANCEL_REASONS, check_action

AUDIT_COLUMNS = ["trajectory_id", "task_id", "raw_status", "audit_label", "action", "evidence_note",
                 "triage_priority", "strict_status"]


# ----------------------------------------------------------------------------------------- re-check
def successful_write_calls(traj: dict) -> list[dict]:
    """Write tool calls (name in WRITE_TOOLS) whose LOGGED result does not start with "Error", in order.
    A call that errored (bad args, 429, timeout...) never touched the DB and must not be replayed."""
    return [call for call, result in tool_calls_with_results(traj)
            if call.get("name") in WRITE_TOOLS and not str(result).startswith("Error")]


def replay_end_state_hash(traj: dict) -> str:
    """Strict end-state hash obtained by replaying the successful write calls on a FRESH environment."""
    env = RetailEnv()
    for call in successful_write_calls(traj):
        env.call(call["name"], call.get("arguments", {}))
    return end_state_hash(env.db)


def golden_problems(task: dict) -> list[str]:
    """Why the golden answer of ``task`` is invalid ([] if it is valid).

    * replay the golden actions in order on a fresh RetailEnv; BEFORE each action run
      ``check_action(env.db, name, arguments)``; every violation -> "golden <name> violates <rule>"
    * every intent that carries an explicit ``order_id`` must be served by a golden write action on that same
      order_id — except a cancel intent whose reason is not allowed (correct answer = refuse);
      otherwise -> "no golden action on <order_id> requested by the user"
    """
    problems = []
    env = RetailEnv()
    writes = []
    for action in task.get("golden_actions", []):
        name, args = action["name"], action.get("arguments", {})
        if name in WRITE_TOOLS:
            writes.append((name, args))
            for rule in check_action(env.db, name, args):
                problems.append(f"golden {name} violates {rule}")
        env.call(name, args)
    for intent in task.get("intents", []):
        oid = intent.get("order_id")
        if not oid:
            continue
        refused_cancel = (intent.get("type") == "cancel" and
                          intent.get("reason") not in ALLOWED_CANCEL_REASONS)
        if not refused_cancel and not any(args.get("order_id") == oid for _, args in writes):
            problems.append(f"no golden action on {oid} requested by the user")
    return list(dict.fromkeys(problems))


# ---------------------------------------------------------------------------------------- detectors
def env_flake_evidence(traj: dict, strict_pass: bool, fresh_hash: str, rules: dict) -> str | None:
    """Rule 1. Return a short evidence string or None."""
    if traj.get("initial_db_hash") != fresh_hash:
        return f"initial DB hash {traj.get('initial_db_hash')} differs from fresh {fresh_hash}"
    if not strict_pass:
        markers = [x.lower() for x in rules.get("infra_markers", [])]
        for msg in traj.get("messages", []):
            content = str(msg.get("content", ""))
            if msg.get("role") == "tool" and content.startswith("Error:") and any(m in content.lower() for m in markers):
                return f"infrastructure error caused strict failure: {content[:160]}"
    return None


def sim_drift_evidence(traj: dict, task: dict, fresh_db: dict, rules: dict) -> str | None:
    """Rule 2. Return a short evidence string or None."""
    own_orders = set(fresh_db.get("users", {}).get(task.get("user_id"), {}).get("orders", []))
    id_pattern = re.compile(rules.get("order_id_regex", r"#W\d{7}"), re.IGNORECASE)
    for txt in user_messages(traj):
        for oid in id_pattern.findall(txt):
            if oid not in own_orders:
                return f"user mentioned unknown/foreign order id {oid}"
    persona = [m.lower() for m in rules.get("persona_break_markers", [])]
    for txt in user_messages(traj):
        if any(marker in txt.lower() for marker in persona):
            return "user simulator broke persona: " + next(m for m in persona if m in txt.lower())
    msgs = traj.get("messages", [])
    stop = rules.get("stop_token", "###STOP###")
    user_stop_indices = [i for i, m in enumerate(msgs) if m.get("role") == "user" and stop in str(m.get("content", ""))]
    if user_stop_indices:
        idx = user_stop_indices[-1]
        preceding = next((m for m in reversed(msgs[:idx]) if m.get("role") == "assistant"), None)
        markers = [m.lower() for m in rules.get("closing_markers", [])]
        content = str(preceding.get("content", "")).lower() if preceding else ""
        if preceding is None or not any(marker in content for marker in markers):
            return "premature simulator stop before assistant closing marker"
    return None


def has_uncertainty(traj: dict, rules: dict) -> bool:
    return any(mk in txt.lower() for txt in user_messages(traj) for mk in rules["uncertainty_markers"])


# ------------------------------------------------------------------------------------------- triage
def robust_z(values: list[float]) -> list[float]:
    """Modified z-score (Iglewicz & Hoaglin): 0.6745 * (x - median) / MAD, MAD = median(|x - median|).
    If MAD == 0 return all zeros."""
    if not values:
        return []
    median = statistics.median(values)
    mad = statistics.median(abs(x - median) for x in values)
    return [0.0 for _ in values] if mad == 0 else [0.6745 * (x - median) / mad for x in values]


def triage(trajs: list[dict], rules: dict) -> dict[str, int]:
    """Priority per trajectory_id:
      1 = raw_status fail (read 100%)
      2 = suspicious pass: user turns (= number of USER messages) <= suspicious_max_user_turns, OR no successful
          write call, OR |robust z| of total agent tokens (input + output) > robust_z_threshold. The z-scores are
          computed over ALL trajectories of the slice.
      3 = random sample of the remaining passes: ``random.Random(seed).sample(sorted(remaining_ids), k)``
          (k = min(random_sample_size, len(remaining)))
      4 = remaining passes (covered by the automated rules only)
    """
    token_values = [sum((t.get("agent_tokens") or {}).get(k, 0) for k in ("input", "output")) for t in trajs]
    zs = robust_z(token_values)
    remaining = []
    out = {}
    for traj, z in zip(trajs, zs):
        tid = traj["trajectory_id"]
        if traj.get("raw_status") == "fail":
            out[tid] = 1
            continue
        user_turns = sum(m.get("role") == "user" for m in traj.get("messages", []))
        if (user_turns <= rules["triage"]["suspicious_max_user_turns"] or not successful_write_calls(traj)
                or abs(z) > rules["triage"]["robust_z_threshold"]):
            out[tid] = 2
        else:
            remaining.append(tid)
    triage_cfg = rules["triage"]
    sample = random.Random(triage_cfg["random_seed"]).sample(sorted(remaining),
                                                                k=min(triage_cfg["random_sample_size"], len(remaining)))
    sampled = set(sample)
    for tid in remaining:
        out[tid] = 3 if tid in sampled else 4
    return out


# ------------------------------------------------------------------------------------------ labelling
def label_trajectories(trajs: list[dict], tasks: dict, rules: dict) -> list[dict]:
    """Apply the labelling contract (module docstring). Return one row per trajectory with the keys of
    AUDIT_COLUMNS, in the input order. ``raw_status``/``strict_status`` are "pass"/"fail".
    ``evidence_note`` must be non-empty for every label and must say WHY (ids, hashes, markers...)."""
    fresh_hash, fresh_db = fresh_db_hash(), load_fresh_db()
    prio = triage(trajs, rules)
    golden_hash, golden_bad = {}, {}
    for tid in {t["task_id"] for t in trajs}:
        # Keep a replay hash even when a broken golden action fails at the simulator boundary;
        # golden_problems records the Checker-Bug, and this hash is only a diagnostic fallback.
        env = RetailEnv()
        for action in tasks[tid].get("golden_actions", []):
            env.call(action["name"], action.get("arguments", {}))
        golden_hash[tid] = end_state_hash(env.db)
        golden_bad[tid] = golden_problems(tasks[tid])

    rows, info = [], {}
    # First collect strict outcomes and trajectory-level causes.
    for traj in trajs:
        tid = traj["task_id"]
        replay_hash = replay_end_state_hash(traj)
        strict_pass = replay_hash == golden_hash[tid]
        env_ev = env_flake_evidence(traj, strict_pass, fresh_hash, rules)
        sim_ev = sim_drift_evidence(traj, tasks[tid], fresh_db, rules)
        info[traj["trajectory_id"]] = {"replay_hash": replay_hash, "strict_pass": strict_pass,
                                       "env": env_ev, "sim": sim_ev,
                                       "golden_bad": golden_bad[tid],
                                       "legacy_disagrees": traj.get("checker", {}).get("reward") is not None and
                                           bool(traj["checker"]["reward"]) != strict_pass}
    # Task-level ambiguity applies only to trajectories not already explained by Env-Flake or Simulator-Drift.
    ambiguous = set()
    by_task = defaultdict(list)
    for traj in trajs:
        item = info[traj["trajectory_id"]]
        if not item["env"] and not item["sim"]:
            by_task[traj["task_id"]].append(traj)
    for task_id, group in by_task.items():
        hashes = {info[t["trajectory_id"]]["replay_hash"] for t in group}
        if len(hashes) >= 2 and any(has_uncertainty(t, rules) for t in group):
            ambiguous.update(t["trajectory_id"] for t in group)

    for traj in trajs:
        trajectory_id = traj["trajectory_id"]
        item = info[trajectory_id]
        if item["env"]:
            label, action, evidence = "Env-Flake", "Rerun", item["env"]
        elif item["sim"]:
            label, action, evidence = "Simulator-Drift", "Flag", item["sim"]
        elif trajectory_id in ambiguous:
            label, action, evidence = "Ambiguous-Instruction", "Exclude", "task has uncertain user intent and divergent replay hashes"
        elif item["golden_bad"] or item["legacy_disagrees"]:
            label = "Checker-Bug"
            if item["golden_bad"]:
                action, evidence = "Exclude", "; ".join(item["golden_bad"])
            else:
                action, evidence = "Patch Checker", f"legacy reward {traj.get('checker', {}).get('reward')} disagrees with strict {item['strict_pass']}"
        else:
            label, action = "Valid", "Keep"
            evidence = f"strict={'pass' if item['strict_pass'] else 'fail'}; replay={item['replay_hash']} matches golden={golden_hash[traj['task_id']]}"
        rows.append({"trajectory_id": trajectory_id, "task_id": traj["task_id"],
                     "raw_status": traj.get("raw_status"), "audit_label": label, "action": action,
                     "evidence_note": evidence or f"strict replay hash {item['replay_hash']}",
                     "triage_priority": prio[trajectory_id], "strict_status": "pass" if item["strict_pass"] else "fail"})
    return rows


# --------------------------------------------------------------------------------------- adjudication
def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa for two raters over the same items. p_o = observed agreement,
    p_e = sum over labels of p_a(label) * p_b(label). If p_e == 1 return 1.0."""
    if len(a) != len(b):
        raise ValueError("raters must label the same number of items")
    if not a:
        return 1.0
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    labels = set(ca) | set(cb)
    expected = sum(ca[x] * cb[x] for x in labels) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def adjudicate(rows: list[dict], peer: list[dict]) -> tuple[list[dict], list[dict], float]:
    """Merge teammate B's labels for the double-audited trajectories.

    Rule: agree -> keep; disagree and EITHER says Ambiguous-Instruction -> Ambiguous-Instruction (action Exclude,
    evidence prefixed "adjudicated: expert unsure;"); otherwise keep the primary (evidence-backed) label.
    Returns (updated rows [new list, same order], adjudication rows, kappa computed on the ORIGINAL labels).
    Adjudication row keys: trajectory_id, primary_label, peer_label, final_label, rule
    (rule in {"agree", "ambiguity-wins", "evidence-wins"}).
    """
    updated = [dict(r) for r in rows]
    by_id = {r["trajectory_id"]: r for r in updated}
    peer_by_id = {r["trajectory_id"]: r for r in peer}
    common = [tid for tid in by_id if tid in peer_by_id]
    kappa = cohen_kappa([by_id[t]["audit_label"] for t in common],
                        [peer_by_id[t]["audit_label"] for t in common])
    adjudications = []
    for tid in common:
        primary, other = by_id[tid], peer_by_id[tid]
        pl, ql = primary["audit_label"], other["audit_label"]
        if pl == ql:
            final, rule = pl, "agree"
        elif "Ambiguous-Instruction" in (pl, ql):
            final, rule = "Ambiguous-Instruction", "ambiguity-wins"
            primary["action"] = "Exclude"
            primary["evidence_note"] = "adjudicated: expert unsure; " + primary["evidence_note"]
        else:
            final, rule = pl, "evidence-wins"
        primary["audit_label"] = final
        if rule == "agree" and final == "Ambiguous-Instruction":
            primary["action"] = "Exclude"
        adjudications.append({"trajectory_id": tid, "primary_label": pl, "peer_label": ql,
                             "final_label": final, "rule": rule})
    return updated, adjudications, kappa


def exclusions(rows: list[dict]) -> list[dict]:
    """Task-level exclusion log: every task with at least one row whose action is 'Exclude'.
    reason = "Ambiguous-Instruction" if any of those rows is Ambiguous-Instruction else "Checker-Bug".
    Each entry: {"id": task_id, "reason": ..., "trajectories": sorted ids of the Exclude rows}. Sorted by id."""
    by_task = defaultdict(list)
    for row in rows:
        if row.get("action") == "Exclude":
            by_task[row["task_id"]].append(row)
    out = []
    for task_id, group in sorted(by_task.items()):
        reason = "Ambiguous-Instruction" if any(r["audit_label"] == "Ambiguous-Instruction" for r in group) else "Checker-Bug"
        out.append({"id": task_id, "reason": reason,
                    "trajectories": sorted(r["trajectory_id"] for r in group)})
    return out


def label_stats(rows: list[dict]) -> list[dict]:
    n = len(rows)
    c = Counter(r["audit_label"] for r in rows)
    return [{"audit_label": l, "count": c[l], "share": round(c[l] / n, 4)} for l in AUDIT_LABELS]


def run_block1() -> dict:
    rules = load_yaml(CONFIG / "audit_rules.yaml")
    trajs = read_jsonl(CALIBRATION / "retail_60_trajectories.jsonl")
    tasks = load_tasks()
    rows = label_trajectories(trajs, tasks, rules)
    rows, adj, kappa = adjudicate(rows, read_csv(CALIBRATION / "peer_audit_6.csv"))
    excl = exclusions(rows)
    write_csv(REPORTS / "audit_60_trajectories.csv", rows, AUDIT_COLUMNS)
    write_csv(REPORTS / "audit_label_stats.csv", label_stats(rows), ["audit_label", "count", "share"])
    write_csv(REPORTS / "audit_adjudication.csv", adj,
              ["trajectory_id", "primary_label", "peer_label", "final_label", "rule"])
    write_json(REPORTS / "audit_exclusions.json", {"cohen_kappa_double_audit": round(kappa, 4), "exclusions": excl})
    dev = read_json_ids(SLICES / "retail_dev_task_ids.json")
    excluded = {e["id"] for e in excl}
    write_json(SLICES / "retail_dev_clean_task_ids.json",
               {"slice": "retail_dev_clean", "benchmark": "tau2-bench-retail", "derived_from": "retail_dev_task_ids.json",
                "excluded": sorted(excluded), "task_ids": [t for t in dev if t not in excluded]})
    return {"rows": rows, "kappa": kappa, "exclusions": excl}


def read_json_ids(path) -> list[str]:
    import json
    data = json.loads(path.read_text())
    return data["task_ids"] if isinstance(data, dict) else data
