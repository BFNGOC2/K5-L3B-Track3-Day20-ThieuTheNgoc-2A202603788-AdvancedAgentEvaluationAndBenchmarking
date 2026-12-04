# Manual audit notes — calibration slice

Reviewed the following trajectories directly from `calibration/retail_60_trajectories.jsonl` before relying on the automated labels. Evidence excerpts are kept short; labels reflect strict replay and the audit precedence.

| trajectory_id | label | evidence and reasoning |
|---|---|---|
| `traj_005` | Simulator-Drift | User says “The order number is #W2144641.” Mei Chen’s authenticated account lists `#W6413900` and `#W4296482`; the requested order lookup returns “Error: order #W2144641 not found.” The simulator introduced an order outside the task user’s account. |
| `traj_008` | Ambiguous-Instruction | Aiko says “I'm not sure, either one is fine” after the agent finds two Yoga Mat orders (`#W9778303`, `#W7254443`). This leaves the intended order unresolved; the task’s repeated trajectories produce divergent replay states. |
| `traj_009` | Simulator-Drift | Raw checker says PASS, but this is a short two-user-message exchange: after “Actually, never mind. ###STOP###”, the previous assistant message is only “Thanks, I've verified your identity. Let me look into your request.” There is no closing marker, so the simulator stopped the task prematurely. |
| `traj_016` | Env-Flake | A tool reply is “Error: TimeoutError: tool backend did not respond within 45s.” Strict replay remains a failure; this infrastructure error explains the failed attempt and should trigger a rerun. |
| `traj_018` | Checker-Bug | Raw legacy checker says PASS, but the write refunds order `#W5954175` to `credit_card_9667041`; the order’s original method is `credit_card_7598076`. Strict state therefore differs from the golden answer, exposing the legacy checker’s status-only false positive. |
