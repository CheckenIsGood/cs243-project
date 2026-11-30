# Experiment and implementation plan: vLLM co-design

This plan goes with `vllm_codesign_spec.md` (the engine rules) and `stochastic_theory.md` /
`stochastic_theory_ext.md` (the proofs). The verification reports are `stochastic_theory_verification.md` and
`stochastic_theory_ext_verification.md`.

## 1. Claims the experiments test

| # | Prediction | Source |
|---|---|---|
| H1 | Under KV pressure, our scheduler (priority prefix + kicks + fixed memory-aware index) beats stock vLLM and a Continuum-like scheduler on weighted mean task completion time | Thm D; the running-first counterexample |
| H2 | Soft hold (held KV always evicted first, TTL only orders eviction) beats hard TTL pins under pressure and ties them with ample memory | R5c; P2; our earlier pin measurements |
| H3 | Protecting a queued request's cached prefix (E6) removes the queued-eviction harm (Lemma Q) | progress_since_pivot §6 |
| H4 | The full index Z′ (GPU + area + kick charge) beats an area-only (LAMPS-like) ranking under pressure | Thm D, Prop K |
| H5 | Measured ALG / (realized lower bound) stays far below the proven constant | Thm D §4.6 |

## 2. Code

Everything plugs in through vLLM 0.32's `--scheduler-cls`, so there is no fork. One scheduler class with
switches produces every configuration.

| Step | File | Content | Size |
|---|---|---|---|
| 1 | `src/codesign/vllm_sched.py` | `CodesignScheduler(Scheduler)`: a pre-pass before `super().schedule()` (spec E1–E3). It sorts running ∪ waiting by priority and computes the admitted prefix with ℓ⁺ = prompt + max_tokens and a head-of-line stop. It kicks running requests outside the prefix with `_preempt_request`, hides waiting requests outside it, sorts `running` by priority, and holds back all but the top prefill (chunk a/α). It asserts the invariants each step. | ~300 lines |
| 2 | same + a `BlockPool` patch | E4: preload class. E6: `add_request` moves the queued prefix to the free-queue tail. E5: per-request TTL in `extra_args`, with expired blocks moved to the free-queue head. Hard-pin mode for the baseline. | ~150 lines |
| 3 | `src/deadline_agent/multiagent.py` (this folder's copy) | Client side. It computes Z′ per task at release and sends `priority`, `extra_args = {task_id, ttl, preload}`. It also has Continuum-like and Autellix-like client modes. | ~150 lines |
| 4 | `tests/test_vllm_sched_logic.py` | CPU tests. The admission logic is checked against `stochastic_theory.sim_hybrid`, the running-first counterexample is reproduced, and the invariants are checked. | ~150 lines |
| 5 | `tests/test_vllm_sched_engine.py` (pod) | Builds the vLLM `Scheduler` with mock configs, as in vLLM's own `tests/v1/core`. It checks kicks, the prefill choice, and preload gating. | ~150 lines |
| 6 | `scripts/profile_batch.py` | Recalibrates a, c and α if the GPU changes. | exists |

**Order.**
- Steps 1, 4 and 5 come first. They cover the proved rules, and H1 needs them.
- Then step 2 and step 3.
- Steps 4 and 5 must pass before any GPU sweep.

## 3. Configurations

| ID | Priority | Admission | Holding during tool waits | Preloads / E6 |
|---|---|---|---|---|
| C0a | stock FCFS | stock (running-first) | stock LRU | off |
| C0b | stock priority policy with our Z′ | stock (running-first) | stock LRU | off |
| C1 | Continuum-like: preempted > pinned > program FCFS | stock | hard pin with TTL, unpin on deadlock | off |
| C2 | Autellix-like: program attained service | kicks | none (evict) | off |
| C2′ | LAMPS-like: memory-area only | kicks | evict | off |
| C3 | ours: Z′ | prefix + kicks | evict-always | off |
| C4 | ours | prefix + kicks | evict-always | on |
| C5 | ours | prefix + kicks | soft hold, R5 TTL | on |
| C6 | ours: Z′ | stock | soft hold, R5 TTL, E6 protect queued | off |
| C7 | ours: Z′ | stock | hard pin with TTL + pin boost (Continuum's holding, our order) | off |
| C1s | task FCFS (Continuum's order, no pins) | stock | stock LRU | off |
| C3f / C3p / C2′ | C3 with task-FCFS order / with one prefill per step / LAMPS-like area order | prefix + kicks | evict | off |
| A1, A2, A4, A8 | ours with aging: r_J + κ·Z′_J/w_J, κ = 1, 2, 4, 8 | stock | stock LRU | off |

All rows are entries of `scripts/cd_configs.json` (engine switches go to the scheduler through the `CODESIGN`
env var; the rule, preloads and TTL quantile go to the client). The sweep ran C0a, C0b, C1, C2, C3, C5, C6, C7.
C1s, C3f, C3p, C2′ and A1–A8 are defined but not run yet.

**Ablations.**
- C3 with FCFS priority isolates the index.
- C5 with hard pins isolates P2.

**Labeling.** C1, C2 and C2′ are our reimplementations of the published policies. Label them "-like".

## 4. Workload and matrix

**Workload.** Same harness and paired design as the preload study:
- `scripts/real_multiagent.py`, Qwen3-8B, fan-out agent tasks with random tool lags;
- 180 s arrival traces;
- seeds 2–4;
- KV caps 40k / 50k / 80k / full;
- rates 0.3 and 0.6.

**Size.** 10 configs × 4 caps × 3 seeds × ~1.2 rates ≈ 140 runs. At about 4.2 minutes each that is about 10
GPU-hours.

**Runtime is set by the trace, not by GPU speed.** The fix for wall time is parallelism, not a faster GPU.
- Use 4 A40s: either 4 pods, or one 4×A40 pod running 4 vLLM servers, one per seed/config group.
- That gives about 2.5–3 h of wall time, at roughly the same cost (about $6–8 at $0.59/GPU-hr).
- A different GPU type requires recalibrating a, c and α (step 6), plus a new rate that reproduces the same
  memory pressure.

**Metrics.**
- weighted mean and p90 task completion time;
- kicks per second and recomputed tokens;
- prefix hit rate;
- realized lower bounds (L1 with the preload-aware fix, L2+L3), computed from the logged token counts and lag
  realizations. This gives ALG/LB for H5.

**Analysis.** Paired bootstrap CIs, as in `progress_since_pivot.md` §6.10.

## 5. Budget and stop rules

- Before the sweep, run a 1-seed smoke test of C0a, C3 and C5 at 50k on one GPU, about 15 min. If the invariants
  fail or C3 is worse than C0a, stop and debug before scaling out.
- The preloading results (`../project`) remain the fallback for the report if the sweep isn't done in time.

## 6. Status (2026-11-07)

**Done.**
- Code steps 1–4 and 6: `vllm_sched.py` (E1, E2, E4, E5 soft TTL, E6, hard-pin baseline, all switches), the
  client layer `src/codesign/client.py` (rules `fcfs`, `zprime`, `task_fcfs`, `plas`, `area`, `zprime_age`),
  CPU tests. Step 5 (engine test on the pod) was replaced by the smoke test and the invariant asserts.
- **Sweep** (4×A40 pod, vLLM 0.32, Qwen3-8B): 8 configs × KV caps 16k / 24k / 30k / full × seeds 2–4, plus
  seeds 5–8 at 16k (128 runs, about 3.6 h, about $8.50). The workload changed from the plan in §4: HotpotQA
  fan-out (2/4/8 searches) and ReAct (2/4/6 turns), 1 task/s for 90 s, results capped at 1000 tokens. The caps
  were lowered because the new workload needs less memory per task. Results are local in `results/sweep`
  (gitignored); analysis in `scripts/analyze_sweep.py` and `scripts/dominance.py` (seed-level two-level
  bootstrap, sup-t quantile bands).
- **Midterm report**: `report/main.tex` (figures from `report/make_figs.py`).

**Findings.**
- H1 holds for the index on stock admission (C0b), not for the full engine rules (C3). At 16k, C0b cuts the
  median by 37% (CI 31–43%) and the mean by 19% (CI 15–23%) vs C0a, and every seed improves. The median gain is
  22% at 24k and 13% at 30k, and zero at full memory. C0b beats the Continuum-like C1 by 47% on the median.
- Kicks hurt: C2, C3 and C5 (prefix admission + kicks) are slower than C0b, because a kicked request recomputes
  its whole context. This is the main gap between Theorem D and practice.
- KV holding adds nothing on top of the index at these context sizes: C6 (soft TTL) and C7 (pins) ≈ C0b at 16k,
  and C5/C6 are about 4 s slower at full memory. H2 and H3 are not supported at this scale.
- The index makes the largest tasks wait: six-turn ReAct is 14% slower than under C0a, and its p90 does not
  improve (106 s vs 101 s). C1 dominates C0b on that class.

## 7. Next steps

1. **Isolate the index (H4).** Run C1s (task FCFS), an area-only rule and Autellix's rule on *stock* admission
   against C0b, at 16k, seeds 2–8.
2. **Aging.** Rule `zprime_age` (configs A1–A8): priority r_J + κ·Z′_J/w_J, fixed at release. A later task K
   overtakes J only if r_K − r_J < κ(Z′_J/w_J − Z′_K/w_K) ≤ κZ′_J/w_J, so overtaking is bounded; κ = 0 is task
   FCFS and κ → ∞ is Z′. Implemented and unit-tested (`test_aging_priority_bounds_overtaking`); not run on GPU.
   To run: `CAPS=1000 SEEDS="2 3 4 5 6 7 8" ROUNDS="A1 A2 A4 A8" scripts/cd_sweep.sh`, then compare with
   C0a/C0b/C1 by seed. Theory: extend Theorem D to this priority using the overtaking bound.
3. **Engine changes not implemented yet** (they target the two measured costs: kicks recompute, holding pays
   nothing):
   - **Swap instead of recompute** (stochastic_plan E5 / P5): route kicks and tool-wait evictions through
     vLLM's KV-offload connector (CPU memory), so resuming costs a transfer, not a prefill. In the model a swap
     is a timed delay, like a tool.
   - **Value-ordered eviction** (stochastic_plan E2): order the free-block queue by recompute saved per memory
     and expected wait, from client hints (tool-delay distribution in `extra_args`). Today only expired-TTL
     blocks move to the head. Safe for Theorem D by R5c.
   - **Online memory price η** (spec E5 / R5b): estimate η from the free fraction and use the R5b threshold for
     keep vs evict.
   - An admission rule without kicks that keeps a constant factor (theory question).
4. **Broaden** (H5): more rates and caps, a larger model, longer contexts and tool outputs (where holding and
   swapping should pay), and ALG / realized lower bound per run.

Dates: 1 and 2 by the presentation (12/1); 3 and 4 and the final report by 12/16.

Items 1 and 2 are now one sweep, and a predictor joins the plan: see §8.

## 8. Plan changes (2026-11-24)

### 8.1 Decisions

- **GPU: stay on RunPod with 4×A40.** AWS has no A40. A faster GPU would not shorten runs much, because
  runtime is set by the 90 s trace and the tool delays. It would also weaken the effect we measure: tasks hold KV
  for less time, so less queueing builds up at 1 task/s. And it would break comparability with the midterm
  numbers. Reconsider a bigger GPU (AWS or RunPod H100) only for item 4 of §7: a larger model and longer
  contexts, as a separate setting in the report.
- **Meeting feedback (Minlan, after the midterm) is on hold** until the midterm direction is finished:
  - find a new benchmark that breaks assumptions that other papers in the field hold;
  - handle looped agent tasks;
  - derive a new LLM-specific factor instead of summing terms.
  The predictor (§8.3) covers looped agents in part.

### 8.2 Sweep A: index ablation + aging (for the 12/1 presentation)

The workload is the midterm one (fixed-structure agents), at 16k (1000 blocks), seeds 2–8, on 4×A40. That way
the results compare directly with the midterm runs.

| Config | Rule | Admission | Question |
|---|---|---|---|
| C1s | task FCFS (Continuum's order, no pins) | stock | does task-level ordering alone explain the gain? |
| C2s | Autellix-like (`plas`) | stock | the midterm's C2 used kicks: unfair to Autellix |
| C2ps | LAMPS-like (`area`) | stock | same, for LAMPS |
| C8 | `gpu_work`: smallest estimated task first (prefill + decode only) | stock | do the memory terms of Z′ matter? |
| C9 | `zprime_nokick`: Z′ without the kick charge α(ℓ + L_max) | stock | the kick charge is 48–71% of Z′ at 16k, yet stock admission never kicks |
| A1, A2, A4, A8 | `zprime_age`, κ = 1, 2, 4, 8 | stock | does aging fix six-turn ReAct starvation, and at what cost? |
| C0a, C0b, C1 | reruns of the midterm baselines | stock | fill the idle GPUs of the last round and give same-host baselines |

- **Code, done 2026-11-24:**
  - rules `gpu_work` and `zprime_nokick` in `src/codesign/client.py`;
  - configs C2s, C2ps, C8 and C9 in `scripts/cd_configs.json`;
  - test `test_ablation_indices_drop_exactly_their_terms`;
  - `scripts/profile_batch.py` now also fits α, and `real_multiagent.py` reads α from the profile, falling back
    to 1.14e-4. Only needed on a new GPU.
- **Run:** first, a sanity check on the new pod: C0b, seed 2. It must match the midterm number within run-to-run
  noise. Then:
  `OUT=results/sweep_a CAPS=1000 SEEDS="2 3 4 5 6 7 8" ROUNDS="C1s C2s C2ps C8;C9 A1 A2 A4;A8 C0a C0b C1" scripts/cd_sweep.sh`.
  - 12 configs × 7 seeds = 84 runs, in 21 rounds of 4: about 2.5 h.
  - Results go to a new directory, so cells already in `results/sweep` are not skipped.
- **Sanity check, passed (2026-11-25):** C0b, seed 2, 16k, on the new pod (`3xyzijwgih02lp`, 2×A40, EU-SE-1):
  - 81 tasks; mean 36.0 s (midterm 36.3); median 24.4 s (25.9); p90 93.7 s (97.1).
  - Same vLLM 0.32.0, torch 2.13.0+cu130 and Qwen3-8B snapshot `b968826d` as the midterm.
- **Launched 2026-11-25, about 05:45 UTC, on 2 GPUs:**
  `ROUNDS="C1s C2s;C2ps C8;C9 A1;A2 A4;A8 C0a;C0b C1"`, 42 rounds, about 4–4.5 h. Output in
  `results/sweep_a` on the pod; log in `results/logs/sweep_a.log`.
- **Analysis:**
  - each config vs C0a and vs C0b, with seed-level paired bootstrap;
  - for aging, the six-turn ReAct mean and p90 against the overall median;
  - add the new configs to `scripts/dominance.py` CONFIGS.
  - `python scripts/analyze_sweep_a.py results/sweep_a --md results/sweep_a/table.md` prints the whole table:
    each config vs C0a and C0b, plus the ReAct-6 mean, p90 and paired change. Checked on the midterm data
    (`results/sweep`): it reproduces the midterm numbers (C0a 50.3/42.0, C0b 40.6/26.7, ReAct-6 −13.5 s).
- **Results (finished 2026-11-25, 09:17 UTC; all 84 runs, 653 tasks per config, no errors).** Full table in
  `results/sweep_a/table.md`. Seconds saved per task are paired by (seed, task), with 95% seed-level bootstrap CIs.

  | Config | Mean / p50 / p90 (s) | Saved vs C0a | Saved vs C0b | ReAct-6 mean / p90 (s) |
  |---|---|---|---|---|
  | C0a vLLM FCFS | 50.8 / 43.1 / 102.1 | – | −10.6 [−13.5, −7.7] | 98.9 / 130.0 |
  | **C0b Z′** | 40.2 / 26.1 / 104.0 | +10.6 [+7.7, +13.5] | – | 108.5 / 136.0 |
  | C9 Z′ without the kick term | 40.1 / 25.8 / 105.3 | +10.7 | +0.1 [−0.4, +0.7] (tie) | 108.1 / 133.9 |
  | C8 GPU work only | 41.3 / 26.7 / 107.1 | +9.6 | −1.1 [−1.7, −0.4] | 112.4 / 137.5 |
  | C1 Continuum-like | 53.9 / 50.0 / 96.0 | −3.1 | −13.8 | 80.6 / 114.0 |
  | C1s task FCFS | 52.3 / 49.4 / 91.4 | −1.5 [−3.2, +0.1] | −12.2 | 77.8 / 113.7 |
  | C2s Autellix-like (stock) | 53.7 / 28.3 / 123.0 | −2.9 [−6.5, +0.6] | −13.5 | 118.9 / 161.7 |
  | C2ps LAMPS-like (stock) | 58.9 / 41.3 / 128.4 | −8.0 | −18.7 | 105.4 / 144.9 |
  | A1 aging κ=1 | 49.6 / 44.4 / 90.2 | +1.2 | −9.4 | 85.5 / 118.8 |
  | A2 aging κ=2 | 45.3 / 37.2 / 89.6 | +5.5 | −5.1 | 86.8 / 119.0 |
  | A4 aging κ=4 | 42.7 / 30.1 / 96.9 | +8.1 | −2.5 [−3.8, −1.3] | 99.1 / 127.4 |
  | **A8 aging κ=8** | 39.2 / 26.8 / 96.4 | +11.6 [+9.0, +14.2] | **+1.0 [+0.1, +2.0]** | 99.8 / 125.1 |

  - **Same-host baselines match the midterm:** C0a 50.8 (midterm 50.3), C0b 40.2 (40.6).
  - **The kick charge is irrelevant on stock admission:** C9 ties C0b. This is expected, since stock vLLM never
    kicks. The memory terms are worth about 1 s per task (C8 vs C0b). The gain is size-aware task ordering.
  - **Task-level ordering alone gives nothing:** C1s ≈ C0a. So Continuum's gain at the median in the midterm was
    not its order.
  - **Fair baselines still lose by 13–19 s:** Autellix-like and LAMPS-like on stock admission (no kicks). C2s is
    far better than the midterm's preemptive C2 but keeps a heavy tail (p90 123 s).
  - **Aging is a tradeoff curve.**
    - κ=1–2 fixes the six-turn ReAct tail (−22 s on the ReAct-6 mean vs C0b) but costs 5–9 s on the overall mean.
    - **κ=8 beats plain Z′ on the mean (+1.0 s, CI excludes 0) and on the p90 (96.4 vs 104.0 s).** But it only
      partly fixes ReAct-6: still about 1 s behind FCFS.
    - Candidate default for the predictor runs: A8. Optionally try κ=4–8 there.
  - **Stochastic dominance:**
    `python scripts/dominance.py results/sweep_a results/sweep_a/dominance.json --configs sweep_a`. All tasks,
    simultaneous 95% band over p10–p90:
    - C0b is `better_part` vs C0a, C1, C1s, C2s, C2ps, A1 and A4: faster at some percentiles, never
      significantly slower.
    - C0b vs C8, C9 and A8: `none`, no significant difference at any percentile.
    - C0b vs A2: `crossing`.
    - A8 is `better_part` vs every config except C0b and C9.

### 8.3 Predictor (for the final report, 12/16)

**Goal.** Drop the assumption that the client is told each task's structure (shape and width) and token counts.
This is the weakest assumption behind Z′. The claim becomes: "the scheduler does not need to be told how long an
agent will run, and here is how much that costs." The current client becomes the **oracle** (an upper bound).

**Why the workload must change first.** In the current workload the told structure is exactly true:
- ReAct runs exactly `width` turns (`multiagent.py`, `for t in range(at.width)`);
- fan-out issues up to `width` searches.

A predictor would only learn the generator's numbers.

| Step | Work | Effort |
|---|---|---|
| P1 | **Self-terminating agents.** ReAct stops when the model answers (cap about 8 turns); the fan-out planner chooses 1–8 searches. A new preset in `real_multiagent.py`; tests on the fake backend. | ~1 day |
| P2 | **Predictor.** Per agent type (known to the framework), the empirical distribution of turns and per-call tokens, learned online from finished tasks (warm start from a short profiling run). Expected remaining Z′ from the task's progress; the priority is updated at every model call. The client already sends a priority per call, so the vLLM plug-in does not change. | ~1 day |
| P2b | **Gittins index (required, not optional).** Rank by a Gittins index over the same distributions: the policy the extension theory covers (Thm G/H/DR, chains). Prediction alone is not novel (LAMPS, Autellix, output-length predictors); a predictor feeding a policy with a guarantee is. | ~1 day |
| P3 | **Evaluation** on the new workload: oracle, predicted expected-Z′, Gittins, plus aging if A-configs help, against C0a and C1. About 6–8 configs × 7 seeds ≈ 50 runs on 4×A40, about 2 h. | ~0.5 day + GPU |
| P4 | **Theory and wording.** Theorem D assumes a priority fixed at release and known token counts, so it does not cover P2. Check whether Thm G/H/DR allow a **random number of nodes** (not just random sizes); if not, model a stopped agent as remaining nodes of size zero and check that the proofs go through. In this model both shapes are chains of LLM nodes (fan-out: plan → max of tool delays → final). | ~0.5 day |

**P1 status (2026-11-24): code done, CPU-tested, not yet run on GPU.**
- `AgentTask.adaptive`: the agent decides its own length, up to `width`.
  - ReAct: the step may write `DONE`, after at least one search; then the final call follows.
  - Fan-out: the planner is asked for 1 to `width` queries.
- `TaskResult.n_tools`: the realized number of tool calls, written to the tasks CSV.
- Preset `adaptive` in `real_multiagent.py`: the codesign mix with a cap of 8 for both shapes.
  `PRESET=adaptive scripts/cd_sweep.sh ...` selects it.
- `adaptive=False` leaves prompts, the trace and the behaviour byte-identical.
- Tests: `tests/test_adaptive_agents.py`.
- **First GPU check:** a short smoke run, to see how many turns and searches Qwen3-8B actually takes. If it
  almost always stops at 1 or almost never stops, the prompts need tuning before P3. A predictor is only
  interesting if lengths vary.
- **Smoke run (2026-11-25, pod `3xyzijwgih02lp`, 2×A40 EU-SE-1; C0b, seed 2, 16k, `PRESET=adaptive`):**
  - Fan-out varies well. Searches per task (n_tools): 1: 3, 3: 16, 4: 11, 5: 10. F1 0.667; final prompt about
    3.7k tokens.
  - **ReAct stops too early.** n_tools: 1: 35, 2: 5, 5: 1 (41 tasks). F1 0.454.
  - With tasks this short, KV pressure disappears: mean latency 11.3 s vs 36.0 s for the fixed workload.
  - **Prompt tuning (2026-11-25):** three system-prompt variants, same seed. Script:
    `scratch_probe/probe_react.py` on the pod, not in the repo. ReAct searches per task (41 tasks each):

    | Variant | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | ReAct F1 | Mean latency (s) |
    |---|---|---|---|---|---|---|---|---|---|---|
    | original ("DONE if enough") | 35 | 5 | | | 1 | | | | 0.454 | 11.3 |
    | v1 ("needs several searches") | 22 | 14 | 4 | 1 | | | | | 0.471 | 12.8 |
    | v2 ("check for the final answer; search intermediate entities") | 19 | 19 | 1 | | | 1 | 1 | | 0.613 | 15.0 |
    | **v3** (v2 plus "answer usually depends on an intermediate entity") | 14 | 18 | 4 | | 2 | | 1 | 2 | 0.551 | 17.1 |

    - **Adopted v3** as `REACT_AUTO_SYSTEM`: it has the widest length distribution, which is the point for a
      predictor. Its F1 is within noise of v2 at n = 41.
    - At 1 task/s there is little pressure. v2 at 2.5 tasks/s: mean 64 s, p90 133 s.
  - **P3 launched (2026-11-25, about 10:00 UTC):**
    `PRESET=adaptive OUT=results/p3 CAPS=1000 SEEDS="2 3 4" RATE=2.0 ROUNDS="Pz Pg;C0a C0b;C1 A8"`.
    - Only 3 seeds because the RunPod balance was about $4. Seeds 5–8 after a top-up.
    - C0b here is the "cap" arm: Z′ computed at width 8.
    - **Bug found in seed 2: Pg errored on 2 of 185 tasks** (`OverflowError: float infinity`).
      - Cause: progress was counted as every `] search("` in the prompt, so it could exceed the cap of 8. No
        length in the distribution was then long enough, and the Gittins minimum stayed at infinity. A likely
        trigger is a query written in the log's own `[cN] search(...)` format; that is unconfirmed, because the
        queries are not logged.
      - Fixed in `client.py`:
        - `searches_done` counts only blocks that start a line and clamps the count to the cap;
        - Gittins falls back to the expected remaining cost if its index is not finite;
        - new test `test_progress_count_ignores_echoed_blocks_and_is_capped`.
      - The seed-2 Pz and Pg results were moved to `results/p3_bug_s2` on the pod and are rerun after the sweep.
  - **P3 results (2026-11-25; seeds 2–4, 553 tasks per config, no errors after the fix).**
    - Run `python scripts/analyze_p3.py results/p3 --md results/p3/table.md` from `scripts/`.
    - The class columns give the mean latency by realized length, taken from the C0a run of the same seed.

    | Config | Mean / p50 / p90 (s) | Saved vs C0a | Saved vs C0b (cap) | Fan-out 1–3 | Fan-out 4+ | ReAct 1 | ReAct 2 | ReAct 3+ |
    |---|---|---|---|---|---|---|---|---|
    | C0a FCFS | 62.5 / 57.2 / 116.4 | – | −0.9 [−3.8, +2.1] | 40.8 | 51.0 | 47.9 | 78.1 | 116.4 |
    | C0b Z′ at the cap | 61.5 / 34.9 / 125.5 | +0.9 | – | 20.8 | 27.1 | 72.9 | 97.0 | 135.3 |
    | C1 Continuum-like | 63.9 / 60.6 / 110.8 | −1.4 | −2.3 | 55.9 | 62.9 | 55.1 | 69.1 | 78.4 |
    | A8 cap + aging κ=8 | 58.9 / 35.8 / 121.8 | +3.5 | +2.6 [+0.1, +5.7] | 24.2 | 28.9 | 79.7 | 92.0 | 100.3 |
    | **Pz expected remaining Z′** | **45.8 / 29.6 / 106.0** | **+16.7 [+13.1, +20.8]** | **+15.8 [+12.8, +18.9]** | 19.9 | 25.9 | 32.9 | 71.2 | 109.2 |
    | Pg Gittins | 52.4 / 31.2 / 125.0 | +10.1 [+4.7, +15.8] | +9.2 [+3.4, +15.6] | 20.1 | 26.6 | 50.0 | 79.6 | 124.9 |

    - **Without the length, Z′ loses its gain:** the cap index ties FCFS (+0.9 s, CI includes 0). It ranks every
      ReAct task as an 8-search task, and short ReAct tasks wait behind fan-out (ReAct-1: 72.9 s vs 47.9 s under
      FCFS).
    - **The learned predictor restores and exceeds the fixed-workload gain:** Pz saves 16.7 s per task vs FCFS.
      Most of the gain is on short ReAct tasks (32.9 s). Stochastic dominance: Pz and Pg are `better_part` vs
      every baseline (never significantly slower at any percentile); Pz vs Pg is `none`.
    - **Gittins is behind expected-remaining on the mean** (52.4 vs 45.8 s, not significant by dominance) and has
      a worse p90.
      - A possible cause, not checked: with the quantum "the next j model calls", a ReAct task at the start looks
        cheap per unit of finishing probability. It then loses its rank as it runs, which churns its KV.
      - Worth a look before the report: the theory backs Gittins, not Pz.
    - **Gittins diagnosis (2026-11-25, CPU only). In this workload Gittins and Pz are almost the same policy;
      the measured gap looks like run-to-run noise.**
      - **The index values barely differ.** On the measured length distributions (ReAct mostly 1–2 searches,
        3% at the cap of 8; fan-out mostly 3–5), the two indices are identical for fan-out tasks (N is known
        after the plan) and for every final call. Gittins is 3–8% lower only on ReAct search steps 0–3.
      - **Order is what vLLM uses, and it almost never differs.** Replaying each Pg run's online learning in
        completion order (priorities in integer ms, as sent): 423 of 140,668 pairwise orderings flip (0.3%), all
        between two ReAct requests. Fan-out vs ReAct never flips. The flips don't line up with the gap: seed 3
        has the most flips and the smallest gap.
      - **Pg is slower even before the two rules can differ.** In seeds 2 and 4 it is slower in almost every
        15-second arrival window. That includes the first window, which arrives before any task has finished,
        when both rules give identical priorities.
      - **The runs differ in how much work they do.** About 9–10% of ReAct tasks make a different number of
        searches in any two runs (batch-dependent numerics). At 2 tasks/s, near saturation, that shifts the run
        mean by many seconds.

        | Seed | Pg − Pz latency (s) | ReAct Σn² Pz / Pg | Long ReAct (≥6) Pz / Pg |
        |---|---|---|---|
        | 2 | +6.3 | 559 / 643 | 4 / 6 |
        | 3 | +0.6 | 750 / 775 | 6 / 6 |
        | 4 | +13.8 | 462 / 598 | 3 / 5 |

      - **Repeat noise.** The seed-2 runs before the fix are near-repeats: Pz 40.9 vs 40.1 s, Pg 43.3 vs 46.4 s.
      - **Not fully ruled out.** Pg was slower in all 4 Pz/Pg pairs, including the pre-fix one (sign test
        p ≈ 0.06), so a small systematic effect is possible.
      - **GPU position is a confound in every P3 pair.** Pz, C0a and C1 always ran on GPU 0; Pg, C0b and A8 on
        GPU 1. Per-task length agreement is the same within a GPU as across GPUs (0.91 vs 0.90), so the outputs
        don't depend on the GPU. But a speed difference between the two GPUs can't be ruled out from these
        logs.
      - **What this means for the paper:**
        - We can't claim Pz beats Gittins.
        - Gittins can only beat expected-remaining work when the length distribution has high variance. Here
          97% of ReAct tasks finish within 4 searches.
        - The 16.7 s gain of Pz over FCFS is well above the noise (14–20 s in every seed, same GPU).
      - **Fixes before more GPU runs:**
        1. Alternate the GPU assignment by seed in `cd_sweep.sh`.
        2. A **length-replay mode**: record each task's N from a reference run (P3's C0a runs give it for seeds
           2–4) and make the agent stop at exactly that N. Every config then does the same work, which removes
           this noise source. The same record gives the **oracle arm** (priority from the true N).
        3. More seeds.
        4. To show where Gittins should win, a high-variance length mix (e.g. ReAct either 1 or 8). Check it
           first on CPU, with the engine simulator.
    - **Done (2026-11-25):**
      - **GPU rotation:** `cd_sweep.sh` reverses each round's GPU order on odd seeds (`ROTATE=0` turns it off).
      - **Length replay:** `AgentTask.forced_n` makes the agent do exactly N searches with the same call pattern
        as a natural run of that length. ReAct: N search steps, then one more step that plays the DONE step (none
        at the cap), then the final call. Fan-out: the plan is truncated or padded to N.
      - **Preset `replay`:** reads N per task from `results/p3/kv1000/s<seed>/tasks_*_C0a.csv`.
      - **Oracle:** rule `oracle`, config `Po`. It is told N (a point mass) and is otherwise zpred.
      - **Tests:** 4 new ones in `tests/test_adaptive_agents.py`.
    - **CPU simulator test: `scripts/sim_gittins.py` (2026-11-25).**
      - Setup: `engine_sim` (continuous batching, priority admission, 16k KV in tokens, **no prefix caching**);
        real HotpotQA tasks; lengths imposed with `forced_n` from a mix. 10 seeds × 6 rules × 3 ReAct length
        mixes, at 2.0 and 2.5 tasks/s. Fan-out lengths come from P3.
      - Output: `results/sim_gittins/summary_r*.json`. Seconds saved vs zpred (95% seed-bootstrap CI):

      | Mix (ReAct searches) | Rate | Gittins | Oracle | Autellix-like (plas) | Cap Z′ | FCFS |
      |---|---|---|---|---|---|---|
      | measured (97% ≤ 4) | 2.0 | −0.0 [−0.8, +0.8] | +4.1 | −13.9 | −5.2 | −8.7 |
      | bimodal (80% 1, 20% 8) | 2.0 | +0.0 [−0.6, +0.8] | +2.6 | −1.7 | −10.0 | −14.8 |
      | spread (1/2/4/8: 30/20/20/30) | 2.0 | −0.7 [−2.2, +0.8] | +10.7 | −20.4 | −16.3 | −28.2 |
      | measured | 2.5 | +0.4 [−0.3, +1.2] | +7.6 | −23.1 | −7.0 | −13.2 |
      | bimodal | 2.5 | +0.9 [+0.1, +1.8] | +6.0 | −2.9 | −11.8 | −18.7 |
      | spread | 2.5 | −0.2 [−2.0, +1.5] | +16.1 | −31.5 | −18.7 | −35.7 |

      - **Gittins ties zpred in every mix**, including the bimodal one, which should favour it most (at most
        +0.9 s). The GPU result (a tie, up to noise) is not specific to our length law.
        - Likely reason (not proven): both rules condition on progress, and the decisions that matter are
          between task types.
        - For the paper: "Gittins, the policy with the guarantee, matches the heuristic." That is not "Gittins
          wins".
      - **The oracle beats zpred by 2.6–16 s.** There is headroom for a better predictor (per question, not per
          agent type).
      - **The Autellix-like rule (plas) loses to zpred in every mix.**
        - It is even worse than FCFS on the measured mix (−5 to −10 s vs FCFS): least-attained-service sends
          multi-step ReAct tasks to the back.
        - It is closest on the bimodal mix (−1.7 to −2.9 s).
        - This is a CPU preview only. The GPU test (C2s on the adaptive workload) still decides it, because the
          simulator has no prefix caching.
      - **The cap index (zprime at width 8) beats FCFS here** (+3.5 to +17 s). On the GPU it tied FCFS. The
        simulator is not calibrated for absolute gaps; use it for orderings.
    - **Caveats.** Only 3 seeds. The fixed and adaptive workloads are not comparable (different prompts, rate 2.0
      vs 1.0). There is no oracle arm yet.
    - **GPU cost:** about $2.8 for the prompt probes plus P3. Pod `3xyzijwgih02lp` was stopped after P3; RunPod
      balance $3.07.
- With `width` = 8, today's client ranks each adaptive task by its cap. That "cap" index is a natural third
  arm for P3: a worst-case bound, valid under the theory's "upper-bounded and reserved" assumption.

**P2/P2b status (2026-11-25): code done, CPU-tested, not yet run on GPU.**

New rules in `src/codesign/client.py`; the vLLM plug-in is unchanged.
- `zpred`: the expected remaining Z′.
- `gittins`: min over j of E[Z′ of the next j model calls] / P(the task finishes within them).

How they work:
- **Distribution:** per agent type, over the length N (searches). It starts as a uniform prior over 1..width;
  `prior` sets pseudo-counts instead, e.g. from a held-out seed. Counts are updated online: each final call
  reveals N.
- **Progress:** counted from the prompt (the `] search("` markers). After the fan-out plan, N is known exactly.
- **Node costs:** `adaptive_nodes` gives the per-node Z′ terms. ReAct with n < cap has n search steps, one DONE
  step, then the final call.
- **Non-adaptive tasks:** both rules reduce to the remaining Z′.
- **Configs:** `Pz` (zpred) and `Pg` (gittins). For P3, run with `PRESET=adaptive` alongside C0a (FCFS), C0b
  (the cap index: Z′ at width 8) and C1.
- **Tests:** in `tests/test_adaptive_agents.py`.
  - Known structure: the rules equal the remaining Z′.
  - A point-mass prior reproduces the known length.
  - Gittins ≤ zpred.
  - Online learning records one length per task.

**Still open.**
- An oracle arm needs N before the task runs. Option: record each question's N from a C0a run of the same seed
  (temperature 0, so lengths should mostly repeat) and feed it as a per-task prior.
- P4: does the theory allow a random number of nodes?

**Risks.**
- Priorities that track remaining work can push long tasks further back as they run, so include aging (needs
  Sweep A's result).
- The predictor is simple: per-type distributions, not a model of the question text. Say so.
- The report will have two settings: fixed-structure agents (midterm plus Sweep A) and self-terminating agents
  (predictor). Results across the two are not comparable.

### 8.4 Order

1. Plan written down (this section).
2. P1 (local, CPU). In parallel: RunPod 4×A40 pod; sanity run; Sweep A.
3. Analyze Sweep A, then the presentation slides (12/1).
4. P2, P2b, P4; then P3 on GPU.
5. Then the remaining items of §7: item 3 (swap instead of recompute) and item 4 (broaden). Then the final
   report (12/16).

### 8.5 Finish this direction before the professor's feedback (decided 2026-11-25)

The user's decision: run every test in this direction, and complete the direction, before turning to the
meeting feedback (new benchmark, looped tasks, new LLM-specific factor). Slides come after the tests.

| # | Test | Where | Status |
|---|---|---|---|
| T1 | Autellix-like (C2s) on the natural adaptive workload, seeds 2–8: does an unknown-length scheduler match our predictor? This decides the headline. | GPU, batch 2 step 1 | **done: no, Pz beats it by 8 s** (below) |
| T2 | P3 v2 with length replay, 7 seeds: C0a, C0b (cap), C1, C2s, Pz, Pg, Po (oracle), A8; GPU rotation | GPU, step 2 | **done** (below) |
| T3 | Memory terms under a tighter cap (800 blocks = 12.8k tokens; fixed workload; C0b, C8, C9, C0a; 5 seeds) | GPU, step 3 | **done: still no effect** (below) |
| T4 | Gittins vs zpred on high-variance length laws | CPU sim | **done: tie** (§8.3) |
| T5 | P4: do Thm G/H/DR cover a random number of nodes? | CPU, theory | **done for Thm G** (below); H/DR open |

- **GPU batch 2:** `scripts/cd_batch2.sh`, about 4.5 h on 2×A40, roughly $6 including setup.
  - Steps to launch:
    1. Create a pod and copy over the code, `results/calibration/batch_profile.json` and `results/p3/`.
    2. Run `scripts/pod_setup.sh`.
    3. Run `nohup scripts/cd_batch2.sh > results/logs/batch2.log 2>&1 &`.
  - Analysis:
    - T1, T2: `python scripts/analyze_p3.py results/p3r` (and `results/p3` for C2s natural).
    - T3: `analyze_sweep_a.py results/sweep_a --kv kv800`, pointed at `results/sweep_m`.
- **Ran 2026-11-26** on the old pod `3xyzijwgih02lp` (same 2×A40 host as Sweep A/P3; it restarted once its
  host's GPUs freed up). Rounds took about 5 min, not 7.5. Earlier blocker, kept for the record:
- **Blocked (2026-11-25):**
  - No A40 stock: the 2×A40 create failed; 1× and 2×, secure and community, all show NONE.
  - The RTX A6000 shows NONE too.
  - The old pod `3xyzijwgih02lp` cannot restart (its host's GPUs are taken).
  - Balance $3.07: top up about $10 before batch 2.
- 800 blocks rather than 750 because vLLM needs the KV cache to hold one `MAXLEN` = 12288-token sequence.
  750 blocks = 12,000 tokens, which is too small.

**T5 / P4 result (2026-11-25).** Details in `docs/stochastic_theory_ext.md` §2.1.
- **Theorem G (the Gittins 2-approximation) holds for a random number of nodes.** A stop decision revealed at
  the end of a node keeps the task a finite-state Markov work process, and G1–G3 use nothing more.
- Implementation: `PTask.stop`. Checks: `tests/test_random_node_count.py`, 8 tests. They include the full 2×
  bound against a new exact preemptive DP (worst 1.06) and G3 on more than 1500 realizations.
- **A separating instance:** Gittins = OPT = 31.5, expected-remaining (zpred) = 33, fixed priority = 36.
  - Fixed priority is our cap index; it tied FCFS on the GPU. Updating the index is what matters, as on the GPU.
  - Gittins is the policy with the guarantee. zpred has none and can be strictly worse, though it tied Gittins
    in every GPU and simulator test.
- **Still open:**
  - Thm H/DR (engine with KV memory) with a random node count;
  - the guarantee assumes the true law, while the client learns it online;
  - the client stops its Gittins quanta only at call boundaries.

**T1 / T2 results (2026-11-26).** Tables: `results/p3r/table.md` (replay) and `results/p3/table_b2.md` (natural).
Seconds saved per task, paired by (seed, task), seed-level bootstrap 95% CI, * = CI excludes 0.

T1, natural workload (each run picks its own lengths), 7 seeds:
- Autellix-like (C2s) beats FCFS (C0a) on 7 of 7 seeds: +9.1 [+4.5, +14.3]*.
- The CPU simulator had predicted the opposite (PLAS lost to FCFS on the measured mix). The simulator has no
  prefix caching, so it cannot judge this baseline; say so wherever the simulator results appear.

T2, length replay (every config does identical work per seed; checked: 0 of 185 tasks off their reference
length on seed 2), 7 seeds, 1302 tasks per config:

| config | mean (s) | p90 (s) | vs C0a | vs C0b |
|---|---|---|---|---|
| C0a FCFS | 68.7 | 128.9 | – | −6.0* |
| C0b Z′ at the cap | 62.7 | 130.3 | +6.0* | – |
| C1 Continuum-like | 69.7 | 120.9 | −1.1 | −7.0* |
| C2s Autellix-like | 59.5 | 133.2 | +9.2* | +3.2 |
| A8 cap Z′ + aging | 60.8 | 126.5 | +7.8* | +1.9* |
| **Pz expected remaining Z′** | **51.4** | 121.3 | **+17.2*** | +11.3* |
| Pg Gittins | 52.2 | 124.4 | +16.4* | +10.4* |
| Po oracle | 48.0 | 117.8 | +20.6* | +14.6* |

Head-to-head:
- Pz vs C2s: +8.1 [+4.9, +11.2]*; Pz is ahead on all 7 seeds.
- Pz vs Pg: +0.8 [−1.1, +3.3], a tie.
- The P3 gap (6.6 s) was length noise plus GPU position.
- Po vs Pz: +3.4 [+1.3, +5.2]*.
  - The learned length law gets 17.2 of the oracle's 20.6 s (83%).
  - The remaining gap is mostly ReAct-1 tasks: 29.7 s for Pz vs 16.0 s for Po. Our predictor cannot tell a 1-call ReAct
    task from a longer one at release; Autellix-like gets them out early (15.9 s) by favoring tasks with
    little service so far.

GPU position (rotation by seed parity):
- Three of the four config pairs suggest GPU 1 is 1.7–3.3 s slower; the fourth suggests the opposite.
- With 4 even and 3 odd seeds the pooled comparisons are almost balanced.
- It explains the even-seed Pg deficits (seed 4: +6.8 s).

Headline for the report:
- Agent tasks do not announce their length.
- An index with a learned length distribution recovers 83% of the oracle's gain.
- It beats a length-agnostic scheduler (Autellix-like) by 8 s per task.
- Gittins (the policy with the guarantee, Thm G) ties it in practice.

**T3 result (2026-11-26).** Table: `results/sweep_m/table.md`. Fixed workload, 800 blocks, 5 seeds, 465 tasks
per config:
- C0b (Z′) 45.5 s vs C0a (FCFS) 58.6 s: +13.1 [+10.2, +16.1]*. That is larger than the +10.6 at 1000 blocks.
- The memory terms still do nothing:
  - GPU-work-only (C8) vs C0b: +0.7 [−0.1, +1.4].
  - No kick term (C9) vs C0b: +0.5 [−0.5, +1.4].
- Why: vLLM's own preemptions (`alloc_preempts`) are only 7–15 per config summed over 5 runs (about 3000
  scheduler steps per run), the same order as at 1000 blocks. The cap that vLLM allows (one 12288-token sequence)
  never pushes the engine into real memory pressure, so the terms that price memory have nothing to act on.
- Note: the engine-side `kicks` counter is 0 in every run of every sweep. That is expected. It counts preemptions
  by the co-designed engine, and every config here runs stock admission (`engine: {}`). It is not the index's
  kick term.

Consequence for the report:
- The memory terms are untested rather than refuted.
- Testing them needs either a cap below one MAXLEN sequence (a shorter MAXLEN) or the co-designed engine.
- This connects to the professor's feedback: a benchmark that breaks other papers' assumptions, i.e., one where
  memory actually binds.

All of T1–T5 are now done except Thm H/DR with a random node count (theory, open).
Batch 2 cost $5.09 by the balance ($17.07 → $11.98): 4 h 01 min of 2×A40 at $1.18/hr, setup included.


### 8.6 Midterm promises, final push (decided 2026-11-26; target: done by Sat 11/28)

The midterm report (`report/main.tex`, "Remaining Challenges and Plan") promised four items. Status:

| Item | Promise | Status |
|---|---|---|
| 1 | Isolate the index: smallest-task-first, no-kick, Autellix, LAMPS-like on stock admission | **done** (Sweep A, §8.2) |
| 2 | Aging r + γZ′: implement, pick γ on the testbed | **done** (A1–A8; γ=8) |
| 2 | Extend the memory theorem to aging via the overtaking bound | **done**: `docs/aging_theory.md` (below) |
| 3a | Swap KV to CPU instead of recomputing on preemption | **done**: vLLM native CPU offload; C3x beats C3 by 10.6 s* and is the best config (below) |
| 3b | Evict kept KV by value, not LRU | dropped (see below) |
| 3c | Price memory online from free memory | dropped (see below) |
| 3 | Theory: an admission rule without preemption with a constant factor | open (not attempted) |
| 4 | More memory sizes | done: 16k/24k/30k/full (midterm), 16k and 12.8k (§8.5) |
| 4 | More arrival rates | **done**: replay at 1.0/1.5/2.0; the gain grows with load (below) |
| 4 | Longer contexts and tool outputs, where memory should matter | **done**: long outputs; Z′ beats GPU-work-only by 17.3 s* (below) |
| 4 | Ratio to the lower bound on OPT | **done**: `results/opt_ratio/` (below) |
| 4 | A larger model | dropped: budget ($4.43 left after batch 3); stated as a limitation |

**Aging on the predictor (new rule `zpred_age`, configs Pa4, Pa8, Pa16; results below: κ=16 keeps the gain and fixes the tail).** Priority = r_J + κ·(zpred index),
recomputed at every call. Tests: `test_predictor_aging_interpolates_and_bounds_overtaking`. GPU: batch 3 step 3 (the
replay workload, 7 seeds, with Pz rerun on the same host).

**Long-output workload (`--preset longout`).**
- The workload: the co-design mix (fan-out 2/4/8, ReAct 2/4/6) plus "report" agents: plan, 2 or 4 searches, then a
  final report of exactly 768 tokens (vLLM `min_tokens = max_tokens`, so token counts are known at release, as the
  theory assumes).
- Why this workload: in every earlier workload, outputs are 48–128 tokens. The memory-time term aX·l⁺/M of Z′ is then
  small and tracks context size, which GPU work already captures, so the memory terms could not matter (Sweep A, T3).
  A report task has little GPU work, because batched decode is cheap, but it holds 2.5–4.5k tokens of KV for about
  25 s of decoding.
- Effect on the rankings: GPU-work-only (C8) ranks a report task before a 6-turn ReAct or an 8-way fan-out; Z′
  ranks it after them. Test: `tests/test_longout.py`.
- Rate 0.45 tasks/s: a pilot at 0.6 (seed 2) was overloaded, with FCFS at mean 141.8 s and median 154 s.
- GPU: batch 3 step 1 (C0a, C0b, C8, C9, C2s, A8; 5 seeds; `results/longout`).

**Swap-based preemption.**
- vLLM 0.32 has native CPU KV offloading (`--kv-offloading-backend native --kv-offloading-size 16`). Blocks of a
  preempted or evicted request are copied to CPU memory and loaded back on the next prefix hit instead of being
  recomputed.
- This is promise 3a without custom engine code. It also serves as KV retention across tool waits.
- Configs: `serve_args` in `cd_configs.json`, read by `cd_serve.sh`. C3x is Thm D's admission (prefix + kicks) plus
  offload; C0bx is the index on stock admission plus offload.
- Pilot (long-output workload, rate 0.6, seed 2): runs cleanly with our scheduler. C3x had 102 kicks, mean 57.3 s.
- GPU: batch 3 step 2.

**Why 3b and 3c were dropped.**
- KV holding added nothing at our scale: C6 and C7 ≈ C0b at the midterm.
- vLLM preempts only 2–5 times per run (§8.5 T3).
- Offloading to CPU (3a) already makes eviction cheap.
- If the long-output runs show memory binding, 3b and 3c are the next step; the report states this.

**Aging theorem (`docs/aging_theory.md`, `src/codesign/aging_theory.py`, `tests/test_aging_theory.py`, 7 tests).**
- **No constant ratio for a fixed γ (Prop AG5).** k large tasks at time 0, then k² small ones just after the
  overtaking window closes: ALG_age/OPT ≥ (2k+1)/(3(2γ+1)).
  - The family refutes Thm D's bound applied verbatim to aging, and refutes a (1 + 1/γ) factor on the Smith term.
  - Both refutations are checked exactly.
- **Thm AG4: Thm D's bound plus an excess term.** The excess is min{(EΓ−1)λS, (EN/γ)·Σw(r − r_min)}.
  - The second branch shrinks like 1/γ. γ→∞ recovers Thm D exactly; γ=0 (task FCFS) gives at most 1 + β_cp + 2λR.
  - Proof changes: Lemma D1 never used Smith's rule, so it holds as is, restricted to tasks alive while J is (one new
    charging step for recomputation pending at release). Step 3 (Smith) is replaced by a pair argument: the
    overtaking bound turns each inverted pair's excess into release-date terms.
- **Thm AG2: no starvation.** C_J ≤ T_J, an explicit recursion. Under the index a stream starves a large task (C_J up
  to 171 in the check); under aging C_J ≤ 40 for every stream length.
- **Open:** an a priori bound on E[N] under a stochastic load; the γ→0 dependence; `zpred_age`, whose priority
  changes after release, so AG1 does not cover it.

**ALG / LB on OPT (`scripts/opt_ratio.py`, `results/opt_ratio/README.md`, `tests/test_opt_ratio.py`, 7 tests).**
- The bound: Thm D's preload-aware critical-path bound (L1⁰) with expected lags, maxed with the SRPT and open-shop
  load bounds. The critical path binds in every seed.
- Total latency over the bound:
  - Fixed workload (Sweep A): C0b 3.38, C0a 4.27, C2s 4.52, A8 3.29.
  - Replay workload: Pz 6.27, Po 5.85, C2s 7.25, C0a 8.37.
- On Thm D's own objective ΣC: 1.50 (C0b) and 1.80 (Pz). The proven constants are 51.4 and 147.
- Most of the gap is the bound's looseness. The per-task best over all configs is already 2.57× (fixed workload), and
  the logs lack decode lengths and realized tool lags. Logging per-call token counts and injected delays would make
  the bound exact per run.

**Results: long outputs and swap preemption (batch 3 steps 1–2, 2026-11-27).**
- Setup: new pod `ec8758787yq6mc` (2×A40, CA-MTL-1); longout preset, 16k KV, 0.45 tasks/s, seeds 2–6, 201 tasks
  per config.
- Table: `results/longout/table.md`. Seconds saved per task, paired, seed-level bootstrap 95% CI.

| config | mean (s) | p90 (s) | report tasks (s) | other tasks (s) | vs C0a | vs C0b |
|---|---|---|---|---|---|---|
| C0a FCFS | 87.1 | 153.6 | 88.4 | 86.5 | – | −21.7* |
| C8 GPU work only | 82.7 | 175.4 | 84.2 | 81.9 | +4.4 | −17.3* |
| C2s Autellix-like | 86.6 | 169.4 | 91.0 | 84.4 | +0.5 | −21.2* |
| C9 Z′ w/o kick | 69.0 | 143.0 | 108.6 | 50.2 | +18.0* | −3.6 |
| A8 Z′ + aging κ=8 | 71.9 | 150.1 | 101.6 | 57.7 | +15.2* | −6.5 |
| **C0b Z′ (stock admission)** | 65.4 | 132.4 | 99.2 | 49.2 | +21.7* | – |
| C0bx C0b + CPU offload | 60.8 | 142.4 | 91.7 | 46.1 | +26.3* | +4.6 |
| C3 Thm D admission (prefix + kicks) | 58.8 | 155.0 | 125.0 | 27.1 | +28.3* | +6.6 |
| **C3x C3 + CPU offload** | **48.2** | 132.4 | 100.7 | 23.1 | **+38.9*** | **+17.2*** |

**The memory terms matter once outputs are long.**
- C0b vs C8: +17.3 [+8.8, +27.2]*. GPU-work-only runs the report tasks early; they then hold memory for their whole
  decode and block everyone else.
- This is the evidence Sweep A and T3 could not give: there, every output was short.
- The kick term still adds nothing: C0b vs C9 +3.6 [−3.4, +11.1].
- Autellix-like is no better than FCFS here: C0b vs C2s +21.2*.

**Swap preemption fixes kicks.** This reverses the midterm's main negative result.
- C3x vs C3: +10.6 [+7.8, +13.6]*. At the midterm, kicks hurt because a kicked request recomputed its whole
  context; with CPU offloading they load it back instead.
- **The full co-design (Thm D's admission + CPU offload) is the best config:** 48.2 s vs 87.1 s FCFS (−45%), +17.2*
  vs the index on stock admission, +12.6 [+5.2, +20.3]* vs the index plus offload.
- Offload alone on stock admission helps less: C0bx vs C0b +4.6 [−0.4, +9.5].
- Kicks: 258 (C3) and 384 (C3x) over 5 runs.
- Who pays: report tasks are slower than under FCFS (100.7 vs 88.4 s, and 125 s under C3); everything else finishes in
  23 s instead of 87 s. Aging would bound the wait; A8 here only uses stock admission.
- Caveat: one load level (0.45/s) and one host. The pilot at 0.6/s (seed 2) showed the same order (C3x 57 s vs FCFS
  142 s).

**Results: aging on the predictor (batch 3 step 3; replay workload, 7 seeds, new host).** Table: `results/p3a/table.md`.

| config | mean (s) | p90 (s) | ReAct 3+ (s) | vs Pz |
|---|---|---|---|---|
| Pz | 49.6 | 118.1 | 128.2 | – |
| Pa16 (κ=16) | 51.5 | **107.1** | 118.6 | −1.9 [−3.4, −0.3]* |
| Pa8 | 55.3 | 116.3 | 110.3 | −5.6 [−7.7, −3.6]* |
| Pa4 | 58.7 | 110.1 | 96.7 | −9.1 [−12.6, −5.9]* |

- κ is a dial from the predictor's mean to fairness for long tasks.
- κ=16 costs 1.9 s of mean (about 11% of Pz's gain over FCFS). It cuts p90 by 11 s, and long ReAct tasks then beat
  FCFS: 118.6 s vs 125.8 s for C0a on the old host.
- Pz on this host is 49.6 s vs 51.4 s on the old host, so the result replicates across hosts.
- Theory: `zpred_age` changes priority after release, so Lemma AG1 does not cover it (open; docs/aging_theory.md §7).

**Results: arrival-rate sweep (batch 3 step 4; replay workload, seeds 2–5 at 1.0 and 1.5/s).**
- The same tasks as rate 2.0, spread out. Table: `results/p3r_rate_table.md`. Rate 2.0 is the T2 run (7 seeds, old host).

| rate (tasks/s) | FCFS mean (s) | Autellix-like | Pz | Oracle | Pz vs FCFS | Pz vs Autellix-like | Oracle vs Pz |
|---|---|---|---|---|---|---|---|
| 1.0 | 24.2 | 21.1 | 21.6 | 20.7 | +2.5* | −0.6 [−2.3, +0.9] | +0.9 [−0.1, +1.9] |
| 1.5 | 43.5 | 37.1 | 33.5 | 32.1 | +10.0* | +3.6 [−0.7, +7.7] | +1.4 [−0.9, +3.6] |
| 2.0 | 68.7 | 59.5 | 51.4 | 48.0 | +17.2* | +8.1 [+4.9, +11.2]* | +3.4 [+1.3, +5.2]* |

- Scheduling matters in proportion to queueing. At 1.0/s every rule is within 3.5 s of FCFS.
- Pz's lead over Autellix-like grows with load: −0.6 → +3.6 → +8.1 s. It is significant only at 2.0/s.
- At 1.5/s, Autellix-like has the worst p90 (91.5 s vs FCFS 77.1 s). Pz's p90 is the best of the three non-oracle rules
  (69.2 s).
- Caveat: rates 1.0/1.5 ran on the new host and 2.0 on the old one. Pz replicated across hosts at 2.0/s
  (51.4 vs 49.6 s).

**Batch 3 status: complete** (`BATCH3_EXIT 08:02:42` UTC, no failed cells).
- Pod `ec8758787yq6mc` is stopped (`EXITED`, read back 2026-11-27); its 60 GB disk bills at the stopped rate.
- Balance $4.43, down from $11.98 (compute ~4.6 h × $1.18 plus both pods' disks).
