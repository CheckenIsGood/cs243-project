# Aging priority on the Theorem D engine

This extends Theorem D of `docs/stochastic_theory.md` (cited as **[base]**; Theorem D is the report's
Theorem `thm:kv`) from the index order to the aging priority promised in the report (Sec. "Remaining Challenges
and Plan", item 2).

- Code: `src/codesign/aging_theory.py`. It imports the exact simulator and bounds of `codesign.stochastic_theory`
  and changes nothing there.
- Machine checks: `tests/test_aging_theory.py`, cited as **[AG: name]** (without the `test_` prefix). There are
  7 tests, about 18 s in total. All arithmetic is exact (Fractions) and every seed is fixed.

## 0. Results at a glance

Notation is as in [base] §1.3 and §4. Task J has release r_J, weight w_J and the index Z′_J, all fixed at
release. Write ρ_J = Z′_J / w_J. The **aging priority** is π_J = r_J + γ·ρ_J, smaller first, with ties broken by
task id. γ = 0 is task FCFS and γ → ∞ is the index order of Theorem D. In the client this is the rule
`zprime_age` with `kappa` = γ. Here it is called γ, as in the report, because κ_y is already the kick charge.
With unit weights γ is a pure number. In general it has the units of a weight.

The policy is policy P of [base] §4.2 with the task order replaced by π. Everything else is unchanged: admission
by the longest priority prefix, kicks, the prefill server, m decode machines, any keep policy, and preloads.
Write λ = max(1+β, θ) for the constant of [base] Thm D step 2 (the report's λ plays the same role), and
S = S(σ + A/M).

| Result | Statement (short) | Status |
|---|---|---|
| **Lemma AG1** | For **any** fixed task order, on every realization: C_J ≤ r_J + CP′_J + Z′_J + Σ_{K∈E_J∪O_J} Z′_K. Only tasks alive while J is count | proved; checked |
| **Thm AG2** (no starvation) | C_J ≤ T_J, where T_J is explicit and computed recursively in release order. Under aging, the tasks that overtake J all arrive in [r_J, r_J + γρ_J] | proved; checked |
| **Lemma AG3** | Σ_J w_J(Z′_J + Σ_{E_J∪O_J} Z′_K) ≤ Smith(Z′) + Ext, where Ext sums w_J w_K(ρ_K − ρ_J) over the inverted pairs | proved (algebra); checked |
| **Thm AG4** | E[ALG] ≤ (1+β_cp)LB_cp + λS + min{(E Γ − 1)λS, (E N/γ)·Σ w_J(r_J − r_min)} ≤ [1 + β_cp + 2λ + min{2(E Γ − 1)λ, E N/γ}]·OPT_na | proved; checked |
| **Prop AG5** (lower bound) | For every fixed γ the aging policy has **no constant ratio**: ALG/OPT ≥ (2k+1)/(3(2γ+1)) − o(1) on a family with backlog N = k. The Thm D bound verbatim, and a "(1 + 1/γ)" version of it, are both **false** for aging | proved (analytic family); checked |

Here Γ ≥ 1 is the largest ratio ρ_K/ρ_J over the inverted pairs, and N is the largest total weight of inverted
pairs seen by a single task. Both are explained in §4. We always have Γ ≤ R := max ρ / min ρ. Γ = 1 and N = 0 for
the index order, so AG4 recovers Theorem D exactly as γ → ∞.

**Which step of the Thm D proof changes.** Lemma D1 never uses Smith's rule: it holds for any task order that
is fixed at release. Its sum over *all* K ⪯ J is useless for aging, though, because every earlier task with a
smaller π counts, even long-finished ones. Lemma AG1 restricts the sum to tasks alive during [r_J, C_J). That
needs one new accounting step: recomputation pending at r_J is charged to the victim's own κ_u instead of to its
kicker, which may already have finished. Step 3 of Thm D, the identity Σ_J w_J Σ_{K⪯J} Z′_K = Smith(Z′), is the
only step that uses Smith's rule. Lemma AG3 replaces it: the inverted pairs pay an excess, and the overtaking
bound γ(ρ_K − ρ_J) ≤ r_J − r_K turns that excess into release-date terms. Steps 1, 2 and 4 (the lower bounds) are
unchanged.

---

## 1. Setting

The setting is that of [base] §4, unchanged:
- token counts are deterministic and known at release;
- lags are random, with any law independent of the schedule;
- DAG tasks with fan-out pieces;
- the hybrid model H with memory M′ = M + L_max, as the analysis vehicle;
- the restricted benchmark OPT_na (engine at speed 1, memory M, no prefill before availability).

By R0a the fluid engine at speed 3 reproduces every hybrid schedule exactly ([base] §4.5, "Engine version"), so
every statement below transfers to the engine, as Theorem D does. For the unrestricted benchmark, replace
(1+β_cp)LB_cp by min{(1+β_cp⁰)LB⁰, LB⁰ + (1+β)Σwσ} as in [base]. Only step 1 changes, and Σ w r ≤ LB⁰ still
holds. This variant is not machine-checked separately.

"K ⪯ J" means that K is ranked at or above J in the fixed task order (π_K < π_J, or π_K = π_J and K ≤ J).

## 2. Lemma AG1 (pathwise bound, any fixed order, alive tasks only)

Let
- E_J = {K ≠ J : K ⪯ J, r_K ≤ r_J < C_K}, the higher-ranked tasks released no later than J and still alive
  at r_J;
- O_J = {K ≠ J : K ⪯ J, r_J < r_K < C_J}, the higher-ranked tasks released while J is alive.

**Lemma AG1.** For every fixed task order, every keep policy and preload schedule as in [base] §4.2, and every
realization,
  C_J ≤ r_J + CP′_J + Z′_J + Σ_{K∈E_J∪O_J} Z′_K,
which is at most the bound of Lemma D1.

*Proof.* Follow the proof of Lemma D1. Take the backward path of J and classify each instant of [a_v, C_v]
(⊆ [r_J, C_J]) as (P), (C), (A) or (B). The classification uses only "ranked above v", never Smith's rule. We
show that every charged instant is paid by a task in {J} ∪ E_J ∪ O_J, within that task's Z′.

- **(A) and (B).** These charge decode tokens (rate m/a) and area aX_yℓ⁺_y/M of nodes that run at that instant
  and rank above v. Their tasks are alive at an instant of [r_J, C_J), so they lie in {J} ∪ E_J ∪ O_J. Each token
  is decoded once (kicked decoders resume), so the total for a task K is at most Σ_{y∈K}(cX_y + aX_yℓ⁺_y/M).
- **(C), first prefill.** A node u ranked above v is prefilled. Its task is alive, so it lies in the set. u's
  own first prefill is at most α(q_u + ρ_u).
- **(C) and (P), recompute.** Recompute work on a node u done after r_J is of two kinds.
  - *(i) Recompute after a kick at time ≥ r_J.* A kick happens only when some node y becomes available
    (Lemma D0, step 4). y ranks above u and its task is alive at that time, which lies in [r_J, C_J), so y's task
    is in the set. By Lemma D0 the recompute caused at that instant is at most κ_y. Since y became available
    at or after r_J, κ_y has not been used by any earlier charge.
  - *(ii) The remainder of a kick at time < r_J.* Only u's last kick before r_J can leave work after r_J. That
    work is at most α·(prompt + decoded tokens) ≤ αℓ⁺_u, because a later kick restarts the count and is charged
    under (i). Here u was available before r_J, so u's task K is released no later than J and is alive at r_J.
    If u ranks above v, then K ⪯ J and K ∈ E_J. u became available before r_J, so its own charge κ_u is not used
    under (i). The budget α(q_u + ρ_u) + κ_u ≥ α(ρ_u + q_u + X_u) = αℓ⁺_u covers the whole of u's prefill
    work after r_J. This is the one new step relative to Lemma D1. There, the work was charged to u's kicker,
    which may have finished before r_J.

So the instants of types (C), (A) and (B), together with the recompute part of (P), total at most
Σ_{K∈{J}∪E_J∪O_J} Σ_{y∈K} [α(q_y+ρ_y) + κ_y + cX_y + aX_yℓ⁺_y/M] = Σ Z′_K. The (P) instants without recompute and
the lags total at most CP′_J, as in Lemma D1. Held KV and preloads are handled as in Lemma D1. ∎

Both sets are needed. Dropping E_J or O_J breaks the bound on many random instances.

Machine check: [AG: lemmaAG1_sharpened_pathwise_bound_any_order_and_keep_policy].
- Setting: 170 random instances with 2–5 two-node fan-out tasks and memory unbounded, loose or tight; orders: aging
  with γ ∈ {0, 1/4, 1, 4, ∞} plus one random order; keep policies evict-always and LRU with preload; m ∈ {1,2,3}.
- Coverage: more than 10,000 (task, realization) checks of C_J ≤ AG1 ≤ D1, with more than 100 kicking runs.
- Mutations: dropping E_J breaks the bound in more than 50 runs, and dropping O_J in more than 20.

## 3. Theorem AG2 (no starvation)

**Theorem AG2.** For any fixed task order and every realization, define T_J in release order (ties by id):

  T_J = r_J + CP′_J + Z′_J + Σ{Z′_K : K ⪯ J, K ≠ J, r_K = r_J or r_K < r_J < T_K} + Σ{Z′_K : K ⪯ J, r_K > r_J}.

Then C_J ≤ T_J. T_J depends only on the realized CP′ and on the instance, not on the schedule. It is monotone in
the lags, so with lags bounded by their maxima one realization gives a worst-case bound.

For the **aging order**, every K in the last sum satisfies

  r_J < r_K ≤ r_J + γ(ρ_J − ρ_K) ≤ r_J + γρ_J

(the second inequality is strict unless a tie in π is broken in K's favour). So
**at most the tasks released in a window of length γρ_J = γZ′_J/w_J after J can overtake it**, and
C_J ≤ r_J + CP′_J + Z′_J + (higher-ranked backlog alive at r_J) + (Z′ released in that window).

*Proof.* Use induction in release order. For K released before J, C_K ≤ T_K, so {K : C_K > r_J} ⊆
{K : T_K > r_J}. Tasks with r_K = r_J are alive at r_J. Hence E_J ⊆ (the first sum's set) and O_J ⊆ (the second
sum's set), and Lemma AG1 gives C_J ≤ T_J. For aging, K ⪯ J means r_K + γρ_K ≤ r_J + γρ_J, which rearranges to
the window bound. ∎

**Contrast with the index (γ = ∞).** The second sum is then over every later task with a smaller ρ, which is
unbounded. A stream of small tasks that keeps the prefill server busy starves a large task:
[AG: theoremAG2_index_starves_aging_does_not] runs a large task (q = 10) and N ∈ {10, 20, 40, 80, 160} unit
tasks, one per prefill time.
- Under the index, C_J ≥ N: C_J = 21, 31, 51, 91 and 171 for N = 10–160.
- Under aging with γ = 1, C_J ≤ T_J = 40 for every N.

The window check against the client's semantics ("a later K overtakes J iff r_K − r_J < γ(ρ_J − ρ_K)", with
γ = 0 giving FCFS and γ → ∞ the index) is [AG: aging_window_matches_client_rule_semantics].

## 4. Lemma AG3 (the excess over Smith's rule)

Call (K, J) an **inverted pair** if K ∈ E_J ∪ O_J and ρ_K > ρ_J, and let Inv be the set of inverted pairs.
Define
- Ext = Σ_{(K,J)∈Inv} w_J w_K (ρ_K − ρ_J);
- Γ = max(1, max_{Inv} ρ_K/ρ_J);
- N_J = Σ_{K:(K,J)∈Inv} w_K and N = max_J N_J;
- G = Σ_{Inv} w_J w_K (r_J − r_K).

**Lemma AG3.** For any fixed order and any realization,
  Φ := Σ_J w_J (Z′_J + Σ_{K∈E_J∪O_J} Z′_K) ≤ Smith(Z′) + Ext,
  Ext ≤ (Γ − 1)·(Smith(Z′) − Σ_J w_J Z′_J).
For the aging order with γ > 0, every inverted pair has r_K < r_J and K ∈ E_J, and
  Ext ≤ G/γ ≤ (N/γ)·Σ_J w_J (r_J − r_min).
Moreover Γ ≤ R = max ρ/min ρ always, and Γ < γ/(γ − φ) whenever γ > φ := max_K (C_K − r_K)/ρ_K, the largest
weighted Z′-stretch of the run.

*Proof.*
1. Smith(Z′) = Σ_J w_J Z′_J + Σ_{pairs {J,K}} min(w_J Z′_K, w_K Z′_J).
2. In Φ each unordered pair contributes at most once: K ⪯ J and J ⪯ K cannot both hold, because the order is
   strict.
   - If K ⪯ J and ρ_K ≤ ρ_J, the pair contributes w_J Z′_K = w_J w_K ρ_K, which is the minimum.
   - If ρ_K > ρ_J, it contributes w_J w_K ρ_K = w_K Z′_J + w_J w_K(ρ_K − ρ_J), the minimum plus that pair's
     term in Ext. Pairs that do not appear contribute 0.
3. Each Ext term equals w_K Z′_J·(ρ_K/ρ_J − 1) ≤ (Γ − 1)·w_K Z′_J. These are distinct pair terms of Smith(Z′),
   which gives the second inequality.
4. Aging, inverted pair: π_K ≤ π_J and ρ_K > ρ_J give r_J − r_K ≥ γ(ρ_K − ρ_J) > 0. So r_K < r_J, K ∉ O_J, and
   ρ_K − ρ_J ≤ (r_J − r_K)/γ. Summing gives Ext ≤ G/γ.
5. r_J − r_K ≤ r_J − r_min, so G ≤ Σ_J w_J(r_J − r_min)N_J ≤ N·Σ_J w_J(r_J − r_min).
6. ρ_K/ρ_J ≤ R. For the stretch form: K ∈ E_J gives r_J − r_K < C_K − r_K ≤ φρ_K. Then ρ_K − ρ_J < φρ_K/γ, so
   ρ_J > ρ_K(1 − φ/γ). ∎

N is the largest weight, as seen by one arriving task J, of higher-ranked tasks with a larger ratio that are still
alive when J arrives: the "backlog of longer tasks J cannot overtake". It is realization-dependent. An a priori
bound replaces C_K by T_K of AG2 (`backlog_weight_bound`, checked to dominate N).

## 5. Theorem AG4 (aggregate bound)

**Theorem AG4.** Use the aging order with γ ∈ [0, ∞], release dates r ≥ 0, and the assumptions of Theorem D,
in the hybrid model or on the fluid engine at speed 3. Then

  E[Σ w_J C_J] ≤ (1+β_cp)·LB_cp + λ·S(σ + A/M) + min{ (E[Γ] − 1)·λ·S(σ + A/M),  (E[N]/γ)·Σ_J w_J(r_J − r_min) }

            ≤ [ 1 + β_cp + 2λ + min{ 2(E[Γ] − 1)λ,  E[N]/γ } ]·OPT_na,

where λ = max(1+β, θ). The N/γ branch is used only for γ > 0. With unbounded memory, both factors 2 become 1,
as in Theorem D. Special cases:
- **γ → ∞** (the index): Γ ≡ 1 and N ≡ 0, which is Theorem D.
- **γ = 0** (task FCFS): the ratio is at most 1 + β_cp + 2λR, with R = max ρ/min ρ.
- **Every γ**: E[Γ] ≤ R, and E[Γ] ≤ γ/(γ − φ̄) if γ > φ̄ ≥ φ on every realization.

In the report's notation (β for β_cp, λ as defined there), the constant is 1 + β + 2λ + min{2(Γ−1)λ, N/γ}.

*Proof.* Multiply Lemma AG1 by w_J and sum: Σ w_J C_J ≤ Σ w_J(r_J + CP′_J) + Φ. Apply Lemma AG3:
Φ ≤ Smith(Z′) + Ext, with Ext bounded by both forms. Steps 1–2 of Theorem D are unchanged:
- CP′_J ≤ (1+β_cp)CP^opt_J on every realization;
- Z′_K ≤ λ(σ_K + A_K/M), so Smith(Z′) ≤ λS (Smith is monotone in sizes).

Take expectations. Smith(Z′), S and Σ w(r − r_min) are deterministic, and E[min] ≤ min E. Step 4 is unchanged:
OPT ≥ LB_cp and OPT ≥ S/2. In addition, Σ w_J(r_J − r_min) ≤ Σ w_J r_J ≤ LB_cp ≤ OPT. ∎

**Reading the constant.** The loss relative to Theorem D is the smaller of two terms:
- **2(Γ−1)λ**, a multiplicative loss. It is bounded by the spread R of ρ for every γ, including FCFS. For the
  calibrated workload at 16k tokens (unit weights, Z′ from 3.14 s to 16.73 s, [base] Table) R = 5.33, so this
  branch alone gives at most 1.36 + 8.1·5.33 ≈ 44.5, against 9.5 for the index.
- **N/γ**, an additive loss. It decays like 1/γ and is small when few longer tasks are still running when a
  task arrives. For example, N = 10 at γ = 8 adds 1.25.

N and Γ can be measured from a run's logs (arrival, completion and Z′ per task), so the bound can be evaluated a
posteriori on real traces.

Machine checks:
- [AG: lemmaAG3_decomposition_and_theoremAG4_exact_expectations]: 110 random instances × 5 values of γ (550
  cases), exact over **all** lag realizations. It checks:
  - every pathwise inequality of AG1/AG3 (Φ ≤ Smith + Ext, Ext ≤ (Γ−1)(Smith − diag), Ext ≤ G/γ, G ≤ NΣw(r − r_min));
  - the expected bound E[ALG] ≤ (AG4 first line);
  - E[Γ] ≤ R;
  - Ext = 0, Γ = 1 and bound = the Theorem D bound for the index;
  - inversions only against earlier tasks;
  - the stretch form, exercised with Γ > 1 in at least 10 runs;
  - N ≤ the a priori bound.
- [AG: ratio_constant_uses_valid_lower_bounds]: the first line is at most the constant times max(LB_cp, S/2),
  and Σw(r − r_min) ≤ LB_cp.

On these random instances, the worst ALG/max(LB_cp, S/2) is below 2 for every γ: 1.63 at γ = 0, 1.56 at
γ = 1/4, 1.46 at γ = 1 and 1.45 at γ ∈ {4, ∞}. The proven constants are, again, loose there.

## 6. Prop AG5: no constant ratio for fixed γ, and two false strengthenings

**Family** (`backlog_family(k, n, Q, γ)`). Take α = a = 1, m = 1 (so c = 1), unbounded memory and unit weights,
so β = β_cp = 0 and θ = 1.
- k large tasks (q = Q, X = 1, Z′ = Q+1) are released at 0.
- n small tasks (q = 1, X = 1, Z′ = 2) are released together at r_s = γ(Q−1) + 1/2, just after the window
  γ(ρ_large − ρ_small) has closed, so π_small > π_large.

Under aging the small tasks wait for every large prefill. With n = k² and k > γ + 1 (so the large tasks are
still alive at r_s):
- ALG_age = Qk(k+1)/2 + k + nkQ + n(n+1)/2 + n.
- Under the index the small tasks preempt, and ALG_idx = Qk(k+1)/2 + nr_s + O(n² + kn).
- **OPT ≤ 3·ALG_idx.** The speed-1 engine with prefill share 1/3 runs the hybrid schedule at speed 1/3
  (prefill at 1/(3α) and each of B ≤ m decoders at (2/3)/(a+cB) ≥ 1/(3a), as in R0a). There are no lags and
  r ≥ 0, so tripling all times gives a feasible schedule.

Hence, as Q → ∞,
  ALG_age/OPT ≥ ALG_age/(3·ALG_idx) → (2k+1)/(3(2γ+1)),
which is unbounded in k for fixed γ. So **no constant ratio independent of the instance exists for fixed γ**.
The N/γ term of AG4 (N = k here) cannot be dropped, and it is tight up to a constant factor when γ is bounded
away from 0. Against the lower bounds, ALG_age/max(LB_cp, S) → (k + 1/2)/max(γ, 1/2), while AG4 gives
2 + min{Γ − 1, k/γ} with Γ = (Q+1)/2.

**False strengthenings** (both refuted exactly):
1. "Theorem D's bound (1+β_cp)LB_cp + λS holds verbatim for the aging order."
   - Fails for k ∈ {2, 4, 8} at γ = 1/2: ALG_age/bound = 1.46, 3.0, 5.97.
   - Random small instances do **not** refute it (0 of 600 in an exploratory run, seed 12), because the
     Theorem D bound is loose there. The refutation needs the backlog family.
2. "Aging loses at most a factor (1 + 1/γ) on the Smith term," that is,
   E[ALG] ≤ (1+β_cp)LB_cp + (1+1/γ)λS. Fails at k = 8, n = 64, γ = 1/2.

Machine checks: [AG: wrong_statement_thmD_verbatim_fails_for_aging_and_no_constant_ratio] and
[AG: wrong_statement_gamma_only_factor_fails]. On the family:
- ALG_age/max(LB_cp, S) > 1.25k and grows with k;
- the index stays below 2;
- AG4 holds;
- at the same k, the loss at γ = 2 is smaller than at γ = 1/2.

## 7. Proved, checked, open

**Proved** (paper proofs above, building on [base] Lemma D0, Lemma D1, the lower bounds and R0a):
- Lemma AG1, for any fixed order, including the new recompute accounting;
- Theorem AG2, including the overtaking window;
- Lemma AG3;
- Theorem AG4, in both branches, with the special cases γ → ∞ (Theorem D) and γ = 0 (FCFS, factor R);
- Prop AG5: the lower-bound family, with OPT ≤ 3·ALG_idx by the R0a slow-down.

**Checked numerically** (exact arithmetic, small instances): every inequality above, on every realization or
in exact expectation, with mutations showing that E_J and O_J are both needed; the two false strengthenings.
The checks cover two-node fan-out tasks only, with at most 5 tasks, m ≤ 3 and small integer token counts. The
proofs are general.

**Open / not done.**
- *A priori bound on N in stochastic arrival models.* AG4 is a worst-case statement whose extra term depends on
  the backlog N, which in turn depends on the arrival process. Under a load condition (e.g., Poisson arrivals with
  bounded Z′-load) one would expect E[N] = O(1), but this is not proved here.
- *Tightness of the 1/γ dependence for small γ.* The family gives a loss of about k/(2γ+1), and AG4 gives k/γ.
  Whether min{R, N/γ} is the right shape as γ → 0 is open (at γ = 0 the R-branch applies).
- *Unrestricted benchmark.* The variant (§1) follows from the same step-1 change as in [base] but is not
  machine-checked here.
- *Random output lengths.* Thms H and DR use Gittins/updated priorities. Aging on top of those (`zpred_age` in the
  client) changes the priority after release, so Lemma AG1's fixed-order hypothesis fails. Not covered.
- *Flow time / max-stretch.* AG2 gives a per-task completion bound, but not a competitive bound on maximum flow
  time. Under adversarial arrivals no online policy has a constant ratio for flow time ([base] §7).
