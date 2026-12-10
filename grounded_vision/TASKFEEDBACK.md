### Task 1
Question: Does calibrated abstention (score B) maintain a joint-support $\geq 2 \times$ the base rate $R_K$ as $K$ increases? Is it a compromise or a collapse.\
Result (B at c=0.14, setting T_tree_head):

| $K$ | Supported / kept | B@0.14 [95% CI] | $R_K$ | $2 \times R_K$ | Verdict script |
|:-------- |:--------| :--------| :--------| :--------| :--------|
| $20$ | $\frac{24}{72} = 0.333$ | $0.333 [0.22 ; 0.46]$ | $\frac{35}{515} = 0.068$ |  $0.136$ | **GRACEFUL** |
| $50$ | $\frac{12}{84} = 0.143$ | $0.143 [0.07 ; 0.23]$ | $\frac{21}{600} = 0.035$ |  $0.070$ | **GRACEFUL** |
| $200$ | $\frac{5}{73} = 0.068$ | $0.068 [0.01 ; 0.14]$ | $\frac{7}{519} = 0.013$ | $0.027$ | **AMBIGUOUS** |

- $K = 200$: pre-registered tie-breaker, mean of $B$ over $c \in \{0.05; 0.10; 0.14; 0.20; 0.30\}$ = $(0.077 + 0.077 + 0.068 + 0.048 + 0.032)/5 = 0.060 \geq 0.027$ → **GRACEFUL**.
  - Only $7/519$ instances have all premises supported; $B$ rests on $2, 4, 5, 5, 5$ successes at the five coverages.
  - Join still open (open point 1: 81/600 instances dropped).
- The 4 scores (calibrated, raw, oracle, random) at all coverage levels are in ``results/run_indep/task1_abstention_K20_50.json`` and ``results/run_indep/task1_abstention_K200.json``. The complete table is also in task1.log.
- Figure: ``results/run_indep/figures/task1_abstention_scaling.{png,pdf}``: calibrated-arm joint support vs coverage, one curve per $K$ ($K = 4, 10$ from the committed results, $K = 20, 50, 200$ from this run); grey horizontal lines are $R_K$.
Command line used: .venv/bin/python scripts/tasks/task1_calibrated_scaling.py --cache-dir cache/cub_bound_local --data-dir data/CUB_200_2011 --resume 2>&1 | tee task1.log

Discrepancies / Issues:
- First run failed: run_x2_uncertainty.py was looking for block K=4 even though it hadn't run. Fixed on line 534, then rerun with --resume.
```diff
-        if seed == 42:
+        if seed == 42 and any(b["setting"] == "T_tree_head" and b["K"] == 4 for b in blocks):
```
- ``--resume`` added to ``task1_calibrated_scaling.py``: reuses pipeline outputs already written by the interrupted run (never overwrites).
```diff
+    ap.add_argument("--resume", action="store_true",
+                    help="reuse pipeline outputs already written by an interrupted run (never overwrites)")
 ...
+    def pipe_out(name):
+        p = os.path.join(common.REPO, "results", name)
+        return p if args.resume and os.path.exists(p) else common.out_path(name)
 ...
-    audit_out = common.out_path(f"task1_cbcem_K{aks}.json")
+    audit_out = pipe_out(f"task1_cbcem_K{aks}.json")
 ...
-    x2_out = common.out_path(f"task1_x2_K{xks}.json")
+    x2_out = pipe_out(f"task1_x2_K{xks}.json")
```
- ``tasks/common.py`` (all tasks): ``PIPE_PY`` was hard-coded to a path on the lead's machine.
```diff
-PIPE_PY = "/Users/tanmoy/anaconda3/bin/python"
-if not os.path.exists(PIPE_PY):
-    PIPE_PY = os.path.join(REPO, "ltn_pyxai_starter", ".venv", "bin", "python")
+PIPE_PY = os.environ.get("PIPE_PY", sys.executable)
```
- Join K=200: 519 instances instead of 600. 81 instances were excluded because the reason differed between the X2 run and the committed audit (WARNING: 81 sid reason mismatches skipped). Cause not yet determined: this is step 1, still open.

### Task 2
Question: Is "a single literal carries all the failures" a property of the audited 4-class subset (classes 0–3), or a general pattern across random 4-class subsets?\
Result: **SUBSET-SPECIFIC** (0/5 draws dominated; pre-registered criterion: literal in $\geq 80\%$ of failing reasons AND marginal support $\leq 0.10$, PATTERN if $\geq 3/5$ draws).

| Draw (seed) | Class ids | P(all) [Wilson 95 %] | Top literal | Share of failing | Marginal support |
|:--------|:--------|:--------|:--------|:--------|:--------|
| 0 (1000) | 70, 118, 161, 163 | $\frac{40}{119} = 0.336 [0.258 ; 0.425]$ | beak:bill_color=yellow\|0 | $\frac{49}{79} = 0.62$ | $0.92$ |
| 1 (1001) | 100, 116, 127, 133 | $\frac{47}{109} = 0.431 [0.342 ; 0.525]$ | crown:crown_color=white\|0 | $\frac{58}{62} = 0.94$ | $0.90$ |
| 2 (1002) | 14, 49, 76, 87 | $\frac{32}{118} = 0.271 [0.199 ; 0.358]$ | beak:bill_color=yellow\|0 | $\frac{56}{86} = 0.65$ | $0.95$ |
| 3 (1003) | 11, 19, 30, 59 | $\frac{44}{114} = 0.386 [0.302 ; 0.478]$ | beak:bill_color=yellow\|0 | $\frac{58}{70} = 0.83$ | $0.98$ |
| 4 (1004) | 101, 107, 108, 184 | $\frac{32}{120} = 0.267 [0.196 ; 0.352]$ | crown:crown_color=white\|0 | $\frac{60}{88} = 0.68$ | $0.93$ |

- Draws 1 and 3 pass the share threshold ($\geq 80\%$), but no top literal has marginal support $\leq 0.10$: all top literals are **negative** literals (``|0``) with marginal support $0.90$–$0.98$.
- Wilson CI excluding the committed $25.4\%$: draws 0 (barely, lower bound $0.2576$), 1 and 3 (body-only flag per pre-registration).
- No draw has P(all) $> 50\%$ (max $0.431$; the upper CI bound of draw 1 reaches $0.525$).
- Summary in ``task2_subset_sensitivity.json``; per-instance dumps in the five ``results/run_indep/task2_draw*.json``.

Command line used: .venv/bin/python scripts/tasks/task2_subset_sensitivity.py --cache-dir cache/cub_bound_local --data-dir data/CUB_200_2011 2>&1 | tee task2.log

Discrepancies / Issues:
- First run failed with ``IndexError: Target 118 is out of bounds``: with ``--class-ids``, the CEM head (K outputs) received raw class labels (e.g. 118). Fixed in ``run_cbm_cem_audit.py`` by remapping labels to $0..K-1$ for the CEM and mapping predictions back. No effect on runs without ``--class-ids`` (labels already $0..K-1$).
```diff
-            y_tr_t = torch.from_numpy(y_tr).long()
+            cem_classes = np.array(sorted(sel))
+            y_tr_t = torch.from_numpy(np.searchsorted(cem_classes, y_tr)).long()
 ...
+            cem_pred = cem_classes[cem_pred]
             cem_acc = float(np.mean(cem_pred == y_te))
```

### Task 3
Question: For each threshold $\delta$, does the trusted set (literals with $p_{true} \geq \delta$) force the prediction, and what is the support of the kept set and of its minimal reason, compared to the ranking rule at the same $\delta$? Should shed light on the $0.07$–$0.10$ reported by ``guarantee_scaling``.\
Result (reference file: ``task3_forcing_sweep_v2.json``; numbers only, interpretation left to the lead):

$K = 10$ ($n = 243$):

| $\delta$ | Coverage forcing | Support kept | Support minimal | Coverage ranking | Support ranking |
|:--------|:--------|:--------|:--------|:--------|:--------|
| $0.5$ | $\frac{38}{243} = 0.156$ | $\frac{10}{38} = 0.263$ | $\frac{28}{38} = 0.737$ | $\frac{32}{243} = 0.132$ | $\frac{23}{32} = 0.719$ |
| $0.6$ | $\frac{27}{243} = 0.111$ | $\frac{9}{27} = 0.333$ | $\frac{19}{27} = 0.704$ | $\frac{22}{243} = 0.091$ | $\frac{15}{22} = 0.682$ |
| $0.7$ | $\frac{15}{243} = 0.062$ | $\frac{6}{15} = 0.400$ | $\frac{10}{15} = 0.667$ | $\frac{14}{243} = 0.058$ | $\frac{8}{14} = 0.571$ |
| $0.8$ | $\frac{13}{243} = 0.053$ | $\frac{8}{13} = 0.615$ | $\frac{10}{13} = 0.769$ | $\frac{12}{243} = 0.049$ | $\frac{8}{12} = 0.667$ |
| $0.9$ | $\frac{5}{243} = 0.021$ | $\frac{4}{5} = 0.800$ | $\frac{5}{5} = 1.000$ | $\frac{8}{243} = 0.033$ | $\frac{6}{8} = 0.750$ |

$K = 4$ ($n = 118$):

| $\delta$ | Coverage forcing | Support kept | Support minimal | Coverage ranking | Support ranking |
|:--------|:--------|:--------|:--------|:--------|:--------|
| $0.5$ | $\frac{30}{118} = 0.254$ | $\frac{6}{30} = 0.200$ | $\frac{30}{30} = 1.000$ | $\frac{30}{118} = 0.254$ | $\frac{30}{30} = 1.000$ |
| $0.6$ | $\frac{30}{118} = 0.254$ | $\frac{9}{30} = 0.300$ | $\frac{30}{30} = 1.000$ | $\frac{30}{118} = 0.254$ | $\frac{30}{30} = 1.000$ |
| $0.7$ | $\frac{30}{118} = 0.254$ | $\frac{12}{30} = 0.400$ | $\frac{30}{30} = 1.000$ | $\frac{30}{118} = 0.254$ | $\frac{30}{30} = 1.000$ |
| $0.8$ | $\frac{30}{118} = 0.254$ | $\frac{17}{30} = 0.567$ | $\frac{30}{30} = 1.000$ | $\frac{30}{118} = 0.254$ | $\frac{30}{30} = 1.000$ |
| $0.9$ | $\frac{30}{118} = 0.254$ | $\frac{22}{30} = 0.733$ | $\frac{30}{30} = 1.000$ | $\frac{30}{118} = 0.254$ | $\frac{30}{30} = 1.000$ |

Side-by-side with the committed ``guarantee_scaling_cub.json`` (trusted-only, per_instance arm):

| $K$ | $\delta$ | Coverage (gs / v2) | P(kept true) gs | Support kept v2 |
|:--------|:--------|:--------|:--------|:--------|
| $4$ | $0.7$ | $30$ / $30$ | $0.067$ | $0.400$ |
| $4$ | $0.8$ | $30$ / $30$ | $0.100$ | $0.567$ |
| $4$ | $0.9$ | $30$ / $30$ | $0.133$ | $0.733$ |
| $10$ | $0.7$ | $15$ / $15$ | $0.067$ | $0.400$ |
| $10$ | $0.8$ | $13$ / $13$ | $0.154$ | $0.615$ |
| $10$ | $0.9$ | $5$ / $5$ | $0.000$ | $0.800$ |

- Coverages match exactly, but supports do not: same covered instances, different support counts. Cause not yet determined (candidate: different ground-truth / unknown handling in the support definition).

Command line used: .venv/bin/python scripts/tasks/task3_forcing_sweep.py --cache-dir cache/cub_bound_local --data-dir data/CUB_200_2011 2>&1 | tee task3_v2.log\
(v1: same command on the code of commit ``848faba``, output ``results/run_indep/task3_forcing_sweep.json``, log ``task3.log``.)

Discrepancies / Issues:
- **v1 is degenerate, v2 is the reference.** In v1, the trusted set was taken from the reason literals; the reason is already greedy-irreducible, so a subset of it forces only if it is the whole reason, i.e. forcing $\equiv$ ranking (all columns identical in ``task3.log``). v2 takes the trusted set among **all literals read** on the image (``task3_forcing_sweep.py:247``), in line with the pre-registration ("minimal trusted reason, greedy irreducibility over kept literals"). Docstring updated accordingly (``task3_forcing_sweep.py:9``).
```diff
-        return bits, sc
+        read = sorted({fidx[n] for n in d} | set(part_feat_idx))
+        return bits, sc, read
 ...
-            bits, sc = bits_and_scores(te_pooled[s], te_vis[s])
+            bits, sc, read = bits_and_scores(te_pooled[s], te_vis[s])
 ...
-                kept = [(l["f"], l["b"]) for l in rec["literals"] if l["p_true"] >= d]
+                kept = [(f, int(bits[f])) for f in read
+                        if p_true(f, int(bits[f]), sc[f]) >= d]
```
- Output renamed so v1 is not overwritten:
```diff
-    out = common.out_path("task3_forcing_sweep.json")
+    out = common.out_path("task3_forcing_sweep_v2.json")
```
- $K = 4$: coverage does not depend on $\delta$ and minimal/ranking support is $1.000$ everywhere. The $30$ covered instances all share a one-literal reason (``beak:bill_color=yellow = 0`` → class 3, $p_{true} \in [0.962 ; 0.973]$, annotation-true $30/30$, prediction correct $30/30$). The other $88$ each have a reason literal with $p_{true} \leq 0.43$ and are never forced ($0/88$ at every $\delta$). The $\delta$ grid lies entirely in the gap $(0.43 ; 0.962)$, hence constant coverage, and minimal/ranking support $= 1.000$ (minimal reason = that single literal for all $30$). Only support-kept varies, because the kept set holds $18$–$34$ read literals. These $30$ instances are also the $30/118$ all-supported reasons behind the committed $P(\text{all}) = 25.4\%$.

### Open points
1. $K = 200$ join: 81 of 600 instances dropped for reason mismatch between our X2 run and the lead's committed audit.
2. Task 3: identical coverage but different support vs ``guarantee_scaling``.
3. "If finished early" (comparison table vs Marconato et al. / Teso et al.): not started, brief needed from the lead.