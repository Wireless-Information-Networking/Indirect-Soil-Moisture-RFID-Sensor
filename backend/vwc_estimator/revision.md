# Reviewer 2 — Major Revisions: Claude Code Playbook

A working document for addressing the code-related major revisions on the JRFID paper.
Keep this open in VSCode next to Claude Code. Work **one point per session**, commit between points.

The central goal is to **defuse the overconfidence critique (Point 4)** honestly. The plan below is
ordered so that by the time you reach the recalibration step, the evaluation is trustworthy and you
already understand *where* the overconfidence comes from.

---

## 0. How to drive Claude Code (the 8 habits)

You don't need to know the codebase to direct it well — you need to give it context and keep it on a leash.

1. **Open the repo root folder** in VSCode (`File → Open Folder`) so Claude Code can read/edit files directly. Not just the single file.
2. **Use git, one branch per reviewer point.** Before each task: `git checkout -b r2-point-4-recalibration`. This is your undo button. Commit after every working change.
3. **Always ask for a PLAN before edits.** End every task prompt with: *"Propose a plan first — list the exact files and functions you'll touch and what you'll change. Do not edit anything until I reply 'go'."* This one habit prevents 90% of the damage.
4. **One reviewer point per conversation.** Start a fresh Claude Code chat (or `/clear`) for each point so context stays clean. This also matches how you like to work — slow and sectioned.
5. **State the scope guardrail every single time.** e.g. *"Only touch `vwc_estimator.py`. Do NOT modify the physics model, the priors, the data CSVs, or any other stage."* Claude Code will otherwise "helpfully" refactor things you didn't ask about.
6. **After it edits, ask for a diff + explanation:** *"Show me a unified diff of every change and explain each one in one line."* Then read it before running.
7. **Run, then paste back errors verbatim.** Use the commands in your `exec.txt`. If something breaks, paste the full traceback — don't paraphrase it.
8. **Reference functions, not line numbers.** Line numbers drift after the first edit. Say *"in `compute_comprehensive_metrics`"* not *"line 545"*.

---

## 0.5 Paste this FIRST in every new Claude Code session (context primer)

```text
Context for this repo (read before doing anything):

This is a Bayesian, physics-informed pipeline that estimates soil volumetric water
content (VWC) from passive UHF-RFID RSSI measurements. It runs in three stages,
orchestrated by main_pipeline.py:

  Stage 1 (baseline_regression.py):   dry soil. Estimates alpha_dry, the path-loss
                                       exponent correction beta, and equipment params.
  Stage 2 (full_regression_new.py):   wet soil. Estimates delta_alpha (moisture-induced
                                       attenuation) using the Stage-1 posterior as
                                       SEQUENTIAL PRIORS. There is also a differential
                                       two-tag variant in differential_regression.py.
  Stage 3 (vwc_estimator.py):          fits the VWC <-> attenuation law (a power law with
                                       params k,p, and a quadratic with a0,a1,a2) and
                                       inverts it to predict VWC.

Conventions I rely on and that you MUST preserve:
- Inference: SVI with an AutoNormal (mean-field) guide everywhere, plus NUTS MCMC.
- Each script writes a run_summary_*.json and saves posteriors as .pt files; the next
  stage loads them. Do not break these filenames or the JSON schema.
- A shared `style` module is imported for plots. Keep it.
- The physics model and the priors are intentionally physics-informed. Never change a
  prior or the physical form of an equation unless the task explicitly says to.

For this session you will work on ONE task only, described next. First propose a plan —
list the exact files and functions you'll touch and what you'll change — and wait for me
to say "go" before editing anything.
```

---

# PHASE A — Make the evaluation honest and trustworthy

These come first because every accuracy number gets recomputed once they're done.

## Point 2 — Fix the path-loss decomposition (trivial, do first)

**Reviewer concern:** In the air-path term `−40·β·log10(4πD/λ)`, β multiplies the *entire* log,
including the frequency constant `4π/λ`. A path-loss exponent correction must scale `log10(D)` only.

**Where it lives (I checked):** the bug is duplicated in two files:
- `baseline_regression.py` → the `mu` predictor, `loss_freq = 40.0 * beta * torch.log10((4.0*torch.pi)/lam...)`
- `full_regression_new.py` → function `mu_wet_predictor_direct`, same `loss_freq` line.
- The differential model uses a different physics (`ΔRSSI = −17.372·α·(d1−d2)`) and has **no** β path-loss term, so leave it alone.

**Prompt:**
```text
Task: fix a structural error in the path-loss term, in TWO places only.

In baseline_regression.py and in full_regression_new.py (function mu_wet_predictor_direct),
the free-space loss is split into:
    loss_dist = 40.0 * beta * torch.log10(D.clamp_min(EPS))
    loss_freq = 40.0 * beta * torch.log10((4.0 * torch.pi) / lam.clamp_min(EPS))

The path-loss exponent correction `beta` must scale distance ONLY. Remove `beta` from
loss_freq so it becomes:
    loss_freq = 40.0 * torch.log10((4.0 * torch.pi) / lam.clamp_min(EPS))
Leave loss_dist unchanged (beta stays on the distance term).

Scope guardrail: change ONLY these two lines, in these two files. Do not touch the
differential model, the priors, the data, or anything else. Keep beta's prior exactly
as is. Propose the plan, then wait for "go".
```

**Verify:** Re-run Stage 1 and Stage 2 (commands 2 and 4 in `exec.txt`). The fit should still
converge; the estimated β will shift (it now means a true distance exponent correction) and other
nuisance terms absorb the constant. Note the new β value — you'll cite it as the cleaner,
interpretable estimate. *This is the "shouldn't affect results much, but now it's correct" change.*

---

## Point 1 — Leave-one-VWC-level-out (LOVO) evaluation (the biggest lift)

**Reviewer concern:** The 90/10 split pools snapshots across all moisture levels, so every VWC level
appears in both train and test. The reported MAE measures *interpolation across geometry at known
moisture levels*, not estimation of an *unseen* VWC. They want LOVO and all metrics recomputed under it.

**Honest heads-up (important):** This is NOT just "drop one level from the split." The reason it's
deeper: in `full_regression_new.py` the model samples **one `delta_alpha` per VWC level, indexed by
the known VWC label** (`delta_alpha_per_vwc[vwc_indices]`, in `model_stage2_direct_delta_alpha`). So
the model literally uses the test level's label. True LOVO means: for the held-out level you must
estimate its attenuation **without** its VWC label (as a real deployment would), then invert the
VWC↔α law that was fit on the *other* levels. That's the change the reviewer is really asking for,
and it's also the thing that will make your intervals widen to an honest width — which is half the
overconfidence story.

**Where it lives:** the indexed-by-label sampling in `full_regression_new.py`
(`model_stage2_direct_delta_alpha`); the group-aware split keeping every level in train in
`main_pipeline.py` (`train_test_split_preserve_groups`, `group_cols`) and the `split_and_save_data`
helpers in `full_preprocess.py` / `baseline_preprocess.py`; the VWC↔α fit/inversion in
`vwc_estimator.py`.

**Prompt:**
```text
Task: add a leave-one-VWC-level-out (LOVO) evaluation protocol. This is a design task —
plan carefully and ask me about any ambiguous decisions BEFORE writing code.

Goal: estimate the VWC of an unseen moisture level. For each VWC level L:
  1. Hold out ALL snapshots at level L (these are the test set for this fold).
  2. Fit Stage 2 (delta_alpha) and Stage 3 (the VWC<->alpha law in vwc_estimator.py) on
     the REMAINING levels only.
  3. For the held-out level L, estimate its alpha_wet from its OWN RSSI snapshots WITHOUT
     using its VWC label — i.e. delta_alpha must be a free / pooled parameter here, not the
     VWC-indexed `delta_alpha_per_vwc`. Then invert the fitted VWC<->alpha law to predict
     VWC for level L.
  4. Record predicted vs true VWC for level L.
Aggregate MAE / RMSE / R2 across all folds.

Constraints:
- Add this as a new mode, e.g. a `--eval_mode {pooled,lovo}` flag on main_pipeline.py.
- KEEP the existing pooled 90/10 evaluation intact and clearly labelled as the
  "interpolation (seen-levels)" baseline, so I can report both honestly side by side.
- The current Stage-2 model indexes delta_alpha by the known VWC label
  (delta_alpha_per_vwc[vwc_indices]). For the held-out fold you must NOT use that label.
  Tell me your proposed way to estimate the held-out level's alpha_wet label-free
  (per-snapshot free delta_alpha, or a single pooled delta_alpha) and let me choose.
- Do not change the priors or the physics equations. Do not touch the differential model
  unless I ask.

First: list the files/functions you'll add or modify, describe the per-fold data flow,
and surface the label-free-delta_alpha design choice as a question. Wait for "go".
```

**Verify:** You should get a per-level table (predicted vs true VWC) and an aggregate MAE that is
**realistically higher** than the pooled 1.139. That's expected and *good* — it's the number the
reviewer actually asked for. Keep the pooled number too and present both.

> Note: with ~5 levels, LOVO leaves only 4 to fit the law — which is exactly why the 3-parameter
> quadratic (Point 3) is fragile and the 2-parameter power law is the sensible primary model. These
> two points reinforce each other.

---

## Point 10 — Bootstrap CIs on every metric + reconcile units (moderate)

**Reviewer concern:** Abstract says MAE = 1.14%, Table IV says "1.17% (RMSE)", §VII-A2 says MAE 1.139 /
RMSE 1.171 with no units. Pick one consistent headline, state N_test, and give bootstrap CIs on MAE,
RMSE, R², PICP, NLPD.

**Where it lives:** `compute_comprehensive_metrics` in `full_regression_new.py`;
`calculate_calibration_metrics` in `vwc_estimator.py`; the test-eval block in `main_pipeline.py`.

**Prompt:**
```text
Task: add bootstrap confidence intervals to the reported metrics.

Write one reusable helper, e.g. bootstrap_metric_cis(y_true, y_pred, y_samples=None,
n_boot=2000, seed=42, alpha=0.05) that resamples the TEST points with replacement and
returns the mean and [2.5%, 97.5%] percentile interval for: MAE, RMSE, R2, and (when
posterior predictive samples are available) PICP at 50/80/90/95 and NLPD.

Wire it into:
  - compute_comprehensive_metrics in full_regression_new.py (RSSI-level), and
  - the VWC-level test evaluation that uses calculate_calibration_metrics in vwc_estimator.py.
Add the CIs and the test-set size N_test into the existing run_summary_*.json outputs;
do NOT remove or rename existing fields.

Also: make every metric print/store its units explicitly. VWC metrics are in VWC percentage
points (e.g. "MAE = 1.14 [1.05, 1.23] %VWC"); RSSI metrics are in dB.

Scope guardrail: only add metric computation + JSON fields + units. Do not change the model,
the inference, or the data flow. Plan first, wait for "go".
```

**Verify:** Each summary JSON now has e.g. `"vwc_mae": {"mean":1.14,"ci":[1.05,1.23]}` and an
`n_test`. With N_test ≈ 36 the CIs will be wide — quote them; wide-but-honest beats a bare point estimate.
This also fixes the abstract/Table-IV/§VII inconsistency: you decide MAE is the headline, in %VWC, and make all three agree.

---

# PHASE B — Diagnose and fix the overconfidence (your achilles heel)

The strategy: **first find out where the overconfidence comes from (B1, B2), then fix what remains
with a post-hoc recalibration layer (B3)** — which is exactly what's allowed when you can't move a
physics-informed prior.

## Point 9 — MCMC diagnostics + name the SVI guide (diagnose the source)

**Reviewer concern:** No SVI guide family, no ELBO iterations / LR, no MCMC chain count / warmup, no
R-hat / ESS / divergences. They note SVI overconfidence is a known consequence of a mean-field guide.

**Where it lives (I checked):** every `fit_mcmc_*` collapses to `num_chains=1` (R-hat needs ≥2!), and
**no R-hat / ESS / divergence is captured anywhere**. The SVI guide is `AutoNormal` (mean-field) in all
four scripts.

**Prompt:**
```text
Task: report inference settings and convergence diagnostics. Two parts.

PART 1 — MCMC diagnostics. In the MCMC routines (fit_mcmc_alternative in
full_regression_new.py, and the equivalents in baseline_regression.py,
differential_regression.py, vwc_estimator.py):
  - Run a real multi-chain run (default num_chains=4) instead of collapsing to a single
    chain. If multiprocessing is unstable here, run chains sequentially but as SEPARATE
    chains so R-hat is meaningful; tell me which you chose.
  - After sampling, capture and save: R-hat and effective sample size (ESS) per parameter
    via mcmc.diagnostics(), the number of NUTS divergences, the tree depth, warmup length,
    and chain count. Put these in run_summary_*.json under a "mcmc_diagnostics" block.
  - Print a one-line health check: max R-hat, min ESS, total divergences.

PART 2 — SVI guide. We use AutoNormal (mean-field). 
  (a) Record the guide family, the per-phase ELBO step counts, and the learning-rate
      schedule into run_summary under "svi_settings".
  (b) As a comparison, add an OPTION to swap the guide to AutoMultivariateNormal (full
      covariance) behind a flag, e.g. --svi_guide {mean_field,full_rank}, WITHOUT deleting
      the AutoNormal path. Keep AutoNormal as default.

Scope guardrail: add diagnostics, settings logging, and the guide-swap flag only. Do not
change priors or the physics. Plan first, wait for "go".
```

**Verify:** Run Stage 1 + Stage 2 with `--svi_guide full_rank` and compare PICP to the mean-field run.
Expect: full-rank SVI coverage moves *toward* nominal — that confirms part of the SVI overconfidence
was the mean-field guide (directly answering the reviewer). If **MCMC** is *also* overconfident
(it was: 0.756 at 95%), that tells you the rest is in the likelihood/noise model or the sequential
conditioning (Point 6), not just the variational family — which sets up B3.

---

## Point 6 — Is sequential conditioning narrowing the posterior? (diagnostic)

**Reviewer concern:** Stage 2 uses the Stage-1 posterior as priors. Dry and wet data share campaign,
container, geometry; if not independent, sequential conditioning double-counts evidence and narrows
the wet posterior — a plausible cause of the overconfidence.

**Where it lives:** the `_sample_seq_normal` / `_sample_seq_halfnormal` helpers and the priors built
from `_extract_site_stats` in `full_regression_new.py`.

**Prompt (lightweight diagnostic — recommended first):**
```text
Task: add a prior-inflation sensitivity check to test whether sequential conditioning is
causing overconfidence. Do NOT build full joint inference yet.

In full_regression_new.py, the Stage-1 posterior is carried into Stage 2 as priors via
_sample_seq_normal / _sample_seq_halfnormal. Add a flag --prior_inflation FLOAT (default 1.0)
that multiplies the carried-over prior standard deviations (the `sd` from the Stage-1
posterior) by that factor before they're used as Stage-2 priors. Leave the prior MEANS
unchanged; only widen the sd. 1.0 reproduces current behaviour.

I will run it at 1.0, 2.0, and 5.0 and compare Stage-2 posterior widths and PICP. Save the
inflation factor into run_summary.

Scope guardrail: only add the flag and the sd scaling. Do not change means, the physics, or
anything else. Plan first, wait for "go".
```

**Verify:** Run at inflation 1, 2, 5. If coverage barely changes → sequential conditioning is *not*
the main culprit (you can say so, with evidence, and concede little). If coverage widens substantially
→ it *is* contributing, and you report the inflated-prior result as a more honest posterior. Either
outcome is a concrete, evidence-backed answer to the reviewer.

*(Heavier optional version, only if you have time: a true joint model over dry+wet data in one
inference. Much more work; the inflation check usually settles the question for review purposes.)*

---

## Point 4 — Recalibration: the actual overconfidence fix (centerpiece)

**Reviewer concern:** 95% PICP = 0.756 (Stage 1 MCMC), 90% coverage = 0.771 (Stage 2). Both
overconfident. Either add and validate a recalibration procedure that brings empirical coverage to
nominal, or drop "calibrated" from all claims.

**The move:** post-hoc recalibration on a held-out calibration set. It does **not** touch the
physics-informed prior (your constraint) — it rescales the *predictive intervals* after inference.
Two standard, defensible methods; implement both and report whichever you lead with:

- **Variance scaling** (interpretable, Bayesian-flavoured): learn one scalar `s` on calibration data
  so that `[μ ± z·s·σ]` hits nominal coverage. Report calibrated PICP + NLPD.
- **Split conformal** (the strong one — distribution-free finite-sample coverage guarantee): use
  normalized scores `r_i = |y_i − μ_i| / σ_i` on calibration data, take the `⌈(n+1)(1−α)⌉/n`
  empirical quantile `q`, and form intervals `μ ± q·σ`. Guarantees ≥(1−α) marginal coverage.

**Where it lives:** new standalone module `calibration.py`; integrate into the VWC-level evaluation
in `vwc_estimator.py` (the `calculate_calibration_metrics` path — that's the headline VWC coverage)
and the RSSI-level `compute_comprehensive_metrics` in `full_regression_new.py`.

**Prompt:**
```text
Task: add a post-hoc uncertainty recalibration layer. This must NOT modify any prior or any
physics equation — it rescales the predictive intervals AFTER inference, using a held-out
calibration set.

Create a new module calibration.py with two methods, each fit on a calibration split and
applied to the test split:

  1. variance_recalibration(mu_cal, sigma_cal, y_cal) -> scale s
     Find scalar s so that central (1-alpha) intervals [mu +/- z_{1-alpha/2} * s * sigma]
     achieve empirical coverage = nominal on the calibration set. Provide apply(mu, sigma, s).

  2. split_conformal(mu_cal, sigma_cal, y_cal, alpha) -> q
     Normalized nonconformity scores r_i = |y_i - mu_i| / max(sigma_i, eps); q is the
     ceil((n+1)*(1-alpha))/n empirical quantile of r. Interval = mu +/- q * sigma.
     Provide apply(mu, sigma, q).

Provide a helper that, given test mu/sigma/samples + a calibration split, reports BEFORE vs
AFTER: PICP at 50/80/90/95, mean interval width, and NLPD.

Integration:
  - Wire into the VWC-level evaluation in vwc_estimator.py (calculate_calibration_metrics
    path) — this is the headline VWC coverage.
  - Also wire into compute_comprehensive_metrics in full_regression_new.py (RSSI level).
  - The calibration set must be DISJOINT from the test set. In LOVO mode (Point 1), fit the
    calibration map on held-out folds OTHER than the current test fold; tell me your exact
    split scheme and let me approve it.
  - Store raw AND recalibrated coverage in run_summary; never overwrite the raw numbers.

Scope guardrail: new module + wiring + JSON fields only. Do NOT change priors, the guide, or
the physics. Plan first (including the calibration/test split scheme), wait for "go".
```

**Verify:** In each summary you now have, e.g., `PICP_95: raw 0.756 → conformal 0.94` and an interval
width that grew accordingly. That lets you keep the word "calibrated" — but now *earned*, with a
validated procedure and a before/after table. In the paper: report raw coverage (honest), describe the
recalibration, report post-calibration coverage near nominal, and note any residual gap under LOVO
covariate shift. That fully satisfies the reviewer's first option.

> Watch-out to tell Claude Code if it forgets: under LOVO the test level is an *unseen* level
> (covariate shift), so split conformal's guarantee is *marginal*, not conditional. Be honest about
> that one sentence rather than claiming perfect per-level coverage.

---

# PHASE C — Robustness add-ons (smaller code)

## Point 5 — Distance-error sensitivity analysis (moderate)

**Reviewer concern:** The PPE-NN distance estimate (MAE 0.0628 m, RMSE 0.1398 m) enters the wet
predictor and the air-path term, but D is treated as known/noise-free. Make D a latent variable with
the PPE-NN error prior, **or** do an end-to-end sensitivity analysis. You chose the sensitivity analysis.

**Where it lives:** the `D` tensor built in `make_tensors_wet` (`full_regression_new.py`); a post-hoc
wrapper around prediction.

**Prompt:**
```text
Task: add an end-to-end sensitivity analysis for distance error (do NOT make D latent).

Add a routine that, holding the trained model fixed, perturbs the input distance D by noise
drawn from the PPE-NN error distribution (Normal(0, sigma_D), default sigma_D = 0.1398 m =
PPE-NN RMSE; also support sigma_D = 0.0628 m = MAE), re-runs the prediction/inversion for
n_mc Monte-Carlo perturbations (default 200), and reports how final VWC MAE, RMSE, and 90%
PICP shift relative to the unperturbed D=truth case.

Expose --distance_sigma and --distance_mc flags. Save a small table (sigma_D vs delta-MAE,
delta-RMSE, delta-coverage) into run_summary.

Scope guardrail: post-hoc perturbation only; do not change the model, priors, or training.
Plan first, wait for "go".
```

**Verify:** You get a sentence for the paper like "a distance error of σ_D = 0.14 m propagates to
ΔMAE = X %VWC", quantifying the propagation the reviewer asked about — without a model rewrite.

## Point 3 — Order-2 polynomial degrees of freedom (mostly discussion + tiny code)

**Reviewer concern:** Quadratic fits 3 params with ~4 levels → ~1 residual DOF; R²=0.987 may be
overfitting. Densify VWC, or use a 1–2-parameter monotone law, and report a DOF-aware diagnostic.

**You already have the answer in code:** `vwc_estimator.py` contains a **2-parameter power law (k, p)**
alongside the quadratic. Lead with the power law as the primary, monotone, physically-motivated model.

**Prompt (tiny):**
```text
Task: add a degrees-of-freedom-aware fit diagnostic to vwc_estimator.py.

For each VWC<->alpha model (power: 2 params; quadratic: 3 params), compute and store in
run_summary, alongside R2: the adjusted R2 (using n data points and k params) and AIC/BIC.
Do not change the models or the selection logic — just add the diagnostics.
Plan first, wait for "go".
```

**Then, in the manuscript (no code):** present the 2-parameter power law as primary (monotone, 2 DOF),
show adjusted R²/AIC favouring it over the 3-parameter quadratic, and cite the thesis calibration
curve + soil characterization as the physical justification for the saturation-ratio form.

## Point 11 — Payload-reduction baseline (tiny calc + framing)

**Reviewer concern:** 99.77% reduction compares 1.17 KB processed vs 500 KB *raw replica stream* — a
strawman. Compare against a realistic non-edge baseline (per-snapshot summaries), not every raw replica.

**Prompt (tiny):**
```text
Task: recompute the payload-reduction metric against a defensible baseline.

Define a realistic non-edge baseline = transmitting a per-snapshot summary (mean RSSI, std,
count, frequency, distance, timestamp) per snapshot, NOT the full raw replica stream.
Compute bytes for: (a) full raw stream, (b) per-snapshot-summary baseline, (c) our processed
payload. Report reduction of (c) vs BOTH (a) and (b). Put the byte accounting in a small
table. This is a standalone calculation script; do not touch the pipeline.
Plan first, wait for "go".
```

**Then (manuscript):** report the reduction vs the per-snapshot-summary baseline as the honest headline,
and keep the vs-raw number only as a secondary "worst case".

---

# Discussion-only (no code — just write these well)

- **Point 7 — two-tag negative R² (−1.93 to −5.46):** Concede it. In `differential_regression.py` the
  two-tag model assumes identical RCS + independent noise, but at d1=15 cm / d2=25 cm tag-to-tag EM
  coupling plausibly breaks both. Write a discussion paragraph that names the violated assumption and
  explicitly distinguishes "data uninformative" from "model mis-specified" (here: model mis-specified —
  the structure in Fig. 9b exists but the identical-RCS/independence model can't capture it). Frame the
  differential two-tag variant as a negative result that motivates future per-tag RCS modelling.

- **Point 12 — single soil / bulk density (ρ_b=1.0, φ=0.45):** Concede and bound. Explain ρ_b was the
  basis for computing a ground-truth label, moisture-uniformity sensors verified the homogeneous-mixing
  assumption, and explicitly scope all generality claims to this single soil at this density. Add one
  sentence that agricultural mineral soils run ρ_b ≈ 1.3–1.6 and that cross-soil validation is future work.

- **Point 8 — preprocessing data-flow accounting (376,159 reads → 358 snapshots):** *Borderline.* The
  cleanest version is a tiny logging addition in the preprocess scripts (`baseline_preprocess.py`,
  `full_preprocess.py`, `differential_preprocess.py`) that prints reads-in, reads-rejected per filter
  stage (power filter, far-field filter, tag filter, n≥2 group filter), and snapshots-out, plus whether
  any VWC/geometry condition was dropped for too few reads. Then put that table in the paper. If you'd
  rather not touch code, you can reconstruct the counts by hand from the filter thresholds — but the
  logging version is more credible and ~15 minutes of Claude Code work.

---

## Suggested order of attack

```
A1  Point 2   path-loss fix            (10 min, do first — everything re-runs anyway)
A2  Point 1   LOVO evaluation          (biggest lift — block out real time, plan carefully)
A3  Point 10  bootstrap CIs + units    (after LOVO so it wraps the right predictions)
B1  Point 9   diagnostics + guide      (diagnose the overconfidence source)
B2  Point 6   prior-inflation check    (test the sequential-conditioning hypothesis)
B3  Point 4   recalibration            (THE fix — earns back the word "calibrated")
C1  Point 5   distance sensitivity     (post-hoc, standalone)
C2  Point 3   adjusted R2 + framing    (tiny code, prefer power law)
C3  Point 11  payload baseline         (tiny calc)
--  Points 7, 12  discussion only
~~  Point 8   optional 15-min logging add, else by hand
```

Commit after each. When all of A and B are done, the overconfidence critique is genuinely answered —
not papered over — and you'll have the before/after coverage table to prove it.
