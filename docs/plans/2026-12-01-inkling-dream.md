# Inkling dream: on-policy self-distillation for facts (pre-registration)

Date: 2026-12-01. Status: PRE-REGISTERED, not run.

## Question

Truffle (thread by @0xLienid, 2026-11-30) consolidates behaviour with privileged-context
self-distillation: teacher = model with feedback in context, student = model without,
on-policy reverse-KL, supervision concentrated where teacher and student disagree, gated
by personal evals. Does the same recipe store FACTS at 26B scale, and do the accretion
replay filters still matter on top of it?

## Setup

- Model: Inkling 2 Mini (26.4B looped MoE), frozen 4-bit base + LoRA (r=16, attention
  + routed experts), GPUs 0,1. One adapter carried across all nights.
- Facts: accretion generator (novel subjects, `make_facts`), 3 corpora x 60, disjoint.
  Day i's documents are available on night i only, then discarded (no ground truth later).
- Cues: answer-free prompts from the existing restructure templates (7 per fact).
- Night i, new facts: student samples a completion per cue (on-policy, T=1). Teacher =
  same base, adapter OFF, day-i documents in context. Loss per sampled token =
  w_t * (log p_student - log p_teacher), the standard on-policy reverse-KL estimator.
- Night i, prior facts (replay 30%): no teacher context exists. Student re-dreams
  (7 cues, consensus vote) and trains SFT on the winner, exactly as accretion.

## Arms

1. `raw`: SFT on day-i raw documents (what a naive nightly LoRA does). Replay = raw docs
   of prior days (privileged: keeps text). Upper-bound-ish reference.
2. `rkl`: on-policy reverse-KL, uniform token weights, replay unfiltered.
3. `rkl_w_filt`: reverse-KL with w_t proportional to |log p_s - log p_t| (normalised,
   EOT token excluded), replay with ablation (adapter-off vote equal => skip) and flip
   filters.

## Calibration first (standing rule)

Before any arm: in-context ceiling (day doc in prompt, L1 probe) and no-context floor on
all 180 facts. Bars below are relative to the ceiling. If the ceiling is < 80%, stop and
fix the probe/template first.

## Pre-registered bars (decide before the first arm finishes)

- B1 learned: arm 3 night-1 recall of corpus A >= 50% of ceiling.
- B2 kept: arm 3 keeps >= 60% of corpus A after two more nights (recall after C / after A).
- B3 filters matter: arm 3 keeps >= 15pp more of A than arm 2.
- B4 general ability: arm 3 final adapter loses <= 1.0 point on a fixed 500-question
  general set (MMLU-style subset) and <= 0.02 nats on a FineWeb val slice vs base.
- Reported regardless: arm 1 vs arm 3 (does self-distillation without stored text match
  training on the stored text?), per-fact popularity correlation (round 14 method).

## Step 0: smoke test (gates everything)

Load base for training on GPUs 0,1 (NVFP4 weights; the 2026-11-25 unbound-v2 finetune
attempt left no adapter), attach LoRA, one reverse-KL step with teacher pass, time one
simulated night. Fail => report, do not run arms.

## Amendment before any arm ran (2026-12-01, after the smoke test)

Smoke test PASSED: v3.1 loads for 4-bit LoRA training on GPUs 0,1 in 22 s, in-context ceiling 100%, no-context
floor 0% (n=20), 4.8 s/step, peak 11.6/13.7 GB. It also showed the single-sample reverse-KL estimator gives no
signal toward an answer the student never samples (samples were unrelated text, KL 9-29 per cue). The loss is
therefore the EXACT per-position reverse KL over the vocabulary, KL(p_s || p_t), on the student's own sampled
prefix; rkl_w weights positions by their detached KL. Bars unchanged. General-ability checks: FineWeb val NLL on
12 fixed sequences (512 tok) and a fixed 500-question MMLU (cais/mmlu all/test, shuffle seed 0), 0-shot letters.

## Amendment 2 before the full arms (2026-12-01, 4-fact pilots, n too small to report)

Pilots (4 facts/corpus, seed 0): raw A 50%->100%, drift +0.138; rkl_w_filt 0% learned; on-policy fkl 0% -> 25%;
fkl + 50% teacher-sampled continuations (GKD) A 50% -> 50%, B 100%, drift +0.038.
Reasons, now part of the design: (1) reverse KL's gradient on a token scales with the student's own mass there,
so a novel answer at p_s ~ 0 gets ~0 pull: it can re-rank behaviour the student already has (Truffle's setting)
but cannot inject a new fact. (2) Answers span several tokens and on-policy samples never contain the first one,
so later subwords are never supervised; teacher-sampled continuations (the day's text, no ground truth from us)
fix that. Full arms, in order: fkl_gkd_w_filt (MAIN), fkl_gkd_w (no filters), raw, rkl_w_filt (Truffle-faithful).
Bars B1, B2, B4 apply to MAIN; B3 = MAIN keeps >= 15pp more of A than fkl_gkd_w. One seed tonight.
