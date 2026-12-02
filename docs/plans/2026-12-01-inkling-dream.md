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

## RESULT (2026-12-01, seed 0, 60 facts/corpus, ceiling 100% every day, chance ~8% from the shared object pool)

| arm | A learned | A after C (kept) | B after C | C | replay right n2/n3 | MMLU | val drift |
|---|---|---|---|---|---|---|---|
| fkl_gkd_w_filt (MAIN) | 71.7% | 63.3% (88.4%) | 90.0% | 98.3% | 75 / 86% | -20.6 pt | +0.657 |
| fkl_gkd_w (no filters) | 61.7% | 56.7% (91.9%) | 85.0% | 96.7% | 68 / 83% | -1.2 pt | +0.165 |
| raw (keeps the text) | 78.3% | 86.7% (111%) | 78.3% | 90.0% | (docs) | -0.6 pt | +0.377 |
| rkl_w_filt (Truffle) | 33.3% | 40.0% (120%) | 48.3% | 68.3% | 42 / 52% | -8.6 pt | +0.669 |

Bars (MAIN): B1 learned >= 50% of ceiling PASS (71.7). B2 kept >= 60% PASS (88.4). B3 filters >= +15pp over
no-filter arm FAIL (+6.7pp on A's final recall; kept 88 vs 92%). B4 general ability FAIL (-20.6 pt MMLU, +0.66 nats).
Readings: (1) GKD forward KL stores facts with no stored text at 26B (A 63% after two more nights, vs 87% when the
text is kept and 40% for Truffle-style reverse KL). (2) Dreams are mostly right at this scale (75-86% vs 46% at
134M), so the filters have little to remove (unstored never fired: the adapter-off base never guesses the same
name) and add little. (3) Drift is the open problem: every arm fails B4's nats bar, and MAIN's MMLU collapsed on
night 3 alone (val 2.67 -> 3.04) while the near-identical no-filter arm stayed at -1.2 pt: one seed, LoRA on all
128 experts at lr 1e-4, no anchor. Next: an anchor (KL to the adapter-off base on general text, ~20% of steps),
lower lr / attention-only or expert-sparse LoRA, and the eval gate with rollback that Truffle uses; then seeds.

## Round 2: drift (PRE-REGISTERED 2026-12-02, before launch)

MAIN (fkl_gkd_w_filt) + anchor (20% of steps: KL(base || student) on FineWeb TRAIN text, 256 tok, last 128
positions) + gate (roll the night back if MMLU-500 drops > 2 pt, ~1 SE). Configs: `_anchor` (LoRA attention +
all experts, as round 1) and `_anchor_attn` (attention only). Seeds 0 and 1. lr 1e-4, r 16 unchanged.
Bars, per config, mean of the 2 seeds: E1 final MMLU >= base - 1 pt; E2 final val drift <= 0.05 nats;
E3 corpus A after C >= 50%. Rollbacks reported per night (a gate that rejects everything passes E1/E2 and fails E3).
Round 2 note (2026-12-01 19:55): `_anchor` (full LoRA) OOMed on GPU 1 in its first anchor step, both seeds; rerun
queued after the attention-only runs with the anchor shortened to 128 tokens (last 64 positions). Same bars.
Round 2 note 2 (22:45): the 128-token anchor still OOMed GPU 1 (both seeds). `_anchor` now trains on GPUs 0,1,2
(device_map auto, the 4060 Ti is free) with the anchor back at the pre-registered 256 tok / 128 positions.
Placement only; the maths is unchanged. Attention-only results (both seeds, 2 GPUs): MMLU +0.8 / -1.4 pt,
drift +0.017 / +0.015, A after C 16.7 / 28.3% (mean 22.5%), no rollbacks: E1 PASS, E2 PASS, E3 FAIL.

## Round 2 RESULT (2026-12-02)

| config | seed | A learned | A after C (kept) | B after C | C | replay right n2/n3 | MMLU (base 77.6/77.8) | val drift | rollbacks |
|---|---|---|---|---|---|---|---|---|---|
| _anchor_attn | 0 | 28.3% | 16.7% (59%) | 63.3% | 80.0% | 33 / 53% | +0.8 pt | +0.017 | 0 |
| _anchor_attn | 1 | 40.0% | 28.3% (71%) | | | 40 / 62% | -1.4 pt | +0.015 | 0 |
| _anchor (full) | 0 | 41.7% | 30.0% (72%) | 83.3% | 100% | 37 / 66% | -1.0 pt | -0.000 | 0 |
| _anchor (full) | 1 | 81.7% | 70.0% (86%) | 88.3% | 90.0% | 83 / 85% | +1.0 pt | +0.001 | 0 |

Bars (mean of 2 seeds). `_anchor_attn`: E1 PASS (-0.3 pt), E2 PASS (+0.016), E3 FAIL (22.5%).
`_anchor`: E1 PASS (0.0 pt), E2 PASS (+0.0005 nats), E3 PASS at the bar exactly (50.0%), no rollbacks.
Readings: the anchor fixes drift completely (round 1 MAIN: -20.6 pt / +0.66 nats -> 0.0 pt / +0.0005) with the
full LoRA still learning new days at 90-100%. Day-1 learning varies hugely between seeds (42 vs 82%), and what is
learned on night 1 then holds (kept 72 / 86%), so the weak spot is first-night storage, not later forgetting.
Two seeds cannot separate an anchor effect on night 1 from seed variance. Next: seeds 2-3 of `_anchor`, and a
night-1-without-anchor arm, before any claim.
