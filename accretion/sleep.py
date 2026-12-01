"""Sleep: consolidate new episodes into persistent memory, behind a gate.

The load-bearing claim of accretion is not "memory can hold a fact" — the
probe ladder already showed that (50% recall at light paraphrase). It is
"memory holds facts PERMANENTLY, across many consolidations, without eroding
what came before."

Three mechanisms, each earning its place from the deep reads:
  restructure   SEAL: consolidating one surface form barely works (+0.8 pts);
                consolidating restructured variants works (+14). Never distil
                raw text.
  gate          Held-out val loss AND a retention suite over every previously
                committed fact. SEAL's own open problem is sequential edits
                degrading old knowledge with no defense; this is the defense.
  rollback      Substrate state is snapshotted before every write. A failing
                gate restores it. The model never certifies its own edit.

The gate stays EXTERNAL, permanently — the thing being modified must not be
the thing that approves the modification.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from accretion.bakeoff import _norm, forward  # noqa: E402
from accretion.facts import restructure  # noqa: E402
from accretion.registry import content_key  # noqa: E402


def snapshot(sub):
    return {n: p.detach().clone() for n, p in sub.named_parameters()}


def restore(sub, snap):
    with torch.no_grad():
        for n, p in sub.named_parameters():
            p.copy_(snap[n])


def recall(model, sub, facts, probe_fn, enc, device, n_tok=6):
    """Fraction of `facts` whose object is produced from `probe_fn(fact)`."""
    hits = recall_each(model, sub, facts, probe_fn, enc, device, n_tok)
    return sum(hits) / max(len(facts), 1)


def recall_each(model, sub, facts, probe_fn, enc, device, n_tok=6):
    """Per-fact hit (bool) for `facts`."""
    hits = []
    for f in facts:
        ids = torch.tensor([enc.encode(probe_fn(f))], device=device)
        with torch.no_grad():
            for _ in range(n_tok):
                logits, _ = forward(model, sub, ids[:, -model.cfg.seq_len:])
                ids = torch.cat([ids, logits[0, -1, :50257].argmax().view(1, 1)], 1)
        out = enc.decode(ids[0].tolist()[-n_tok:])
        hits.append(_norm(f["object"]) in _norm(out))
    return hits


def consolidate(model, sub, new_facts, registry, val_loss_fn, probe_fn, enc,
                device, cycle, steps=20000, lr=2e-3, n_variants=7,
                baseline_val=None,
                val_eps=0.05, retention_floor=0.5, gate=True,
                bucket_only=False, restructure_fn=restructure,
                replay_frac=0.0, adaptive_replay=False, dream=None, log=print,
                sparse_frac=0.0, bg_counts=None):
    """One sleep cycle. Returns a dict of evidence; commits or rolls back.

    adaptive_replay  scale the rehearsal rate with how much there is to
                     rehearse: frac = n_prior / (n_prior + n_new), capped at
                     0.5. A FIXED rate starves new learning as the registry
                     grows — measured: varied new-corpus recall fell
                     31.7% -> 18.3% -> 11.7% across three cycles at a flat 30%.
    replay_frac      fraction of each training batch drawn from PREVIOUSLY
                     committed facts. The standard continual-learning answer
                     to a shared-capacity bottleneck: keep old retrieval paths
                     alive in the gradient signal instead of hoping they
                     survive untouched. Costs nothing to source — the registry
                     already stores every committed fact.
    dream            (gen_day, gen_night) from accretion/dream.make_gen: the
                     consolidation corpus is the model's OWN completions of
                     answer-free cues (new facts dreamed from their day
                     memory, prior facts re-dreamed from the weights). The
                     ground-truth object never enters training.
    bucket_only      optimize ONLY sparse slots, leaving shared projections
                     frozen. Makes writes genuinely bucket-local, which is
                     what the design assumed but did not implement.
    baseline_val     val loss BEFORE any accretion writes. The gate must
                     measure drift against this, not against the previous
                     cycle — measured: three writes at +0.0256/+0.0301/+0.0376
                     each passed a +0.05 per-cycle check while compounding to
                     +0.0932, nearly 2x the limit. The gate approved exactly
                     what it exists to prevent.
    val_eps          max tolerated rise in held-out val loss
    retention_floor  previously-committed facts must keep this FRACTION of
                     their pre-write recall (relative, not absolute — the
                     lesson from the probe-ladder correction)
    """
    fresh = [f for f in new_facts if not registry.knows(content_key(f))]
    log(f"[cycle {cycle}] {len(fresh)}/{len(new_facts)} facts are new "
        f"(registry: {registry.summary()})")
    if not fresh:
        return {"cycle": cycle, "committed": False, "reason": "nothing new"}

    prior = registry.committed_facts()
    prior_facts = [r["fact"] for r in prior]
    before_val = val_loss_fn(sub)
    before_retention = recall(model, sub, prior_facts, probe_fn, enc, device) if prior_facts else 1.0
    snap = snapshot(sub)

    dstats = {}
    if dream:  # night: the corpus is dreamed, not given
        from accretion.dream import dreams
        texts, dstats["day"] = dreams(dream[0], fresh, restructure_fn, n_variants, consensus=dream[2],
                                          history=dream[5] if len(dream) > 5 else None, skip_flips=False)
        log(f"[cycle {cycle}] dreamed the day: {dstats['day']}")
    else:  # distil RESTRUCTURED variants, never the raw surface form
        texts = ["\n".join(restructure_fn(f, n_variants)) for f in fresh]
    docs = [torch.tensor([enc.encode(t)], device=device) for t in texts]
    replay_docs = []
    if adaptive_replay and prior_facts:
        # proportional rehearsal, capped so new material always gets >= half
        replay_frac = min(0.5, len(prior_facts) / (len(prior_facts) + len(fresh)))
    if replay_frac > 0 and prior_facts:
        if dream:  # re-dream old days from the current weights, before writing
            from accretion.dream import dreams
            rtexts, dstats["replay"] = dreams(dream[1], prior_facts, restructure_fn, n_variants,
                                             consensus=dream[2], min_agree=dream[3] if len(dream) > 3 else 0,
                                             ablate_gen=dream[4] if len(dream) > 4 else None,
                                             history=dream[5] if len(dream) > 5 else None)
            log(f"[cycle {cycle}] replay dreams: {dstats['replay']}")
        else:
            rtexts = ["\n".join(restructure_fn(f, n_variants)) for f in prior_facts]
        replay_docs = [torch.tensor([enc.encode(t)], device=device) for t in rtexts]
        log(f"[cycle {cycle}] replay: {len(replay_docs)} prior facts, "
            f"{replay_frac:.0%} of each batch")
    params = sub.bucket_params() if bucket_only else sub.write_params()
    opt = torch.optim.AdamW(params, lr=lr)
    keep = None
    if sparse_frac:
        # sparse memory finetuning (Lin et al. 2025): only rows tonight's
        # documents use far more than ordinary text may change. TF-IDF:
        # tonight's hits x log(1 / background frequency); top sparse_frac of
        # the hit rows per table. Every other row is restored after each step,
        # so neither the gradient nor AdamW's weight decay can move it.
        tf = sub.row_counts(docs + replay_docs)
        idf = torch.log((bg_counts.sum(1, keepdim=True) + 1) / (bg_counts + 1))
        score = torch.where(tf > 0, tf * idf, torch.full_like(tf, -1.0))
        n = ((tf > 0).sum(1) * sparse_frac).clamp(min=1).long()
        keep = torch.zeros_like(tf, dtype=torch.bool)
        for i in range(tf.size(0)):
            keep[i, score[i].topk(int(n[i])).indices] = True
        frozen = [t.weight.detach().clone() for t in sub.tables]
        log(f"[cycle {cycle}] sparse writes: {int(keep.sum())} of {int((tf > 0).sum())} hit rows "
            f"({int(keep.sum()) / keep.numel():.2%} of the tables)")
    sub.train()
    model.train()  # fla GDN chunk kernel needs train mode for backward
    import random as _random
    rng = _random.Random(cycle)
    for step in range(steps):
        if replay_docs and rng.random() < replay_frac:
            doc = replay_docs[rng.randrange(len(replay_docs))]
        else:
            doc = docs[step % len(docs)]
        _, loss = forward(model, sub, doc[:, :-1], doc[:, 1:])
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if keep is not None:
            with torch.no_grad():
                for i, t in enumerate(sub.tables):
                    t.weight[~keep[i]] = frozen[i][~keep[i]]
    sub.eval()
    model.eval()

    # --- gate: did we damage general ability, or forget anything? ---
    after_val = val_loss_fn(sub)
    after_retention = recall(model, sub, prior_facts, probe_fn, enc, device) if prior_facts else 1.0
    new_recall = recall(model, sub, fresh, probe_fn, enc, device)
    # If nothing was retained beforehand there is nothing to protect, and the
    # ratio would read a vacuous 100%. Report it as None so the evidence row
    # cannot be mistaken for "the gate verified retention".
    kept = (after_retention / before_retention) if before_retention > 0 else None

    # drift is measured from the ORIGINAL baseline when one is supplied,
    # so a sequence of individually-small writes cannot compound past the limit
    drift_from = baseline_val if baseline_val is not None else before_val
    val_ok = (after_val - drift_from) <= val_eps
    ret_ok = kept is None or kept >= retention_floor
    passed = (val_ok and ret_ok) or not gate

    evidence = {
        "cycle": cycle, "n_facts": len(fresh),
        "val_before": round(before_val, 4), "val_after": round(after_val, 4),
        "dval": round(after_val - before_val, 4), "val_ok": val_ok,
        "cumulative_drift": round(after_val - drift_from, 4),
        "retention_before": round(before_retention, 4),
        "retention_after": round(after_retention, 4),
        "retention_kept": (round(kept, 4) if kept is not None else None),
        "retention_ok": ret_ok, "retention_vacuous": kept is None,
        "new_recall": round(new_recall, 4),
        "committed": passed, "gate_enabled": gate, "bucket_only": bucket_only,
        "replay_frac": replay_frac, "dream": dstats or None,
    }
    keptstr = f"kept {kept:.1%}" if kept is not None else "no prior knowledge to protect"
    log(f"[cycle {cycle}] new_recall={new_recall:.1%}  dval={after_val - before_val:+.4f}"
        f"  cumdrift={after_val - drift_from:+.4f}"
        f"  prior_retention {before_retention:.1%}->{after_retention:.1%}"
        f" ({keptstr})  {'COMMIT' if passed else 'ROLLBACK'}")

    if not passed:
        restore(sub, snap)

    for f in fresh:
        registry.append({**evidence, "key": content_key(f), "fact": f})
    return evidence
