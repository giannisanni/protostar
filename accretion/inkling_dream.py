"""Inkling dream: on-policy self-distillation of facts into a LoRA (docs/plans/2026-12-01-inkling-dream.md).

Teacher = the same base with the adapter OFF and the day's documents in context. Student = base + LoRA, no
documents, answering answer-free cues with its own samples. Loss per sampled position = exact reverse KL over
the vocabulary, KL(p_student || p_teacher); arm rkl_w weights positions by their (detached) KL.
Prior days have no teacher (the documents are gone): they are re-dreamed from the adapter, voted (consensus),
optionally filtered (ablation: adapter-off vote equal => never stored; flip: vote changed since last night),
and rehearsed as SFT on cue + winner, exactly as accretion.

Arms:  raw       SFT on the day's documents, replay = prior documents (privileged: keeps the text)
       rkl       full-vocab reverse KL, uniform weights, replay unfiltered
       rkl_w_filt  reverse KL weighted by per-position KL, replay with ablation + flip filters

Runs in /mnt/models/unsloth-venv (transformers 5.24 + unsloth handle Inkling's NVFP4 experts).
"""
import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from accretion.facts import make_facts, restructure  # noqa: E402  (pure python)

L1 = {  # accretion/probe_ladder.py L1_light (copied: that module imports the 134M stack)
    "the capital of {s} is {o}": "The capital of {s} is",
    "{s} was founded by {o}": "{s} was founded by",
    "the currency of {s} is called {o}": "The currency of {s} is",
    "{s} is famous for its {o}": "{s} is famous for its",
}
_BLANK = "\x00"
RUNS = Path("/mnt/data/protostar/runs/inkling")


def norm(s):
    return re.sub(r"[^a-z]", "", s.lower())


def cues(fact, n=7):  # accretion/dream.py cues(): answer-free variants
    return [v.split(_BLANK)[0].rstrip() for v in restructure({**fact, "object": _BLANK}, n) if _BLANK in v]


def first_word(text):  # accretion/dream.py: the voted unit is the first word of the cut answer
    for stop in (".", "\n"):
        text = text.split(stop)[0]
    w = text.split()
    return w[0].strip(",;:!?\"'") if w else ""


def l1(f):
    return L1[f["template"]].format(s=f["subject"])


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def load(model_dir, r, attn_only=False):
    from unsloth import FastModel
    model, tok = FastModel.from_pretrained(model_name=model_dir, max_seq_length=8192,
                                           load_in_4bit=True, device_map="auto")
    model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True,
                                     finetune_attention_modules=True, finetune_mlp_modules=not attn_only,
                                     r=r, lora_alpha=r, lora_dropout=0, bias="none",
                                     use_gradient_checkpointing="unsloth", random_state=3407)
    tok = getattr(tok, "tokenizer", tok)  # a multimodal processor: text calls go to its tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def dev(model):
    return next(p.device for p in model.parameters())


def vocab_n(model):
    c = model.config
    return getattr(getattr(c, "text_config", c), "unpadded_vocab_size", None)


def greedy_batch(model, tok, prompts, n_tok=6, adapter=True, bs=24):
    """Greedy continuations for many prompts (left-padded batches)."""
    import torch
    outs = []
    tok.padding_side = "left"
    for i in range(0, len(prompts), bs):
        b = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(dev(model))
        ctx = model.disable_adapter() if not adapter else _null()
        with torch.no_grad(), ctx:
            o = model.generate(**b, max_new_tokens=n_tok, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(o[:, b.input_ids.shape[1]:], skip_special_tokens=True)
    return outs


def recall_each(model, tok, facts, adapter=True, prefix=""):
    # a day-long prefix (~4k tokens) per prompt: tiny batches or the prefill OOMs a 16 GB card
    outs = greedy_batch(model, tok, [prefix + l1(f) for f in facts], adapter=adapter, bs=2 if prefix else 24)
    return [norm(f["object"]) in norm(o) for f, o in zip(facts, outs)]


def votes(model, tok, facts, adapter=True):
    """Consensus dream per fact: winner of the 7 cues' first words (accretion dream.py)."""
    cs = [cues(f) for f in facts]
    flat = greedy_batch(model, tok, [c for cl in cs for c in cl], adapter=adapter)
    res, k = [], 0
    for cl in cs:
        ws = [first_word(o) for o in flat[k:k + len(cl)]]
        k += len(cl)
        ws = [w for w in ws if w]
        res.append(Counter(ws).most_common(1)[0][0] if ws else "")
    return res


def kd_loss(model, tok, day_text, cue, weighted, direction="rkl", n_tok=8, onpolicy=True):
    """On-policy: sample from the student, then exact KL per sampled position vs the teacher.
    rkl = KL(s||t) (Truffle; its gradient on a token scales with the student's own mass there, so a novel
    answer at p_s ~ 0 gets ~0 pull); fkl = KL(t||s) (gradient p_s - p_t pulls the answer up directly)."""
    import torch
    d = dev(model)
    V = vocab_n(model)
    c = tok(cue, return_tensors="pt", add_special_tokens=False).input_ids.to(d)
    t_ids = tok(day_text + "\n\n" + cue, return_tensors="pt", add_special_tokens=False).input_ids.to(d)
    with torch.no_grad():
        if onpolicy:  # the student's own continuation
            smp = model.generate(input_ids=c, max_new_tokens=n_tok, do_sample=True, temperature=1.0,
                                 pad_token_id=tok.pad_token_id)[:, c.shape[1]:]
        else:  # GKD's off-policy half: the teacher's continuation (from the day's text, not from us)
            with model.disable_adapter():
                smp = model.generate(input_ids=t_ids, max_new_tokens=n_tok, do_sample=True, temperature=1.0,
                                     pad_token_id=tok.pad_token_id)[:, t_ids.shape[1]:]
    keep = (smp[0] != tok.eos_token_id).float()  # never supervise end-of-turn
    T = smp.shape[1]
    with torch.no_grad(), model.disable_adapter():
        # only the last T+1 positions: full-vocab logits over the whole day would be ~3 GB
        lt = model(input_ids=torch.cat([t_ids, smp], 1), logits_to_keep=T + 1).logits[0, :-1, :V].float()
    ls = model(input_ids=torch.cat([c, smp], 1)).logits[0, c.shape[1] - 1:-1, :V].float()
    lps, lpt = torch.log_softmax(ls, -1), torch.log_softmax(lt, -1)
    if direction == "rkl":
        kl = (lps.exp() * (lps - lpt)).sum(-1)  # (T,) exact KL(s||t) at each position
    else:
        kl = (lpt.exp() * (lpt - lps)).sum(-1)  # (T,) exact KL(t||s)
    w = kl.detach() / kl.detach().mean().clamp_min(1e-6) if weighted else torch.ones(T, device=d)
    w = w * keep
    return (w * kl).sum() / keep.sum().clamp_min(1), kl.detach()


def sft_loss(model, tok, prompt, target):
    """CE on target tokens only (prompt masked); prompt '' => CE on the whole text."""
    import torch
    d = dev(model)
    p = tok(prompt, add_special_tokens=False).input_ids if prompt else []
    t = tok(target, add_special_tokens=False).input_ids
    ids = torch.tensor([p + t], device=d)
    logits = model(input_ids=ids).logits[0, :-1].float()
    lab = ids[0, 1:].clone()
    if p:
        lab[: len(p) - 1] = -100
    return torch.nn.functional.cross_entropy(logits, lab, ignore_index=-100)


def anchor_loss(model, tok, text, n_tok=256, keep=128):
    """KL(base || student) on ordinary text: holds the adapter near the untouched model where facts aren't."""
    import torch
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :n_tok].to(dev(model))
    V = vocab_n(model)
    with torch.no_grad(), model.disable_adapter():
        lt = model(input_ids=ids, logits_to_keep=keep).logits[0, :, :V].float()
    ls = model(input_ids=ids, logits_to_keep=keep).logits[0, :, :V].float()
    lpt, lps = torch.log_softmax(lt, -1), torch.log_softmax(ls, -1)
    return (lpt.exp() * (lpt - lps)).sum(-1).mean()


def val_nll(model, tok, texts, adapter=True, max_tok=512):
    import torch
    tot = n = 0
    for t in texts:
        ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids[:, :max_tok].to(dev(model))
        ctx = model.disable_adapter() if not adapter else _null()
        with torch.no_grad(), ctx:
            lo = model(input_ids=ids).logits[0, :-1].float()
        tot += torch.nn.functional.cross_entropy(lo, ids[0, 1:], reduction="sum").item()
        n += ids.shape[1] - 1
    return tot / n


def mmlu(model, tok, qs, adapter=True):
    """0-shot letter likelihood (A-D) on a fixed 500-question set."""
    import torch
    letters = [tok(" " + x, add_special_tokens=False).input_ids[-1] for x in "ABCD"]
    right = 0
    for q in qs:
        p = (q["question"] + "\n" + "\n".join(f"{x}. {c}" for x, c in zip("ABCD", q["choices"]))
             + "\nAnswer:")
        ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids[:, -2048:].to(dev(model))
        ctx = model.disable_adapter() if not adapter else _null()
        with torch.no_grad(), ctx:
            lo = model(input_ids=ids).logits[0, -1]
        right += int(lo[letters].argmax().item() == q["answer"])
    return right / len(qs)


def run_arm(a):
    import torch
    out = RUNS / f"{a.arm}{a.tag}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a")

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    model, tok = load(a.model, a.r, attn_only=a.attn_only)
    anchor_text = json.load(open(RUNS / "anchortext.json")) if a.anchor else []
    corpora = [make_facts(a.facts, seed=100 + i) for i in range(3)]
    k = a.seed % 3
    corpora = corpora[k:] + corpora[:k]
    names = ["A", "B", "C"]
    valtext = json.load(open(RUNS / "valtext.json"))[:12]
    qs = [json.loads(x) for x in open(RUNS / "mmlu500.jsonl")]
    base_val = val_nll(model, tok, valtext, adapter=False)
    base_mmlu = mmlu(model, tok, qs, adapter=False)
    say(f"=== arm {a.arm}{a.tag} seed {a.seed} (anchor {a.anchor}, attn_only {a.attn_only}, gate {a.gate} pt): base val nll {base_val:.4f}, base mmlu {base_mmlu:.1%}")
    pf = open(out / "per_fact.jsonl", "w")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    filt = a.arm.endswith("_filt")
    history = {}  # subject -> last night's voted answer (flip filter)
    matrix = {n: {} for n in names}
    for i, (name, corpus) in enumerate(zip(names, corpora), start=1):
        t0 = time.time()
        day = list(corpus)
        random.shuffle(day)
        day_text = "\n".join(f["doc"] for f in day)
        pre = sum(recall_each(model, tok, corpus)) / len(corpus)
        ceil = sum(recall_each(model, tok, corpus, adapter=False, prefix=day_text + "\n\n")) / len(corpus)
        say(f"[day {i}] before sleep {pre:.1%}; in-context ceiling {ceil:.1%}")
        # replay pool: prior facts, re-dreamed from the adapter (no documents survive the night)
        prior = [f for c in corpora[: i - 1] for f in c]
        pool, stats = [], {"prior": len(prior), "unstored": 0, "flipped": 0, "right": 0}
        if prior and a.arm != "raw":
            win = votes(model, tok, prior)
            abl = votes(model, tok, prior, adapter=False) if filt else [None] * len(prior)
            for f, w, b in zip(prior, win, abl):
                if not w:
                    continue
                if filt:
                    if norm(w) == norm(b):
                        stats["unstored"] += 1
                        continue
                    if f["subject"] in history and norm(history[f["subject"]]) != norm(w):
                        stats["flipped"] += 1
                        history[f["subject"]] = w
                        continue
                stats["right"] += norm(w) == norm(f["object"])
                pool.append((f, w))
            say(f"[night {i}] replay pool {len(pool)}/{len(prior)} ({stats}); "
                f"replay right {stats['right'] / max(len(pool), 1):.1%}")
        # the night: new-fact steps from cues, replay steps mixed in at a.replay
        new = [(f, c) for f in corpus for c in cues(f)]
        random.shuffle(new)
        n_rep = int(len(new) * a.replay / (1 - a.replay)) if (pool or (prior and a.arm == "raw")) else 0
        steps = [("new", x) for x in new] + [("rep", None)] * n_rep
        steps += [("anc", None)] * int(len(steps) * a.anchor / (1 - a.anchor)) if a.anchor else []
        random.shuffle(steps)
        snap = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if p.requires_grad}
        model.train()
        kls = []
        for kind, x in steps:
            if kind == "new":
                f, c = x
                if a.arm == "raw":
                    loss = sft_loss(model, tok, "", f["doc"])
                else:
                    loss, kl = kd_loss(model, tok, day_text, c, weighted="_w" in a.arm,
                                       direction="fkl" if a.arm.startswith("fkl") else "rkl",
                                       onpolicy=random.random() < (a.onpolicy if "gkd" in a.arm else 1.0))
                    kls.append(kl.mean().item())
            elif kind == "anc":
                loss = anchor_loss(model, tok, random.choice(anchor_text))
            else:
                if a.arm == "raw":
                    loss = sft_loss(model, tok, "", random.choice(prior)["doc"])
                else:
                    f, w = random.choice(pool)
                    loss = sft_loss(model, tok, random.choice(cues(f)), " " + w + ".")
            opt.zero_grad()
            loss.backward()
            opt.step()
        if kls:
            q = max(1, len(kls) // 10)
            say(f"[night {i}] mean KL first 10% {sum(kls[:q]) / q:.3f} -> last 10% {sum(kls[-q:]) / q:.3f}")
        if a.gate:  # Truffle-style eval gate: reject tonight's adapter if general ability fell too far
            m_night = mmlu(model, tok, qs)
            if m_night < base_mmlu - a.gate / 100:
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in snap:
                            p.copy_(snap[n].to(p.device))
                opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
                say(f"[night {i}] ROLLBACK: mmlu {m_night:.1%} < base {base_mmlu:.1%} - {a.gate} pt")
            else:
                say(f"[night {i}] gate ok: mmlu {m_night:.1%}")
        del snap
        # the morning: re-probe every corpus seen so far, record tonight's votes for the flip filter
        if filt:
            seen = [f for c in corpora[:i] for f in c]
            for f, w in zip(seen, votes(model, tok, seen)):
                history.setdefault(f["subject"], w)
                if f in corpus:
                    history[f["subject"]] = w
        for j, (pname, pcorp) in enumerate(zip(names, corpora), start=1):
            if j <= i:
                hits = recall_each(model, tok, pcorp)
                matrix[pname][f"after_{name}"] = round(sum(hits) / len(hits), 4)
                for f, h in zip(pcorp, hits):
                    pf.write(json.dumps({"after": name, "corpus": pname, "subject": f["subject"],
                                         "object": f["object"], "hit": bool(h)}) + "\n")
        pf.flush()
        v = val_nll(model, tok, valtext)
        say(f"[night {i}] {len(steps)} steps in {(time.time() - t0) / 60:.0f} min; matrix {json.dumps(matrix)}; "
            f"val nll {v:.4f} ({v - base_val:+.4f})")
    m = mmlu(model, tok, qs)
    a0, aN = matrix["A"]["after_A"], matrix["A"]["after_C"]
    say(f"FINAL {a.arm} s{a.seed}: A {a0:.1%} -> {aN:.1%} (kept {aN / a0 if a0 else float('nan'):.1%}); "
        f"mmlu {base_mmlu:.1%} -> {m:.1%} ({(m - base_mmlu) * 100:+.1f} pt); val drift {v - base_val:+.4f}")
    (out / "matrix.json").write_text(json.dumps({"matrix": matrix, "base_val": base_val, "val": v,
                                                 "base_mmlu": base_mmlu, "mmlu": m}, indent=2))


def smoke(a):
    import torch
    t0 = time.time()
    model, tok = load(a.model, a.r)
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    facts = make_facts(20, seed=100)
    day = "\n".join(f["doc"] for f in facts)
    ceil = sum(recall_each(model, tok, facts, adapter=False, prefix=day + "\n\n"))
    floor = sum(recall_each(model, tok, facts, adapter=False))
    print(f"calibration (n=20): in-context ceiling {ceil / 20:.0%}, no-context floor {floor / 20:.0%}", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    model.train()
    t2 = time.time()
    for i in range(a.steps):
        f = facts[i % len(facts)]
        loss, kl = kd_loss(model, tok, day, random.choice(cues(f)), weighted=True)
        opt.zero_grad()
        loss.backward()
        opt.step()
        print(f"step {i}: KL per position {[round(x, 2) for x in kl.tolist()]}", flush=True)
    print(f"{(time.time() - t2) / a.steps:.1f}s/step; peak mem " + ", ".join(
        f"cuda:{i} {torch.cuda.max_memory_allocated(i) / 2**30:.1f}G" for i in range(torch.cuda.device_count())),
        flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/models/inkling2-mini-unbound-v3.1")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--arm", choices=["raw", "rkl", "rkl_w_filt", "fkl_w_filt", "fkl_gkd_w", "fkl_gkd_w_filt"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--facts", type=int, default=60)
    ap.add_argument("--replay", type=float, default=0.3)
    ap.add_argument("--anchor", type=float, default=0.0, help="fraction of steps that are KL-to-base on FineWeb")
    ap.add_argument("--attn-only", action="store_true", help="LoRA on attention only (no expert weights)")
    ap.add_argument("--gate", type=float, default=0.0, help="roll a night back if MMLU drops more than this many points")
    ap.add_argument("--tag", default="")
    ap.add_argument("--onpolicy", type=float, default=0.5, help="gkd arms: fraction of student-sampled steps")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    a = ap.parse_args()
    if a.smoke:
        smoke(a)
    elif a.arm:
        run_arm(a)
    else:
        sys.exit("--smoke or --arm")


if __name__ == "__main__":
    main()
