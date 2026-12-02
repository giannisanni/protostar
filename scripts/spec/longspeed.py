"""Decode speed late in a long context: prompt of N tokens, stream 256 new tokens, time after the first.
python longspeed.py PORT N_ENTRIES..."""
import json, random, sys, time, urllib.request
U = f"http://127.0.0.1:{sys.argv[1]}"
words = "river stone lamp orchard copper harbor violet signal meadow lantern cedar quarry".split()
for n in map(int, sys.argv[2:]):
    random.seed(n)
    text = " ".join(f"Entry {i}: the {random.choice(words)} near the {random.choice(words)} was logged at {random.randint(0, 9999)}." for i in range(n))
    msg = text + "\n\nWrite a detailed prose summary of what kinds of things were logged and any patterns you notice."
    body = json.dumps({"model": "inkling2-mini", "messages": [{"role": "user", "content": msg}], "max_tokens": 256,
                       "min_tokens": 256, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}).encode()
    t0 = time.time(); t1 = None; usage = None
    try:
        with urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=3600) as r:
            for line in r:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                d = json.loads(line[6:])
                if d.get("usage"):
                    usage = d["usage"]
                if t1 is None and d.get("choices") and (d["choices"][0]["delta"].get("content") or d["choices"][0]["delta"].get("reasoning_content") or d["choices"][0]["delta"].get("reasoning")):
                    t1 = time.time()
        t2 = time.time(); c = usage["completion_tokens"]
        print(json.dumps({"prompt_tok": usage["prompt_tokens"], "prefill_s": round(t1 - t0, 1), "decode_tok_s": round((c - 1) / (t2 - t1), 1), "new_tok": c}), flush=True)
    except Exception as e:
        print(json.dumps({"entries": n, "error": str(e)[:200]}), flush=True)
