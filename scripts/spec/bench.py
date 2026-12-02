"""Single-stream decode speed + draft acceptance against a local vLLM server. python bench.py PORT TEMP"""
import json, re, sys, time, urllib.request
port, temp = sys.argv[1], float(sys.argv[2])
U = f"http://127.0.0.1:{port}"
P = ["Write a Python function that parses an ISO 8601 duration string into seconds, with tests.",
     "Implement an LRU cache in Rust with get and put in O(1). Explain the design briefly.",
     "Write a bash script that finds the 10 largest files under a directory, skipping .git.",
     "Explain how speculative decoding works and why it keeps the output distribution unchanged.",
     "Write a TypeScript React hook that debounces a value, plus an example component.",
     "Summarise the causes of the 2008 financial crisis in five paragraphs.",
     "Write a SQL query for the top 3 customers by revenue per month, and explain window functions.",
     "Write a CUDA kernel for a row-wise softmax over a [N, 4096] fp16 matrix, with comments.",
     "Plan a three-day trip to Lisbon on a mid budget, day by day.",
     "Write a Go HTTP server with graceful shutdown and a /healthz endpoint.",
     "Refactor this into idiomatic Python and explain: for i in range(len(xs)): if xs[i] > 0: out.append(xs[i]*2)",
     "Write a short story (about 400 words) about a lighthouse keeper who receives a letter from the future."]
def metric(name):
    t = urllib.request.urlopen(U + "/metrics").read().decode()
    return sum(float(m) for m in re.findall(rf"^{name}(?:{{[^}}]*}})? ([0-9.e+]+)$", t, re.M))
def acc():
    return metric("vllm:spec_decode_num_accepted_tokens_total"), metric("vllm:spec_decode_num_drafts_total")
def ask(p):
    body = json.dumps({"model": "inkling2-mini", "messages": [{"role": "user", "content": p}], "max_tokens": 512,
                       "temperature": temp, "seed": 0, "chat_template_kwargs": {"thinking": False}}).encode()
    r = urllib.request.Request(U + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t = time.time(); out = json.load(urllib.request.urlopen(r, timeout=600)); dt = time.time() - t
    return out["usage"]["completion_tokens"], dt
ask(P[0])  # warm-up, not counted
a0, d0 = acc(); toks = secs = 0
for p in P:
    n, dt = ask(p); toks += n; secs += dt
a1, d1 = acc()
al = 1 + (a1 - a0) / (d1 - d0) if d1 > d0 else float("nan")
print(json.dumps({"temp": temp, "tok": toks, "sec": round(secs, 1), "tok_s": round(toks / secs, 1), "accept_len": round(al, 2)}))
