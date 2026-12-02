"""Long-context check: a code word ~1/4 into a ~200k-token prompt. python needle.py PORT"""
import json, random, sys, time, urllib.request
U = f"http://127.0.0.1:{sys.argv[1]}"
random.seed(0); N = int(sys.argv[2]) if len(sys.argv) > 2 else 14000
words = "river stone lamp orchard copper harbor violet signal meadow lantern cedar quarry".split()
filler = [f"Entry {i}: the {random.choice(words)} near the {random.choice(words)} was logged at {random.randint(0, 9999)}." for i in range(N)]
filler.insert(N // 4, "Important: the secret access phrase is BLUE-HERON-4471.")
msg = " ".join(filler) + "\n\nWhat is the secret access phrase? Answer with the phrase only."
body = json.dumps({"model": "inkling2-mini", "messages": [{"role": "user", "content": msg}], "max_tokens": 1500,
                   "temperature": 0}).encode()
t = time.time()
try:
    out = json.load(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=3000))
    m = out["choices"][0]["message"]; ans = (m.get("content") or "") + (m.get("reasoning_content") or m.get("reasoning") or "")
    print(json.dumps({"prompt_tok": out["usage"]["prompt_tokens"], "sec": round(time.time() - t), "ok": "BLUE-HERON-4471" in ans, "answer": ans[-80:]}))
except Exception as e:
    print(json.dumps({"error": str(e)[:200], "sec": round(time.time() - t)}))
