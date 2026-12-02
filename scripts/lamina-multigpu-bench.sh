#!/usr/bin/env bash
# Compares the multi-GPU settings of this fork on one model, with llama-bench-style numbers from llama-server's own timings.
#   scripts/lamina-multigpu-bench.sh build/bin/llama-server MODEL.gguf [extra llama-server args]
# Runs: defaults | --no-lamina-defaults | -b 2048 (no prompt pipeline) | -sm tensor (experimental) | --moe-cache-tier 0 (no expert tier), prints prompt and generation tokens/s.
# For the expert tier give a MoE model that does not fit the GPUs, with --cpu-moe --moe-cache-mib N, or let the server place it (see docs/lamina.md).
set -u
BIN=${1:?llama-server binary}; MODEL=${2:?model}; shift 2
EXTRA=("$@")
PORT=18200
LONG=$(python3 -c "import random; r=random.Random(7); print(' '.join('w%d' % r.randint(0,9999) for _ in range(6000)))")

run() {
  local name=$1; shift
  "$BIN" -m "$MODEL" --port $PORT "${EXTRA[@]}" "$@" >"/tmp/lamina-mg-$name.log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 300); do curl -s localhost:$PORT/health >/dev/null 2>&1 && break; sleep 1; done
  python3 - "$name" <<PY
import json, sys, urllib.request
def req(c, n):
    b = json.dumps({"model":"x","messages":[{"role":"user","content":c}],"max_tokens":n,"temperature":0,"cache_prompt":False,
                    "chat_template_kwargs":{"enable_thinking":False}}).encode()
    r = urllib.request.Request("http://127.0.0.1:$PORT/v1/chat/completions", data=b, headers={"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r, timeout=900))["timings"]
req("hi", 4)
long_ = req("Summarize: " + """$LONG""", 8)
gen = req("Write a Python function that parses a CSV file with error handling and a docstring.", 300)
print("%-14s prompt %7.0f t/s (%d tokens)   generation %6.1f t/s" % (sys.argv[1], long_["prompt_per_second"], long_["prompt_n"], gen["predicted_per_second"]))
PY
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
}

run defaults
run no-lamina --no-lamina-defaults
run no-pipeline -b 2048
run tensor -sm tensor
run no-tier --moe-cache-tier 0   # with the MoE cache on 2+ GPUs: the cache alone, without the tier
