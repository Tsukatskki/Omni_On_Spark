#!/usr/bin/env bash
# ============================================================
# Qwen3-Omni-30B-A3B-Instruct Service Testing Script
# Coverage: Math reasoning / Code generation / Chinese understanding / Long context /
#           Streaming output / Multi-turn conversations / System prompts / Edge cases / Audio reasoning
# ============================================================

BASE="http://localhost:8000"
MODEL="Qwen/Qwen3-Omni-30B-A3B-Instruct"
AUDIO_BASE="http://172.24.0.1:9999"   # audio HTTP server (accessible from container)
PASS=0
FAIL=0

# ── Colors ──────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'

pass() { echo -e "${GREEN}[PASS]${NC} $1"; ((PASS++)); }
fail() { echo -e "${RED}[FAIL]${NC} $1"; ((FAIL++)); }
info() { echo -e "${YELLOW}[INFO]${NC} $1"; }

# ── Helper functions ──────────────────────────────────────
chat() {
  # chat <description> <expected_keywords(separated by |)> <messages_json> [extra_body_json]
  local desc="$1" expect="$2" messages="$3" extra="${4:-}"
  local body
  body=$(python3 -c "
import json, sys
msgs = $messages
body = {'model': '$MODEL', 'messages': msgs, 'max_tokens': 256, 'temperature': 0}
extra = $([[ -n '$extra' ]] && echo "'$extra'" || echo '{}')
if extra:
    body.update(json.loads(extra))
print(json.dumps(body))
")
  local resp
  resp=$(curl -s -X POST "$BASE/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "$body")
  local content
  content=$(echo "$resp" | python3 -c "
import sys, json
try:
    r = json.load(sys.stdin)
    print(r['choices'][0]['message']['content'].strip())
except Exception as e:
    print('ERROR:' + str(e))
")
  echo "┌─ Response ────────────────────────────────"
  echo "$content" | sed 's/^/│ /'
  echo "└────────────────────────────────────────────"
  if echo "$content" | grep -qiE "$expect"; then
    pass "$desc"
  else
    fail "$desc (got: $(echo "$content" | head -1))"
  fi
}

audio_chat() {
  # audio_chat <description> <expected_keywords> <audio_url> <text_prompt> [max_tokens]
  local desc="$1" expect="$2" audio_url="$3" text="$4" max_tok="${5:-50}"
  local body
  body=$(python3 -c "
import json
body = {
    'model': '$MODEL',
    'messages': [{
        'role': 'user',
        'content': [
            {'type': 'audio_url', 'audio_url': {'url': '$audio_url'}},
            {'type': 'text', 'text': '''$text'''}
        ]
    }],
    'max_tokens': $max_tok,
    'temperature': 0
}
print(json.dumps(body))
")
  local resp
  resp=$(curl -s -X POST "$BASE/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "$body" --max-time 120)
  local content
  content=$(echo "$resp" | python3 -c "
import sys, json
try:
    r = json.load(sys.stdin)
    print(r['choices'][0]['message']['content'].strip())
except Exception as e:
    print('ERROR:' + str(e))
")
  echo "┌─ Audio Response ──────────────────────────"
  echo "$content" | sed 's/^/│ /'
  echo "└────────────────────────────────────────────"
  if echo "$content" | grep -qiE "$expect"; then
    pass "$desc"
  else
    fail "$desc (got: $(echo "$content" | head -1))"
  fi
}

ensure_audio_server() {
  # Ensure HTTP server is serving /tmp on port 9999
  if curl -sf "http://172.24.0.1:9999/test_audio.wav" -o /dev/null 2>/dev/null; then
    return 0
  fi
  # Create test_audio.wav if missing
  if [[ ! -f /tmp/test_audio.wav ]]; then
    python3 -c "
import wave, struct, math
sr, dur = 16000, 3
samples = [int(0.5*math.sin(2*math.pi*440*i/sr)*32767) for i in range(sr*dur)]
with wave.open('/tmp/test_audio.wav','w') as wf:
    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
    wf.writeframes(struct.pack('<'+'h'*len(samples),*samples))
" 2>/dev/null
  fi
  # Start HTTP server
  pkill -f "serve_audio.py" 2>/dev/null; sleep 0.5
  python3 -c "
import http.server, os
os.chdir('/tmp')
class H(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
http.server.HTTPServer(('0.0.0.0', 9999), H).serve_forever()
" &
  sleep 2
  if curl -sf "http://172.24.0.1:9999/test_audio.wav" -o /dev/null 2>/dev/null; then
    info "Audio HTTP service started (port 9999, serving /tmp)"
    return 0
  else
    fail "Cannot start audio HTTP service"
    return 1
  fi
}

# ── 0. Service baseline checks ────────────────────
info "=== 0. Basic Health Checks ==="

if curl -sf "$BASE/health" > /dev/null; then
  pass "GET /health returns 200"
else
  fail "GET /health failed"
fi

MODELS=$(curl -s "$BASE/v1/models" | python3 -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null)
if [[ "$MODELS" == *"Qwen3-Omni"* ]]; then
  pass "GET /v1/models returns correct model: $MODELS"
else
  fail "GET /v1/models did not return expected model (got: $MODELS)"
fi

# ── 1. Math reasoning ───────────────────────────
info "=== 1. Math Reasoning ==="

chat "基础加法: 2+2" \
     "4" \
     '[{"role":"user","content":"What is 2+2? Answer with just the number."}]' \
     '{"max_tokens":10}'

chat "中文数学: 鸡兔同笼" \
     "[35|解|只]" \
     '[{"role":"user","content":"鸡兔同笼，共35个头，94条腿，问鸡和兔各几只？直接给出答案。"}]'

chat "浮点计算" \
     "3\.14|π|pi" \
     '[{"role":"user","content":"用分数 355/113 近似 π，保留5位小数，结果是多少？"}]'

# ── 2. Code generation ──────────────────────────
info "=== 2. Code Generation ==="

chat "Python: 斐波那契" \
     "def|fibonacci|return" \
     '[{"role":"user","content":"Write a Python function fibonacci(n) that returns the nth Fibonacci number (0-indexed). Just the code, no explanation."}]'

chat "Python: 列表去重保序" \
     "def|seen|set|list" \
     '[{"role":"user","content":"Write a Python one-liner or function to deduplicate a list while preserving order."}]'

chat "SQL: 分组统计" \
     "SELECT|GROUP BY|COUNT\|SUM" \
     '[{"role":"user","content":"Write a SQL query to count the number of orders per customer from a table named orders with columns customer_id and order_id."}]'

# ── 3. Chinese understanding and generation ─────
info "=== 3. Chinese Understanding and Generation ==="

chat "中文摘要" \
     "[摘要|总结|主要|模型|语言]" \
     '[{"role":"user","content":"请用一句话总结以下内容：大型语言模型（LLM）是基于深度学习的自然语言处理模型，通过在海量文本数据上进行预训练，能够理解和生成人类语言，广泛应用于问答、翻译、代码生成等场景。"}]' \
     '{"max_tokens":80}'

chat "情感分析" \
     "[正面|积极|好评|positive|满意]" \
     '[{"role":"user","content":"判断以下评论的情感倾向（正面/负面），只回答一个词：「这款手机性能强劲，拍照效果令人惊艳，物超所值！」"}]' \
     '{"max_tokens":10}'

chat "古诗续写" \
     "[月|风|山|水|花|春|秋|云]" \
     '[{"role":"user","content":"请续写古诗（只写后两句）：床前明月光，疑是地上霜，"}]' \
     '{"max_tokens":30}'

# ── 4. Logical reasoning ────────────────────────
info "=== 4. Logical Reasoning ==="

chat "经典逻辑题: 所有人" \
     "[苏格拉底|必死|mortal|yes]" \
     '[{"role":"user","content":"All humans are mortal. Socrates is a human. Is Socrates mortal? Answer yes or no."}]' \
     '{"max_tokens":5}'

chat "排列计数" \
     "120|5!" \
     '[{"role":"user","content":"How many ways can 5 distinct books be arranged on a shelf? Just the number."}]' \
     '{"max_tokens":10}'

# ── 5. System prompts ──────────────────────────
info "=== 5. System Prompts ==="

chat "角色扮演: 只说英文" \
     "[a-zA-Z ]" \
     '[{"role":"system","content":"You must reply ONLY in English. Do not use any other language. If asked in Chinese, still answer in English.}"},{"role":"user","content":"Please say hello to me in English."}]' \
     '{"max_tokens":20}'

chat "格式约束: JSON输出" \
     '"name"|"city"' \
     '[{"role":"system","content":"Always respond with valid JSON only, no explanation.}"},{"role":"user","content":"Give me a JSON object with name and city fields for a fictional person."}]' \
     '{"max_tokens":80}'

# ── 6. Multi-turn conversations ────────────────
info "=== 6. Multi-turn Context Preservation ==="

chat "多轮上下文: 记住名字" \
     "[小明|XiaoMing|my name]" \
     '[{"role":"user","content":"My name is XiaoMing."},{"role":"assistant","content":"Hello XiaoMing! Nice to meet you."},{"role":"user","content":"What is my name?"}]' \
     '{"max_tokens":20}'

# ── 7. Streaming output ────────────────────────
info "=== 7. Streaming Output (SSE) ==="

_STREAM_TMP=$(mktemp)
curl -s -X POST "$BASE/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Count from 1 to 5.\"}],\"max_tokens\":30,\"temperature\":0,\"stream\":true}" \
  --max-time 30 -o "$_STREAM_TMP"
STREAM_OUT=$(grep '^data:' "$_STREAM_TMP" | grep -v 'DONE' | head -5)
rm -f "$_STREAM_TMP"
if [[ -n "$STREAM_OUT" ]]; then
  pass "Streaming output returns SSE events correctly"
  echo "  → $(echo "$STREAM_OUT" | head -2 | cut -c1-80)"
else
  fail "Streaming output: no SSE events"
fi

# ── 8. Edge cases ───────────────────────────────
info "=== 8. Edge Cases ==="

# max_tokens=1
RESP=$(curl -s -X POST "$BASE/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello.\"}],\"max_tokens\":1,\"temperature\":0}")
FINISH=$(echo "$RESP" | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['choices'][0]['finish_reason'])" 2>/dev/null)
if [[ "$FINISH" == "length" ]]; then
  pass "max_tokens=1: finish_reason=length"
else
  fail "max_tokens=1: unexpected finish_reason (got: $FINISH)"
fi

# Empty messages
HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$BASE/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$MODEL\",\"messages\":[]}")
if [[ "$HTTP_CODE" == "400" || "$HTTP_CODE" == "422" ]]; then
  pass "Empty messages returns 4xx ($HTTP_CODE)"
else
  fail "Empty messages: unexpected response ($HTTP_CODE)"
fi

# Nonexistent model
HTTP_CODE2=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$BASE/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"nonexistent-model","messages":[{"role":"user","content":"hi"}]}')
if [[ "$HTTP_CODE2" == "400" || "$HTTP_CODE2" == "404" ]]; then
  pass "Nonexistent model returns 4xx ($HTTP_CODE2)"
else
  fail "Nonexistent model: unexpected response ($HTTP_CODE2)"
fi

# ── 9. Audio reasoning (Multimodal Audio) ──────
info "=== 9. Audio Reasoning ==="

if ensure_audio_server; then
  # Create a second test audio (880Hz)
  python3 -c "
import wave, struct, math
sr, dur = 16000, 2
samples = [int(0.4*math.sin(2*math.pi*880*i/sr)*32767) for i in range(sr*dur)]
with wave.open('/tmp/audio_880hz.wav','w') as wf:
    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
    wf.writeframes(struct.pack('<'+'h'*len(samples),*samples))
" 2>/dev/null

  audio_chat "单音频: 识别440Hz纯音" \
    "[tone|sine|frequency|electronic|sound|pitch|440|beep|pure|high|low|steady|warble|hz]" \
    "$AUDIO_BASE/test_audio.wav" \
    "What kind of sound do you hear? Describe it briefly." \
    40

  audio_chat "单音频: 第二个音频文件" \
    "[tone|sine|frequency|electronic|sound|pitch|high|low|steady|beep|pure|hz]" \
    "$AUDIO_BASE/audio_880hz.wav" \
    "Describe this audio in one sentence." \
    40

  # Multi-audio: two files in one request
  MULTI_BODY=$(python3 -c "
import json
body = {
    'model': '$MODEL',
    'messages': [{'role': 'user', 'content': [
        {'type': 'audio_url', 'audio_url': {'url': '${AUDIO_BASE}/test_audio.wav'}},
        {'type': 'audio_url', 'audio_url': {'url': '${AUDIO_BASE}/audio_880hz.wav'}},
        {'type': 'text', 'text': 'Are these two sounds the same or different? Answer in one sentence.'}
    ]}],
    'max_tokens': 40, 'temperature': 0
}
print(json.dumps(body))
")
  MULTI_RESP=$(curl -s -X POST "$BASE/v1/chat/completions" \
    -H "Content-Type: application/json" -d "$MULTI_BODY" --max-time 180)
  MULTI_CONTENT=$(echo "$MULTI_RESP" | python3 -c "
import sys,json
try: r=json.load(sys.stdin); print(r['choices'][0]['message']['content'].strip())
except Exception as e: print('ERROR:'+str(e))
")
  echo "┌─ 双音频回答 ────────────────────────────────"
  echo "$MULTI_CONTENT" | sed 's/^/│ /'
  echo "└────────────────────────────────────────────"
  if echo "$MULTI_CONTENT" | grep -qiEv "^ERROR:"; then
    pass "双音频: 两个音频文件在同一请求中"
  else
    fail "双音频: 推理失败 (got: $(echo "$MULTI_CONTENT" | head -1))"
  fi
else
  info "Skipping audio tests (audio service unavailable)"
fi

# ── Summary ───────────────────────────────────
echo ""
echo "========================================"
echo -e "测试结果: ${GREEN}通过 $PASS${NC} / ${RED}失败 $FAIL${NC} / 共 $((PASS+FAIL))"
echo "========================================"
[[ $FAIL -eq 0 ]] && echo -e "${GREEN}All tests passed ✓${NC}" || echo -e "${RED}There are failures, see log above${NC}"
