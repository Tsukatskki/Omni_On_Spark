#!/bin/bash

# Additional translations for test_service.sh
sed -i 's/info "=== 0. 基础健康检查 ==="/info "=== 0. Basic Health Checks ==="/g' test_service.sh
sed -i 's/pass "GET \/health 返回 200"/pass "GET \/health returns 200"/g' test_service.sh
sed -i 's/fail "GET \/health 失败"/fail "GET \/health failed"/g' test_service.sh
sed -i 's/pass "GET \/v1\/models 返回正确模型: /pass "GET \/v1\/models returns correct model: /g' test_service.sh
sed -i 's/fail "GET \/v1\/models 未返回预期模型 /fail "GET \/v1\/models did not return expected model /g' test_service.sh
sed -i 's/info "=== 1. 数学推理 ==="/info "=== 1. Math Reasoning ==="/g' test_service.sh
sed -i 's/info "=== 2. 代码生成 ==="/info "=== 2. Code Generation ==="/g' test_service.sh
sed -i 's/info "=== 3. 中文理解与生成 ==="/info "=== 3. Chinese Understanding and Generation ==="/g' test_service.sh
sed -i 's/info "=== 4. 逻辑推理 ==="/info "=== 4. Logical Reasoning ==="/g' test_service.sh
sed -i 's/info "=== 5. 系统提示 ==="/info "=== 5. System Prompts ==="/g' test_service.sh
sed -i 's/info "=== 6. 多轮对话上下文保持 ==="/info "=== 6. Multi-turn Context Preservation ==="/g' test_service.sh
sed -i 's/info "=== 7. 流式输出 (SSE) ==="/info "=== 7. Streaming Output (SSE) ==="/g' test_service.sh
sed -i 's/pass "流式输出正常返回 SSE 事件"/pass "Streaming output returns SSE events correctly"/g' test_service.sh
sed -i 's/fail "流式输出无 SSE 事件"/fail "Streaming output: no SSE events"/g' test_service.sh
sed -i 's/info "=== 8. 边界条件 ==="/info "=== 8. Edge Cases ==="/g' test_service.sh
sed -i 's/pass "max_tokens=1 时 finish_reason=length"/pass "max_tokens=1: finish_reason=length"/g' test_service.sh
sed -i 's/fail "max_tokens=1 时 finish_reason 异常/fail "max_tokens=1: unexpected finish_reason/g' test_service.sh
sed -i 's/pass "空 messages 返回 4xx/pass "Empty messages returns 4xx/g' test_service.sh
sed -i 's/fail "空 messages 返回异常/fail "Empty messages: unexpected response/g' test_service.sh
sed -i 's/pass "不存在的模型返回 4xx/pass "Nonexistent model returns 4xx/g' test_service.sh
sed -i 's/fail "不存在的模型返回异常/fail "Nonexistent model: unexpected response/g' test_service.sh
sed -i 's/info "=== 9. 音频推理 ==="/info "=== 9. Audio Reasoning ==="/g' test_service.sh
sed -i 's/info "跳过音频测试 (音频服务不可用)"/info "Skipping audio tests (audio service unavailable)"/g' test_service.sh
sed -i 's/echo "测试结果:/echo "Test Results:/g' test_service.sh
sed -i 's/echo -e "${GREEN}所有测试通过/echo -e "${GREEN}All tests passed/g' test_service.sh
sed -i 's/echo -e "${RED}存在失败项，请检查上方日志/echo -e "${RED}There are failures, see log above/g' test_service.sh

echo "✓ test_service.sh translated"
