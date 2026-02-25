#!/bin/bash

# Translate graph.py comments
sed -i 's/"""测试不同worker数量下的吞吐量和首token时间/"""Test throughput and first token latency with varying worker counts/g' graph.py
sed -i 's/"""发送单个请求/"""Send a single request/g' graph.py
sed -i 's/"""Worker函数，处理请求队列/"""Worker function to process request queue/g' graph.py
sed -i 's/"""运行benchmark测试/"""Run benchmark tests/g' graph.py
sed -i 's/    Args:$/    Args:/g' graph.py
sed -i 's/        concurrency: worker数量/        concurrency: number of workers/g' graph.py
sed -i 's/        prompts: 测试用的prompt列表/        prompts: list of prompts for testing/g' graph.py
sed -i 's/        url: API endpoint/        url: API endpoint/g' graph.py
sed -i 's/        model: 模型名称/        model: model name/g' graph.py
sed -i 's/        max_tokens: 最大token数/        max_tokens: maximum tokens/g' graph.py
sed -i 's/        timeout: 超时时间/        timeout: timeout duration/g' graph.py
sed -i 's/        repeats: 重复测试次数，取平均值/        repeats: number of repetitions for average/g' graph.py
sed -i 's/        warmup: 热身请求数量/        warmup: number of warmup requests/g' graph.py
sed -i "s/        dict: 包含总throughput、平均throughput和平均first token time/        dict: contains total throughput, average throughput, and avg first token time/g" graph.py

# Replace Chinese comments with English - graph.py
sed -i 's/# 打印第一个错误的详细信息/# Print first error details/g' graph.py
sed -i 's/# 提取token信息/# Extract token information/g' graph.py
sed -i 's/# 粗略估算首token时间/# Rough estimate of first token time/g' graph.py
sed -i 's/# 打印第一个异常的详细信息/# Print first exception details/g' graph.py
sed -i 's/# 存储多次测试的结果用于计算平均值/# Store results from multiple test runs for averaging/g' graph.py
sed -i 's/# 热身阶段/# Warmup phase/g' graph.py
sed -i 's/# 重复测试repeats次/# Run repeats number of test iterations/g' graph.py
sed -i 's/# 对每个prompt运行一次测试/# Run one test per prompt/g' graph.py
sed -i 's/# 每个worker处理1个请求/# Each worker processes 1 request/g' graph.py
sed -i 's/# 计算当前轮次的统计信息/# Calculate statistics for current iteration/g' graph.py
sed -i 's/# 按worker分组计算throughput/# Group by worker and calculate throughput/g' graph.py
sed -i 's/# 计算每个worker的throughput并求和/# Calculate per-worker throughput and sum/g' graph.py
sed -i 's/# 平均throughput = 总throughput \/ worker数量/# Average throughput = total throughput \/ number of workers/g' graph.py
sed -i 's/# 平均first token time/# Average first token time/g' graph.py
sed -i 's/# 保存当前轮次的结果/# Save current iteration results/g' graph.py
sed -i 's/# 计算多次测试的平均值/# Calculate average across multiple test runs/g' graph.py
sed -i 's/"""主函数/"""Main function/g' graph.py
sed -i 's/# 参数配置/# Configuration parameters/g' graph.py
sed -i 's/# VLLM-LLM serve endpoint/# VLLM API endpoint/g' graph.py
sed -i 's/# TensorRT-LLM模型名称/# TensorRT-LLM model name/g' graph.py
sed -i 's/# 每个worker数量重复测试次数/# Repetitions per worker count/g' graph.py
sed -i 's/# 热身请求数量/# Warmup requests count/g' graph.py
sed -i 's/# 测试用的prompts/# Test prompts/g' graph.py
sed -i 's/# Worker数量范围: 1到32/# Worker count range: 1 to 32/g' graph.py
sed -i 's/# 存储结果/# Store results/g' graph.py
sed -i 's/# 对每个worker数量运行测试/# Run tests for each worker count/g' graph.py
sed -i 's/# 如果第一次测试失败，打印错误信息/# If first test fails, print error info/g' graph.py
sed -i 's/# 重新运行一次来获取错误信息/# Rerun once to get error details/g' graph.py
sed -i 's/# 保存到Excel/# Save to Excel/g' graph.py
sed -i 's/"""将结果保存到Excel文件/"""Save results to Excel file/g' graph.py
sed -i 's/# 设置表头样式/# Set header style/g' graph.py
sed -i 's/# 写入表头/# Write header/g' graph.py
sed -i 's/# 写入数据/# Write data/g' graph.py
sed -i 's/# 调整列宽/# Adjust column width/g' graph.py
sed -i 's/# 对齐所有数据单元格/# Center align all data cells/g' graph.py
sed -i 's/# 保存文件/# Save file/g' graph.py

# Replace Chinese comments in analysis.py
sed -i 's/"""读取benchmark结果并进行数据分析和可视化/"""Read benchmark results and perform data analysis and visualization/g' analysis.py
sed -i 's/# 设置中文字体支持/# Set Chinese font support/g' analysis.py
sed -i 's/"""加载Excel数据/"""Load Excel data/g' analysis.py
sed -i 's/"""基础统计分析/"""Basic statistical analysis/g' analysis.py
sed -i 's/# Total Throughput分析/# Total Throughput analysis/g' analysis.py
sed -i 's/# Avg Throughput分析/# Avg Throughput analysis/g' analysis.py
sed -i 's/# First Token Time分析/# First Token Time analysis/g' analysis.py
sed -i 's/# 计算效率指标/# Calculate efficiency metrics/g' analysis.py
sed -i 's/# 计算增益损失比值/# Calculate gain\/loss ratio/g' analysis.py
sed -i 's/# 跳过第一个NaN/# Skip first NaN/g' analysis.py
sed -i 's/# 检查是否有有效数据/# Check if valid data exists/g' analysis.py
sed -i 's/"""拟合样条(Spline)模型/"""Fit spline models/g' analysis.py
sed -i 's/# 样条平滑参数/# Spline smoothing parameters/g' analysis.py
sed -i 's/# 平滑因子，越大越平滑/# Smoothing factor: larger = smoother/g' analysis.py
sed -i 's/# 1. Total Throughput vs Workers/# 1. Total Throughput vs Workers/g' analysis.py
sed -i 's/# UnivariateSpline (平滑样条)/# UnivariateSpline (smoothing spline)/g' analysis.py
sed -i 's/# 2. Avg Throughput vs Workers/# 2. Avg Throughput vs Workers/g' analysis.py
sed -i 's/# 3. First Token Time vs Workers/# 3. First Token Time vs Workers/g' analysis.py
sed -i 's/# 使用更大的平滑因子防止过拟合/# Use larger smoothing factor to prevent overfitting/g' analysis.py
sed -i 's/# First Token Time数值范围更大，需要更大的s值/# First Token Time range is larger, needs larger s/g' analysis.py
sed -i 's/# 增大50倍/# Increase 50x/g' analysis.py
sed -i 's/"""创建可视化图表/"""Create visualization charts/g' analysis.py
sed -i 's/# 设置样式/# Set style/g' analysis.py
sed -i 's/# 创建大图，包含6个子图/# Create large figure with 6 subplots/g' analysis.py
sed -i 's/# 1. Total Throughput vs Workers (with regression)/# 1. Total Throughput vs Workers (with regression)/g' analysis.py
sed -i 's/# 连接所有点/# Connect all points/g' analysis.py
sed -i 's/# Spline fit/# Spline fit/g' analysis.py
sed -i 's/# 添加特征点标注/# Annotate feature points/g' analysis.py
sed -i 's/# 2. Avg Throughput vs Workers (with regression)/# 2. Avg Throughput vs Workers (with regression)/g' analysis.py
sed -i 's/# 3. First Token Time vs Workers (with regression)/# 3. First Token Time vs Workers (with regression)/g' analysis.py
sed -i 's/# 4. Scaling Efficiency - 增益vs损失比值/# 4. Scaling Efficiency - Gain vs Loss ratio/g' analysis.py
sed -i 's/# 计算每增加一个worker的总throughput增益/# Calculate total throughput gain per additional worker/g' analysis.py
sed -i 's/# 计算每增加一个worker的单个worker throughput损失（降低）/# Calculate per-worker throughput loss per additional worker/g' analysis.py
sed -i 's/# 负号因为是降低/# Negative sign = decrease/g' analysis.py
sed -i 's/# 计算增益\/损失比值/# Calculate gain\/loss ratio/g' analysis.py
sed -i 's/# 跳过第一个NaN值/# Skip first NaN value/g' analysis.py
sed -i 's/# 5. Correlation Heatmap/# 5. Correlation Heatmap/g' analysis.py
sed -i 's/# 6. Box plots for distribution analysis/# 6. Box plots for distribution analysis/g' analysis.py
sed -i 's/# 归一化数据以便比较/# Normalize data for comparison/g' analysis.py
sed -i 's/# 添加统计值标注/# Add statistical annotations/g' analysis.py
sed -i 's/# 标注中位数/# Annotate median/g' analysis.py
sed -i 's/# 标注Q1/# Annotate Q1/g' analysis.py
sed -i 's/# 标注Q3/# Annotate Q3/g' analysis.py
sed -i 's/# 保存图表/# Save figure/g' analysis.py
sed -i 's/# 显示图表/# Display figure/g' analysis.py
sed -i 's/# 创建6个可视化/# Create 6 visualizations/g' analysis.py
sed -i 's/"""主函数/"""Main function/g' analysis.py
sed -i 's/# 加载数据/# Load data/g' analysis.py
sed -i 's/# 检查数据是否有效/# Check if data is valid/g' analysis.py
sed -i 's/# 基础统计分析/# Basic statistical analysis/g' analysis.py
sed -i 's/# 回归分析/# Regression analysis/g' analysis.py
sed -i 's/# 创建可视化/# Create visualizations/g' analysis.py

echo "✓ graph.py translated"
echo "✓ analysis.py translated"
