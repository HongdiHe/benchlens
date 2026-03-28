# Open HLE Data Pipeline

## 项目结构

```
open-hle-data-pipeline/
├── 1_sample.py          # 步骤1：多并发采样脚本
├── 2_judge.py           # 步骤2：多并发评判脚本
├── 3_statistic.py       # 步骤3：统计结果脚本
├── zhipuai_sampler.py   # 智谱AI采样器
├── openai_sampler.py    # OpenAI兼容采样器
├── requirements.txt     # 依赖包列表
├── data/                # 数据目录
│   ├── sample.jsonl           # 输入：待采样的prompt数据
│   ├── sampled_output.jsonl   # 输出：采样结果
│   ├── judged_output.jsonl    # 输出：评判结果
│   ├── dataset.json           # 数据集信息（用于统计）
│   ├── statistics.txt         # 输出：统计文本报告
│   ├── statistics.json        # 输出：统计JSON数据
│   ├── total_accuracy_distribution.png      # 总体准确率分布图
│   └── subject_accuracy_distribution.png    # 学科准确率分布图
└── README.md            # 本文件
```

## 环境要求

- Python 3.7+
- 安装依赖：`pip install -r requirements.txt`

## 数据格式

### 输入文件：`sample.jsonl`

每行一个JSON对象，格式如下：

```json
{
  "prompt": [
    {"role": "user", "content": "题目内容"}
  ],
  "label": "标准答案",
  "metadata": {"rm_type": "hle"}
}
```

### 数据集文件：`dataset.json`

JSON数组格式，每个对象包含：

```json
{
  "学科类别": "Math",
  "题目": "题目内容",
  "标准答案": "标准答案"
}
```

## 运行步骤

### 步骤1：采样（1_sample.py）

从 `sample.jsonl` 读取数据，对每个 prompt 进行指定数量的采样。

**基本用法：**

```bash
python 1_sample.py \
    --input_file data/sample.jsonl \
    --output_file data/sampled_output.jsonl \
    --num_samples 16 \
    --num_workers 50
```

**参数说明：**

- `--input_file`: 输入文件路径（默认：`data/sample.jsonl`）
- `--output_file`: 输出文件路径（默认：`data/sampled_output.jsonl`）
- `--num_samples`: 每个 prompt 需要采样的数量（默认：16）
- `--num_workers`: 并发线程数（默认：50）
- `--resume`: 启用中断续采功能（默认：启用）
- `--no-resume`: 禁用中断续采功能，从头开始采样
- `--api_key`: GLM API key（默认：从环境变量 GLM_API_KEY 读取）

**配置说明：**

GLM API Key 可以通过以下方式配置：

1. **环境变量（推荐）**：
```bash
export GLM_API_KEY="your_glm_api_key_here"
```

2. **命令行参数**：
```bash
python 1_sample.py --api_key "your_glm_api_key_here" ...
```


**输出格式：**

每行一个JSON对象：

```json
{
  "prompt": [...],
  "prompt_hash": "md5_hash",
  "prompt_idx": 0,
  "sample_idx": 0,
  "response": "模型响应内容",
  "details": {
    "finish_reason": "stop",
    "prompt_tokens": 100,
    "completion_tokens": 200,
    "total_tokens": 300,
    "reasoning_content": "思考过程"
  },
  "label": "标准答案",
  "metadata": {...}
}
```

---

### 步骤2：评判（2_judge.py）

从 `sampled_output.jsonl` 读取数据，对每个响应进行评判。

**基本用法：**

```bash
python 2_judge.py \
    --input_file data/sampled_output.jsonl \
    --output_file data/judged_output.jsonl \
    --num_workers 50 \
    --judge_model "your judge model" \
    --judge_api_key "your_api_key" \
    --judge_base_url "your_base_url"
```

**参数说明：**

- `--input_file`: 输入文件路径（默认：`data/sampled_output.jsonl`）
- `--output_file`: 输出文件路径（默认：`data/judged_output.jsonl`）
- `--num_workers`: 并发线程数（默认：50）
- `--judge_model`: 评判模型名称（必需）
- `--judge_api_key`: 评判 API key（必需，或设置环境变量 `OPENAI_API_KEY`）
- `--judge_base_url`: 评判 API base URL
- `--resume`: 启用中断续评功能（默认：启用）
- `--no-resume`: 禁用中断续评功能，从头开始评判


**评判逻辑：**

评判器会：
1. 提取响应中的最终答案
2. 与标准答案进行对比
3. 判断是否正确（考虑数值误差）
4. 提取置信度分数（如果存在）

**输出格式：**

每行一个JSON对象：

```json
{
  "record_id": "prompt_hash_sample_idx",
  "record_idx": 0,
  "prompt": [...],
  "prompt_hash": "md5_hash",
  "prompt_idx": 0,
  "sample_idx": 0,
  "response": "模型响应内容",
  "label": "标准答案",
  "judge_output": "评判模型的完整输出",
  "is_correct": 1.0,
  "extracted_final_answer": "提取的答案",
  "judge_details": {...},
  "original_details": {...},
  "metadata": {...}
}
```

---

### 步骤3：统计（3_statistic.py）

从 `judged_output.jsonl` 读取数据，统计结果并生成报告。

**基本用法：**

```bash
python 3_statistic.py \
    --judged_file data/judged_output.jsonl \
    --dataset_file data/dataset.json \
    --output_file data/statistics.txt \
    --plot_dir data
```

**参数说明：**

- `--judged_file`: 评判结果文件路径（默认：`data/judged_output.jsonl`）
- `--dataset_file`: 数据集文件路径（默认：`data/dataset.json`）
- `--output_file`: 输出统计文件路径（默认：`data/statistics.txt`）
- `--plot_dir`: 图表输出目录（默认：`data`）
- `--no-plot`: 不生成图表



**输出内容：**

1. **文本报告** (`statistics.txt`)：
   - 总体统计信息
   - 按学科统计信息
   - 准确率最高/最低的 prompt 列表

2. **JSON 数据** (`statistics.json`)：
   - 完整的统计数据结构
   - 可用于进一步分析

3. **可视化图表**：
   - `total_accuracy_distribution.png`: 总体 prompt 准确率分布
   - `subject_accuracy_distribution.png`: 各学科 prompt 准确率分布

**统计指标：**

- 总体准确率：所有样本中正确的比例
- 学科准确率：各学科的平均准确率
- Prompt 准确率：每个 prompt 的正确率
- 准确率分布：不同准确率区间的 prompt 数量

---

## 完整运行示例

### 1. 准备输入数据

确保 `data/sample.jsonl` 文件存在，格式正确。

### 2. 配置 API Key

设置环境变量（推荐方式）：

```bash
export GLM_API_KEY="your_glm_api_key"
export OPENAI_API_KEY="your_judge_api_key"  # 用于步骤2评判
export OPENAI_BASE_URL="your_judge_base_url"  # 可选，用于步骤2评判
```

### 3. 执行步骤1：采样

```bash
python 1_sample.py \
    --input_file data/sample.jsonl \
    --output_file data/sampled_output.jsonl \
    --num_samples 16 \
    --num_workers 50
```

### 4. 执行步骤2：评判

```bash
python 2_judge.py \
    --input_file data/sampled_output.jsonl \
    --output_file data/judged_output.jsonl \
    --num_workers 50 \
    --judge_model "your judge model" \
    --judge_api_key "your_judge_api_key" \
    --judge_base_url "your_judge_base_url"
```

### 5. 执行步骤3：统计

```bash
python 3_statistic.py \
    --judged_file data/judged_output.jsonl \
    --dataset_file data/dataset.json \
    --output_file data/statistics.txt \
    --plot_dir data
```

## 注意事项

1. **API 配置**：
   - 步骤1需要配置 GLM API Key（在代码中）
   - 步骤2需要配置评判模型的 API Key 和 Base URL（通过命令行参数）

2. **断点续传**：
   - 步骤1和步骤2默认启用断点续传功能
   - 如果程序中断，重新运行会自动跳过已完成的任务
   - 使用 `--no-resume` 可以禁用此功能

3. **并发控制**：
   - 根据 API 限制调整 `--num_workers` 参数
   - 过高的并发可能导致 API 限流

4. **数据一致性**：
   - 确保 `dataset.json` 中的 prompt 与 `sample.jsonl` 中的 prompt 一致
   - 统计脚本通过 prompt hash 进行匹配

5. **文件路径**：
   - 所有路径可以使用相对路径或绝对路径
   - 输出目录会自动创建

## 常见问题

**Q: 采样过程中断怎么办？**

A: 直接重新运行命令即可，程序会自动检测已完成的采样并跳过，只处理未完成的任务。


**Q: 评判失败怎么办？**

A: 程序会自动重试（最多50次），如果仍然失败会跳过该条记录。可以查看输出日志了解失败原因。



