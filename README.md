<h1 align="center">BenchLens</h1>

<p align="center">
  <em>Production-grade LLM document evaluation pipeline — batch PDF · API key pooling · MD5 checkpointing · Gradio UI</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Gradio-Web_UI-F97316?style=for-the-badge" />
  <img src="https://img.shields.io/badge/ThreadPool-Concurrent-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

<p align="center">
  <img src="docs/images/banner.svg" alt="BenchLens Banner" width="920" />
</p>

<p align="center">
  <a href="#-what-it-does">What It Does</a> •
  <a href="#-key-features">Key Features</a> •
  <a href="#-reliability-design">Reliability</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-tech-stack">Tech Stack</a> •
  <a href="#-中文说明">中文说明</a>
</p>

---

## 💡 What It Does

BenchLens automates large-scale LLM quality evaluation. Feed it PDFs, and it orchestrates the complete pipeline:

**PDF Batch → Base64 Encode → Concurrent LLM API → Result Collection → Sampling → Auto-Judge → Statistical Report**

```mermaid
flowchart TB
    subgraph input["📄 Input Layer"]
        A["📄 PDF Batch<br/>(hundreds of files)"]
    end

    subgraph processing["Processing Stage 1:<br/>Concurrent PDF Processing"]
        B["ThreadPoolExecutor<br/>(configurable workers)"]
        C["Base64 Encoding"]
        D["MD5 Hash Generation"]
    end

    subgraph checkpoint["✅ Checkpoint Check"]
        E{"Already<br/>Processed?"}
        F["✅ Load completed<br/>hashes from JSONL"]
        G["⏭️ Skip this PDF"]
    end

    subgraph api_layer["Processing Stage 2:<br/>API Execution with Key Pool"]
        H["🔑 API Key Pool<br/>(Round-Robin)"]
        I["Concurrent LLM<br/>API Calls"]
        J["Exponential Backoff<br/>+ Retry Logic"]
    end

    subgraph locking["🔒 Thread-Safe Write"]
        K["Acquire Mutex Lock"]
        L["Append to JSONL"]
        M["Release Lock"]
    end

    subgraph eval["Processing Stage 3-6:<br/>Evaluation Pipeline"]
        N["Data Format<br/>Conversion"]
        O["Sampling<br/>(N generations/question)"]
        P["LLM Auto-Judge<br/>(correctness evaluation)"]
        Q["Statistical Aggregation<br/>(accuracy by subject)"]
    end

    subgraph recovery["Recovery Path"]
        R["Crash/Interrupt"]
        S["Restart Process"]
        T["🔑 Reload MD5 Set<br/>from JSONL"]
        U["⏭️ Resume from<br/>checkpoint"]
    end

    subgraph output["Output"]
        V["📊 Statistical Report"]
    end

    A --> B
    B --> C
    C --> D
    D --> F
    F --> E
    E -->|Yes| G
    E -->|No| H
    G --> N
    H --> I
    I --> J
    J --> K
    K --> L
    L --> M
    M --> N
    N --> O
    O --> P
    P --> Q
    Q --> V

    R -.-> S
    S -.-> T
    T -.-> U
    U -.-> E

    style input fill:#f0fdf4,stroke:#16a34a,stroke-width:2px
    style processing fill:#dbeafe,stroke:#3b82f6,stroke-width:2px
    style checkpoint fill:#fef3c7,stroke:#f59e0b,stroke-width:2px
    style api_layer fill:#fee2e2,stroke:#ef4444,stroke-width:2px
    style locking fill:#fef3c7,stroke:#f59e0b,stroke-width:2px
    style eval fill:#dbeafe,stroke:#3b82f6,stroke-width:2px
    style recovery fill:#f3e8ff,stroke:#a855f7,stroke-width:2px
    style output fill:#f0fdf4,stroke:#16a34a,stroke-width:2px
```

### End-to-End Flow

1. **PDF Extraction**: Concurrent LLM calls extract Q&A pairs from PDFs
2. **Format Conversion**: Transform raw responses to standardized sampling format
3. **Sampling**: Generate N samples per question for robustness testing
4. **Judging**: LLM evaluates if model responses match ground truth
5. **Statistics**: Aggregate accuracy by subject and prompt

### Concurrency Model Diagram

```mermaid
flowchart LR
    subgraph main["🎯 Main Thread"]
        A["Submit PDF Batch<br/>to ThreadPoolExecutor"]
    end

    subgraph workers["⚙️ ThreadPool Workers"]
        W1["Worker 1"]
        W2["Worker 2"]
        W3["Worker 3"]
        WN["Worker N"]
    end

    subgraph key_pool["🔑 API Key Pool<br/>(Shared, Thread-Safe)"]
        K1["Key 1"]
        K2["Key 2"]
        K3["Key 3"]
        KN["Key N"]
    end

    subgraph w1_flow["Worker 1 Pipeline"]
        W1A["Select Key<br/>(round-robin)"]
        W1B["Call LLM API"]
        W1C["Acquire<br/>Mutex Lock"]
        W1D["Append<br/>to JSONL"]
        W1E["Release<br/>Lock"]
    end

    subgraph w2_flow["Worker 2 Pipeline"]
        W2A["Select Key<br/>(round-robin)"]
        W2B["Call LLM API"]
        W2C["Acquire<br/>Mutex Lock"]
        W2D["Append<br/>to JSONL"]
        W2E["Release<br/>Lock"]
    end

    subgraph w3_flow["Worker 3 Pipeline"]
        W3A["Select Key<br/>(round-robin)"]
        W3B["Call LLM API"]
        W3C["Acquire<br/>Mutex Lock"]
        W3D["Append<br/>to JSONL"]
        W3E["Release<br/>Lock"]
    end

    subgraph shared_state["📋 Shared State<br/>(Thread-Safe Read)"]
        S["MD5 Set<br/>(completed)"]
    end

    subgraph storage["💾 Result Storage"]
        R["JSONL Output<br/>File"]
    end

    A --> W1
    A --> W2
    A --> W3
    A --> WN

    W1 --> W1A
    W2 --> W2A
    W3 --> W3A

    W1A --> K1
    W1A --> K2
    W1A --> K3
    W2A --> K1
    W2A --> K2
    W3A --> K2
    W3A --> K3

    W1A --> W1B
    W2A --> W2B
    W3A --> W3B

    W1B --> W1C
    W2B --> W2C
    W3B --> W3C

    W1C --> W1D
    W2C --> W2D
    W3C --> W3D

    W1D --> W1E
    W2D --> W2E
    W3D --> W3E

    W1E --> R
    W2E --> R
    W3E --> R

    S -.->|read only| W1
    S -.->|read only| W2
    S -.->|read only| W3

    style main fill:#f0fdf4,stroke:#16a34a,stroke-width:2px
    style workers fill:#dbeafe,stroke:#3b82f6,stroke-width:2px
    style key_pool fill:#fee2e2,stroke:#ef4444,stroke-width:2px
    style w1_flow fill:#dbeafe,stroke:#3b82f6,stroke-width:1px
    style w2_flow fill:#dbeafe,stroke:#3b82f6,stroke-width:1px
    style w3_flow fill:#dbeafe,stroke:#3b82f6,stroke-width:1px
    style shared_state fill:#fef3c7,stroke:#f59e0b,stroke-width:2px
    style storage fill:#f0fdf4,stroke:#16a34a,stroke-width:2px
```

---

## ✨ Key Features

| Feature | Implementation | Benefit |
|---------|---|---|
| **Batch PDF Processing** | Concurrent ThreadPoolExecutor | Process hundreds of documents in single run |
| **API Key Pool (Round-Robin)** | Stateless rotation via lock-protected index | Avoid per-key rate limits; scale horizontally |
| **ThreadPoolExecutor Workers** | Configurable concurrency | Parallel API calls; tunable per system resources |
| **MD5 Checkpointing** | Hash-based completion tracking per file | Resume interrupted runs instantly; no re-processing |
| **Thread-Safe JSONL Writes** | File-level mutex locks on append | Concurrent writes never corrupt output files |
| **Auto-Evaluation Pipeline** | Integrated sampling → judging → statistics | One-command evaluation workflow |
| **Gradio Web UI** | Drag-drop interface, no CLI required | User-friendly: non-technical team can operate |

---

## 🛡 Reliability Design

### Why MD5 + Mutex Matters

**Problem**: Processing large PDF batches can take hours. Network failures, OOM crashes, or user interruptions are common.

**Solution**: Two-layer durability guarantees

#### 1. MD5 Checkpointing (Fault Tolerance)
- Each PDF is hashed before processing (file path + metadata)
- Completion recorded in output JSONL with hash
- On restart: new run loads completed hashes, skips them, resumes where it left off
- **No data re-processing**, instant resume capability

```python
# Pseudo-code: resilient processing
completed_hashes = load_completed_from_jsonl(output_file)
for pdf_path in pdf_batch:
    if hash(pdf_path) in completed_hashes:
        continue  # Already done, skip
    result = call_api(pdf_path)
    write_to_jsonl(result)  # Append with lock
```

#### 2. Thread-Safe Mutex Writes (Data Integrity)
- Every JSONL append acquires a file-level lock
- Prevents torn writes from concurrent threads
- Each record is complete: either fully written or absent
- JSONL streaming format: safe to read while writing

```python
with file_lock:
    with open(output_file, 'a') as f:
        f.write(json.dumps(record) + '\n')
```

**Result**: BenchLens survives crashes and restarts gracefully. Perfect for unattended long-running jobs.

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/HongdiHe/benchlens.git
cd benchlens

pip install -r requirements.txt
```

### 2. Configure API Keys

Copy the environment template and edit with your credentials:

```bash
cp .env.example .env
# Edit .env with your API keys
```

BenchLens supports OpenAI-compatible APIs. Prepare your keys:
- OpenAI: `sk-...`
- Zhipu AI (智谱AI): `glm-...`
- Custom endpoints: any OpenAI-compatible base URL

### 3. Run Web UI

```bash
python app.py
```

Open browser: **http://localhost:7860**

### 4. Three-Tab Workflow

**Tab 1: File Selection**
- Load PDFs from default directory or custom path
- System scans and validates all `.pdf` files

**Tab 2: API Configuration**
- Paste API keys (semicolon or newline separated)
- Set model, prompt, temperature, max tokens
- Configure timeout and output filename

**Tab 3: Processing**
- Click "Start Processing"
- Monitor progress in real-time
- Results saved to JSONL (resumable)

**Tabs 4+: Evaluation Pipeline**
- Convert extracted Q&A to sampling format
- Sampling: N generations per question
- Judging: LLM evaluates correctness
- Statistics: Accuracy by subject

---

### API Key Pool Rotation

```mermaid
flowchart LR
    subgraph incoming["Incoming API Request"]
        A["🔑 Request<br/>arrives"]
    end

    subgraph pool["🔑 API Key Pool"]
        B["Key 1<br/>(healthy)"]
        C["Key 2<br/>(healthy)"]
        D["Key 3<br/>(healthy)"]
        E["Key N"]
    end

    subgraph rotation["Round-Robin Selection"]
        F["(index += 1) % size"]
    end

    subgraph api_call["Send Request"]
        G["POST to<br/>LLM API"]
    end

    subgraph retry["Rate-Limit Handling"]
        H{"Rate Limit<br/>Detected?"}
        I["⏭️ Skip to<br/>Next Key"]
        J["Retry with<br/>Different Key"]
    end

    subgraph result["Result"]
        K["✅ Response<br/>Received"]
    end

    A --> F
    F --> B
    F --> C
    F --> D
    F --> E
    B --> G
    C --> G
    D --> G
    G --> H
    H -->|Yes| I
    I --> J
    J --> B
    J --> C
    J --> D
    H -->|No| K

    style incoming fill:#f0fdf4,stroke:#16a34a,stroke-width:2px
    style pool fill:#fee2e2,stroke:#ef4444,stroke-width:2px
    style rotation fill:#dbeafe,stroke:#3b82f6,stroke-width:2px
    style api_call fill:#fee2e2,stroke:#ef4444,stroke-width:2px
    style retry fill:#fef3c7,stroke:#f59e0b,stroke-width:2px
    style result fill:#f0fdf4,stroke:#16a34a,stroke-width:2px
```

---

## 📊 Tech Stack

| Layer | Technology |
|-------|-----------|
| **Concurrency** | Python `ThreadPoolExecutor` + `threading.Lock` |
| **API Client** | `requests` (OpenAI-compatible) + `openai` SDK |
| **File I/O** | JSONL (streaming) + JSON (config) |
| **Web UI** | Gradio 4.0+ |
| **Evaluation** | Zhipu AI (`zhipuai`) + OpenAI (`openai`) |
| **PDF Handling** | `PyPDF2`, `pdfplumber` (input validation) |
| **Data Processing** | `pandas` (statistics), `json` (serialization) |

### Project Structure

```
benchlens/
├── app.py                      # Main Gradio UI entry point
├── api_pool.py                 # APIKeyPool + PDFAPIProcessor
├── pdf_processor.py            # PDFManager (validation, discovery)
├── evaluation_pipeline.py       # EvaluationPipeline (sampling, judging, stats)
├── result_manager.py           # JSONL output management
├── data_converter.py           # Format conversion utilities
├── requirements.txt            # Python dependencies
├── zhipu-pipeline/             # Standalone evaluation scripts
│   ├── 1_sample.py             # Sampling orchestrator
│   ├── 2_judge.py              # Judging orchestrator
│   ├── 3_statistic.py          # Statistics aggregator
│   └── openai_sampler.py       # OpenAI API wrapper
└── README.md
```

---

## 🔑 API Configuration Examples

### OpenAI (GPT-4 / GPT-4o)

```
API URL: https://api.openai.com/v1
Model: gpt-4-2025-08-07
API Keys: sk-proj-xxxxx (one per line)
```

### Zhipu AI (智谱 GLM-4.6)

```
API URL: https://open.bigmodel.cn/api/paas/v4
Model: glm-4.6
API Keys: (obtained from Zhipu console)
```

### Azure OpenAI

```
API URL: https://<resource>.openai.azure.com/v1
Model: deployment-name
API Keys: (Azure API key)
```

---

## 📈 Performance Tuning

### Concurrency Settings

**Formula**: `Total Workers = Number of API Keys × Workers per Key`

Example: 5 API keys × 8 workers/key = 40 concurrent requests

**Recommendation**:
- Conservative: 1 key × 1 worker (safe, slow)
- Moderate: 3 keys × 3 workers = 9 concurrent (balanced)
- Aggressive: 10 keys × 5 workers = 50 concurrent (high throughput, monitor rate limits)

### Resource Requirements

- **CPU**: 2+ cores (one thread per worker)
- **Memory**: 1GB + (PDF buffer during processing)
- **Network**: Stable connection (exponential backoff handles brief interruptions)

### Timeout & Retry Strategy

- **Timeout**: 180 seconds (default) — increase for large PDFs or slow APIs
- **Retry**: 3 attempts with exponential backoff (2^n seconds)
- **Key Rotation**: Failed request automatically tries next API key

---

## 🇨🇳 中文说明

### 项目简介

BenchLens 是一个**生产级 LLM 文档智能评测系统**，用于大规模批量处理 PDF 文档，通过多个大模型 API 并发提取问答对，并自动进行质量评估和统计分析。

### 核心能力

- **批量 PDF 处理**：支持同时处理数百个 PDF 文件，自动发现并验证有效文件
- **API Key 池化轮询**：多 Key 轮询方式，完全避免单 Key 限流问题，支持水平扩展
- **多线程并发执行**：ThreadPoolExecutor 并行调用 API，可配置并发数 = Key数 × 每Key线程数
- **MD5 断点续传**：进程中断后重启自动跳过已处理文件，秒级恢复，无需重新处理
- **互斥文件锁**：多线程并发写入 JSONL 结果文件，保障数据完整性，零损坏
- **自动评测流水线**：数据转换 → 采样 → LLM 评判 → 按学科统计准确率
- **Web 可视化**：Gradio 拖拽界面，无需命令行，非技术人员也能操作

### 使用流程

1. **启动 Web UI**
   ```bash
   python app.py
   ```

2. **选择 PDF 文件**
   - 加载默认目录或自定义路径
   - 系统自动扫描并验证 PDF 文件

3. **配置 API**
   - 填入多个智谱 AI 或 OpenAI API Key（分号或换行分隔）
   - 设置模型、提示词、温度参数等

4. **开始处理**
   - 点击"开始处理"
   - 实时查看进度
   - 自动保存结果到 JSONL（支持续传）

5. **评测流水线**
   - 数据转换：问答对 → 采样格式
   - 采样：每题生成 N 个回答
   - 评判：LLM 判断是否正确
   - 统计：按学科计算准确率

### 关键特性说明

**MD5 + 互斥锁设计**

问题：大批量 PDF 处理可能耗时数小时，中途崩溃很常见。

解决方案：
- **MD5 哈希**: 每个 PDF 的处理状态用哈希记录，重启时自动跳过已完成任务
- **互斥锁**: 多个线程写结果文件时，用文件锁保证原子性，防止数据损坏

结果：BenchLens 能够优雅应对崩溃和重启，完全可用于无人值守的长时间任务。

### 配置示例

**智谱 AI (GLM-4.6)**
```
API URL: https://open.bigmodel.cn/api/paas/v4
模型: glm-4.6
API Keys: 从智谱控制台获取（多个用分号或换行分隔）
```

**OpenAI (GPT-4)**
```
API URL: https://api.openai.com/v1
模型: gpt-4-2025-08-07
API Keys: sk-proj-xxxxx
```

### 性能优化

并发数 = API Key数量 × 每个Key的线程数

示例：3个Key × 5线程/Key = 15并发

建议：
- 保守方案：1 Key × 1 线程（安全，速度慢）
- 平衡方案：3 Key × 3 线程 = 9 并发（推荐）
- 激进方案：10 Key × 5 线程 = 50 并发（吞吐量大，需监控限流）

---

## 📝 License

MIT License — See [LICENSE](LICENSE)

---

## 🤝 Contributing

Contributions welcome! Open issues or PRs at [https://github.com/HongdiHe/benchlens](https://github.com/HongdiHe/benchlens)

## 📧 Contact

For questions or support, please open an issue on GitHub.
