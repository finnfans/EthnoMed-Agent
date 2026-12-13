# EthnoMed-Agent

**基于 LangGraph 与 GraphRAG 的民族药智能推荐及科研证据分析系统**

*A research-oriented agent integrating ethnomedicine knowledge graphs, hierarchical candidate ranking, academic literature retrieval, vector RAG, and human-in-the-loop evidence review.*

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB)
![LangGraph](https://img.shields.io/badge/LangGraph-Agent-185B50)
![Neo4j](https://img.shields.io/badge/Neo4j-Knowledge%20Graph-008CC1)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20RAG-6246EA)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B)
![Redis](https://img.shields.io/badge/Redis-Session-D82C20)
![SQLite](https://img.shields.io/badge/SQLite-Checkpoint-003B57)

[核心功能](#核心功能) · [系统架构](#系统架构) · [本地运行](#本地运行) · [系统评测](#系统评测) · [使用示例](#使用示例)

> **在线体验（Live Demo）：筹备中。** 当前版本为本地单用户科研原型，尚未完成公开服务部署。真实在线地址将在部署、安全检查与验收完成后更新。
>
> 本项目面向科研候选筛选与证据梳理，不用于临床诊断、治疗或处方。

## 项目简介

民族药知识分散在传统医药记载、药材知识图谱及现代学术文献中。单一关键词检索难以同时处理传统病症关联、候选药材优先级与现代实验依据。

EthnoMed-Agent 将 Neo4j 图谱查询、V15 分层推荐算法、Europe PMC 文献检索及 FAISS 向量检索封装为独立工具，通过 LangGraph 编排自然语言驱动的多工具工作流，并提供研究报告人工审核、会话持久化与可视化操作入口。

系统区分传统知识记载、现代实验结果及间接推断，尽量保留论文 DOI、来源、摘要或全文片段等可追溯信息。它支持研究人员生成和核查假设，而非自动证明药材疗效。

## 核心功能

| 功能 | 技术实现 |
| --- | --- |
| 智能助手 | DeepSeek Tool Calling + LangGraph StateGraph；自然语言触发工具 |
| 民族药图谱检索 | Neo4j 参数化 Cypher；查询药材、传统病症和 Treat 关系 |
| 候选药材推荐 | V15 A/B/C/D 严格分层与层内可解释评分 |
| 学术论文检索 | Europe PMC API；学名匹配、主题相关性判断、文献去重 |
| 本地文献问答 | 多语言 Embedding + FAISS；召回论文证据片段及引用元数据 |
| 综合科研解释 | 结合传统图谱事实与现代文献，说明证据关系与局限 |
| 人工审核 | LangGraph interrupt / Command(resume)，通过、驳回、编辑后通过 |
| 持久化与服务化 | FastAPI、Redis 会话元数据、SQLite Checkpointer、Streamlit 工作台 |

## 系统架构

```mermaid
flowchart TD
    U["研究人员 / 自然语言需求"] --> UI["Streamlit 研究工作台"]
    UI --> API["FastAPI · Token 鉴权"]
    API --> AG["LangGraph Agent · DeepSeek Tool Calling"]
    AG --> T["工具调度"]
    T --> KG["Neo4j · 传统图谱查询"]
    T --> V["V15 · 候选分层推荐"]
    T --> P["Europe PMC · 学术检索"]
    T --> R["FAISS · Vector RAG"]
    KG --> V
    P --> IN["学名匹配 / 去重 / 许可检查 / 文本切分"]
    IN --> R
    KG --> E["证据综合与解释"]
    V --> E
    R --> E
    P --> E
    E --> G{"是否需要人工审核？"}
    G -->|是| H["interrupt · 审核草稿"]
    H -->|审核决定 / resume| O["正式结果或驳回说明"]
    G -->|否| O
    O --> UI
    API -. 会话 / 待审元数据 .-> REDIS["Redis"]
    AG -. 工作流检查点 .-> SQL["SQLite"]
```

### Agent 工作流程

```mermaid
flowchart TD
    Q["用户输入"] --> L["LLM · 结合系统提示词、工具描述及参数 Schema"]
    L --> D{"是否有 Tool Calls？"}
    D -->|是| C{"是否超过工具调用轮次限制？"}
    C -->|否| T["ToolNode · 执行已注册工具"]
    T --> M["ToolMessage · 返回执行结果"]
    M --> L
    C -->|是| X["终止超限调用并提示"]
    D -->|否| R{"审核策略"}
    R -->|需要审核| I["interrupt · 保存草稿与工作流状态"]
    I --> A["人工通过 / 驳回 / 编辑后通过"]
    A --> S["Command(resume) · 恢复执行"]
    S --> F["最终结果"]
    R -->|无需审核| F
```

工具选择由大模型根据任务语义及工具 Schema 决定，后端检查权限并限制调用轮数；并不假设模型总能选对工具或正确理解证据。

### V15 分层推荐

V15 优先保留不同证据类型的排序边界。

| 分层 | 候选含义 |
| --- | --- |
| A | 对目标传统病症存在直接 Treat 记录 |
| B | 传统相关病症证据满足相关性规则 |
| C | 现代机制候选（需启用现代机制维度并满足相应规则） |
| D | 其余弱证据候选 |

主排序遵循 A → B → C → D，同层再按**类内推荐分**排序。

```text
类内推荐分（满分 100）
    = 多民族共识分（0–30）
    + 同属植物类比分（0–25）
    + TCMD 语义相关性分（0–45）
```

现代机制分（0–35）单独展示，不直接参与上述主排序。传统记载数量、推荐分及证据完整度不能解释为临床疗效概率。

### 文献检索与 Vector RAG

1. 从图谱获得目标药材学名，并通过 Europe PMC 检索。
2. 检查目标物种名称及主题词；必要时使用学名检索回退，并区分仅药材相关与主题相关文献。
3. 按文献标识和目标药材去重，索引摘要及符合获取和许可条件的全文。
4. 将文本切分为约 900 字符的片段，重叠 150 字符。
5. 使用 `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` 编码归一化向量，通过 `FAISS IndexFlatIP` 进行相似度召回。
6. 返回证据片段、DOI、文章地址、内容类型以及相关性信息，供报告生成与人工核查。

未获取全文时不得声称阅读了全文；未匹配到主题或未检索到证据，也不代表相关研究一定不存在。向量相似度不代表证据强度。

### Human-in-the-loop 与状态管理

- 研究推荐排序、图谱与文献融合等任务可触发人工审核。
- Redis 保存会话、待审元数据及结果状态。
- SQLite Checkpointer 保存 LangGraph 执行状态，通过相同 thread_id 恢复中断工作流。
- 审核日志记录决定、意见与文本哈希等信息。
- 当前设计主要用于单进程、本地研究工作台，尚未实现部署所需的完整多租户隔离及跨存储事务保障。

## 项目结构

```text
EthnoMed-Agent/
├── app/
│   ├── agent/          # LangGraph 工作流、审核策略
│   ├── api/            # FastAPI、会话与持久化服务
│   ├── core/           # 核心配置
│   ├── database/       # Neo4j 仓储
│   ├── literature/     # 学术检索、学名与文献处理
│   ├── rag/            # Embedding、FAISS 索引与召回
│   ├── services/       # V15 推荐、评分与语义服务
│   ├── tools/          # Agent 工具封装
│   ├── ui/             # API 客户端及任务模板
│   └── utils/
├── docs/
├── evaluation/         # 测试集、真实 API 评测与人工核查
├── legacy/             # 原 V15 对照代码
├── tests/              # 单元测试和持久化回归测试
├── agent_ui_portal.py  # 当前研究工作台入口
├── api_app.py          # 当前后端入口
├── requirements.txt
├── requirements-agent.txt
├── requirements-api.txt
├── requirements-stage6.txt
├── .env.example
├── .gitignore
└── README.md
```

本地运行产生的 `data/`、私有知识图谱、文献索引、缓存、会话及审核日志不随本仓库分发。

## 本地运行

### 1. 前置条件

- Python（原系统使用 Python 3.9 环境；新环境可优先测试 Python 3.10 / 3.11）
- 已准备并获得授权使用的 Neo4j 民族药图谱，数据库名称与图谱 Schema 须兼容
- Redis 服务（阶段六持久化模式）
- DeepSeek API Key，以及访问 Europe PMC 和下载 Embedding 模型的网络条件

仅克隆代码不能自动恢复私有知识图谱或已有向量库。空 Neo4j 实例也不能产生原项目的候选排序结果。

### 2. 安装依赖

```bash
git clone https://github.com/finnfans/EthnoMed-Agent.git
cd EthnoMed-Agent
python -m pip install -r requirements-stage6.txt
```

建议使用独立虚拟环境。仓库仍为私有时，克隆需要授权。

### 3. 检查 Redis 和 Neo4j

如果已有 Neo4j / Redis 服务，直接复用，不需要创建重复容器或删除数据。检查本机运行中的 Docker 容器：

```powershell
docker ps
docker exec ethnomed-redis redis-cli ping
```

Redis 正常返回 `PONG`。以上容器名是原项目使用的名称，按照实际容器名称调整。

### 4. 配置后端环境变量（Windows PowerShell）

以下为本机测试配置。替换数据库名称和地址以匹配自己的图谱。敏感变量使用交互输入，不提交到 Git：

```powershell
$env:NEO4J_URI = "bolt://127.0.0.1:7687"
$env:NEO4J_USER = "neo4j"
$env:NEO4J_DB = "drugdata"

$secret = Read-Host "Neo4j password" -AsSecureString
$env:NEO4J_PASSWORD = [System.Net.NetworkCredential]::new("", $secret).Password
$secret = Read-Host "DeepSeek API Key" -AsSecureString
$env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
$secret = Read-Host "FastAPI token (至少16字符)" -AsSecureString
$env:ETHNOMED_API_TOKEN = [System.Net.NetworkCredential]::new("", $secret).Password
Remove-Variable secret

$env:DEEPSEEK_BASE_URL = "https://api.deepseek.com"
$env:DEEPSEEK_MODEL = "deepseek-chat"
$env:ETHNOMED_STATE_BACKEND = "redis_sqlite"
$env:ETHNOMED_REDIS_URL = "redis://127.0.0.1:6379/0"
$env:ETHNOMED_REVIEW_ENABLED = "1"
```

以下开关默认关闭：

| 变量 | 含义 |
| --- | --- |
| ETHNOMED_ALLOW_SCORING | 是否允许完整 V15 评分（可能产生模型费用） |
| ETHNOMED_ALLOW_LIT_INGEST | 是否允许学术文献自动入库（网络请求、文件写入、嵌入计算） |
| ETHNOMED_ENABLE_MODERN | 是否启用 V15 的现代机制评估 |
| ETHNOMED_CANDIDATE_LIMIT | 候选数量，服务默认 50，允许 50–1000 |

确认费用与数据写入授权后，再设置 `$env:ETHNOMED_ALLOW_SCORING = "1"` 或 `$env:ETHNOMED_ALLOW_LIT_INGEST = "1"`。修改服务端变量后重启后端生效。FastAPI 当前直接读取进程环境变量，不会自动解析 .env。

### 5. 启动 FastAPI

在配置变量的**同一终端**执行：

```powershell
python -m uvicorn api_app:app --host 127.0.0.1 --port 8000
```

API 文档：<http://127.0.0.1:8000/docs>

健康检查：<http://127.0.0.1:8000/api/health>

### 6. 启动 Streamlit 工作台

保持后端终端运行，新开一个终端并进入相同项目目录、激活相同 Python 环境：

```powershell
python -m streamlit run agent_ui_portal.py --server.address 127.0.0.1 --server.port 8507
```

访问 <http://127.0.0.1:8507>，在左侧「连接与会话」填写 FastAPI 地址和上面设置的 Token，点击检查连接。持久化就绪不等于 Neo4j、DeepSeek 或论文检索已完成端到端验证，仍需通过实际任务检查。

详细操作可参阅 [用户指南](docs/USER_GUIDE_PORTAL.md)。

## 使用示例

| 功能 | 示例问题 |
| --- | --- |
| 图谱查询 | 知识图谱中卷柏有哪些传统 Treat 记录？ |
| 候选推荐 | 针对损伤出血，哪些民族药值得优先开展研究？ |
| 学术检索 | 核对卷柏学名，检索与凝血和损伤出血有关的论文。 |
| Vector RAG | 从本地文献库中寻找卷柏生品与炮制品凝血活性的证据。 |
| 科研解释 | 综合卷柏的传统记录与本地论文，说明证据范围、差异和不足。 |
| 人工审核 | 核查研究报告中的传统记载、实验对象与推断是否混淆。 |

查询结果取决于运行环境、已导入图谱、文献库以及外部检索返回内容。

## 系统评测

已设计 30 道用例，覆盖图谱查询、V15 推荐、论文检索、Local RAG、融合审核及边界场景。在此前本地真实 API 评测中实际执行 16 道。

| 任务类型 | 已执行数量 |
| --- | ---: |
| 图谱查询 | 8 |
| V15 推荐 | 1 |
| 学术文献检索 | 1 |
| Local RAG | 5 |
| 融合与审核 | 1 |
| 边界场景 | 0 |
| **合计** | **16 / 30** |

| 自动评测指标 | 结果 |
| --- | ---: |
| HTTP 成功率 | 16/16（100%） |
| 任务状态匹配率 | 16/16（100%） |
| 工具选择匹配率 | 16/16（100%） |

这些数据来自历史本地真实 API 测试，而不是模型自评；尚未对本仓库重新复跑。工具选择只验证 API 返回的 tools_called 与预期是否匹配，不等于工具执行成功或回答正确。pending_review 表示已进入待审，不等于报告通过审核。引用真实性、证据支持程度及科研解释正确性尚未完成系统人工标注，不能据此宣称答案准确率 100%。

本地测试命令：

```powershell
python -m unittest discover -s tests -p "test_stage6*.py" -v
python -m unittest discover -s evaluation/tests -v
```

启动持久化后端并在评测终端配置与后端一致的 ETHNOMED_API_TOKEN 后，可运行低成本 smoke 测试：

```powershell
python evaluation/run_eval.py --suite smoke
```

完整用例可能消耗 API 额度、触发评分或修改文献库，需明确授权后使用 `--allow-costly`。

## 安全、数据与研究边界

- 私有知识图谱、原始科研数据、非公开研究文件、API 密钥、会话及审核日志不随代码提供。
- 不将 .env、真实数据库密码、向量库和付费论文全文提交至版本库。
- 公开分发前需核对源码及 Git 历史中的硬编码凭据，并确认代码及数据权属。
- 当前静态 API Token 和单用户审核原型不构成完整公开服务的用户身份、访问控制和隔离机制。
- 在线演示将单独配置可公开使用的示例数据、用户隔离、请求/费用限制及安全部署。尚未上线。
- 本项目不将传统药材记载、模型相关性、动物实验或科研优先级等同于临床疗效。

## 后续计划

- 完成独立公开演示版及在线部署验收。
- 完善对象、炮制方式与实验层级的类型化证据对齐。
- 研究论断级证据支持性与冲突识别。
- 在统一基准下比较系统、基线与消融模型，进行独立人工评测。

以上研究方向为后续工作，并非已完成的实验结果。

## 相关技术

[LangGraph](https://github.com/langchain-ai/langgraph) · [Neo4j](https://neo4j.com/) · [Europe PMC](https://europepmc.org/RestfulWebService) · [FAISS](https://github.com/facebookresearch/faiss) · [Sentence Transformers](https://www.sbert.net/) · [FastAPI](https://fastapi.tiangolo.com/) · [Streamlit](https://streamlit.io/)

## 许可与引用

当前仓库为科研项目开发版本。代码许可及数据公开范围待权属确认后补充；未授权的数据库、论文全文及第三方材料不因代码仓库的公开而获得再分发权限。
