# 民族药推荐评分系统 V15 - 第一阶段模块化重构

本版本只做工程拆分，不改变 V15 的候选构造、评分公式、A/B/C/D 分层和 DeepSeek 语义判断逻辑。

## 目录

- `legacy/16_marking.py`：原始代码备份
- `app/core/config.py`：配置数据类
- `app/utils/text_utils.py`：文本与评分辅助函数
- `app/database/neo4j_repository.py`：Neo4j 查询
- `app/services/semantic_service.py`：DeepSeek 语义判断与 JSON 缓存
- `app/services/scoring_service.py`：V15 评分函数
- `app/services/recommend_service.py`：完整推荐主流程
- `streamlit_app.py`：新的 Streamlit 入口

## 安装

```bash
pip install -r requirements.txt
```

## 运行

```bash
streamlit run streamlit_app.py --server.port 8503
```

如果 Neo4j 和 DeepSeek 参数不使用环境变量，也可以直接在侧边栏填写。

## 第一次验收

用与旧版完全相同的参数运行“损伤出血”，对比：

1. A/B/C/D 各层候选数
2. 药材排序
3. 类内推荐分
4. 多民族共识分
5. 同属植物类比分
6. TCMD 语义相关性分
7. 现代机制分（如启用）

全部一致后，再进入 Tool Calling / LangGraph 阶段。


## v2 连接修正
本版不再自动读取 `.env`，也不在页面加载时调用 `verify_connectivity()`；Neo4j 连接行为与原 `16_marking.py` 保持一致：侧边栏参数作为连接参数，点击“开始评分”后在首次查询时真正建立并验证连接。
