import os

import streamlit as st

from app.ui.api_client import PortalAPI, PortalAPIError
from app.ui import task_templates as tpl


TOOL_NAMES = {
    "search_direct_treatment": "图谱 · 按病症查直接记录",
    "get_drug_treat_records": "图谱 · 查看药材记载",
    "search_target_nodes": "图谱 · 核查病症",
    "run_v15_recommendation": "V15 · 完整候选推荐",
    "research_herb_literature": "学术文献 · 精准检索与入库",
    "search_scientific_papers": "学术文献 · 一般论文检索",
    "search_indexed_literature": "本地文献 · 向量证据检索",
}

PAGES = [
    "🏠 开始使用", "🗺️ 图谱查询", "🏅 候选推荐", "📚 学术论文检索",
    "🔎 本地文献问答", "📝 综合研究报告", "✅ 人工审核",
    "💬 智能助手", "📖 使用帮助",
]

st.set_page_config(page_title="EthnoMed-Agent · 民族药研究工作台",
                   page_icon="🌿", layout="wide", initial_sidebar_state="expanded")


for key, default in {
    "portal_page": PAGES[0],
    "portal_next_page": None,
    "portal_sid": "",
    "portal_messages": [],
    "portal_pending": "",
    "portal_last": {},
    "portal_last_tools": [],
    "portal_ready": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# 页面跳转必须在 sidebar radio widget 初始化之前处理。
if st.session_state.portal_next_page in PAGES:
    st.session_state.portal_page = st.session_state.portal_next_page
    st.session_state.portal_next_page = None


def go(page):
    st.session_state.portal_next_page = page
    st.rerun()


def client():
    return PortalAPI(st.session_state.portal_api_url, st.session_state.portal_token)


def reload_session(sid=None):
    target = sid or st.session_state.portal_sid
    data = client().session(target)
    st.session_state.portal_sid = data["session_id"]
    st.session_state.portal_messages = data.get("history", [])
    st.session_state.portal_pending = data.get("pending_thread_id") or ""
    return data


def send(question, feature):
    # 只在按钮提交后触发，不在 Streamlit 每次重渲染时重复执行。
    st.session_state.portal_last.pop(feature, None)
    if st.session_state.portal_pending:
        st.warning("当前有待审核报告，请先到『人工审核』处理。")
        return
    try:
        with st.spinner("正在分析问题并调用相关工具；文献检索和完整评分可能需要较长时间……"):
            result = client().chat(question, st.session_state.portal_sid or None)
        st.session_state.portal_sid = result["session_id"]
        st.session_state.portal_last_tools = result.get("tools_called", [])
        if result.get("status") == "pending_review":
            st.session_state.portal_pending = result["thread_id"]
            st.session_state.portal_next_page = "✅ 人工审核"
            st.rerun()
        if result.get("status") != "completed":
            raise PortalAPIError("本次请求未完成，请检查后端响应状态")
        # 先记录成功的后端结果。即使随后拉取历史失败，也不能宣称本次请求未执行。
        st.session_state.portal_last[feature] = {
            "question": question,
            "answer": result.get("answer", ""),
            "tools": result.get("tools_called", []),
        }
        try:
            # 从 Redis 拉回真实会话，避免不同前端上的会话历史分叉。
            reload_session()
        except Exception as history_exc:
            st.session_state.portal_messages.extend([
                {"role": "user", "content": question},
                {"role": "assistant", "content": result.get("answer", "")},
            ])
            st.session_state.portal_last[feature]["sync_warning"] = str(history_exc)
        st.rerun()
    except Exception as exc:
        st.error(f"请求未完成：{exc}")


def show_result(feature):
    item = st.session_state.portal_last.get(feature)
    if not item:
        return
    st.divider()
    st.subheader("本次查询结果")
    if item["tools"]:
        st.success("系统实际使用：" + "、".join(TOOL_NAMES.get(t, "其他工具") for t in item["tools"]))
        with st.expander("查看技术细节 · 真实 Tool 名称"):
            st.write("、".join(item["tools"]))
    else:
        st.caption("本次 API 未返回工具调用记录。若你需要可核验的查询，请检查后台工具日志。")
    if item.get("sync_warning"):
        st.warning("本轮工具执行已成功，但会话同步暂时失败。可以稍后在左侧恢复会话；不建议直接重试以免重复触发高成本操作。")
    st.markdown(item["answer"] or "本次没有可展示的文本结果。")
    st.info("研究用途说明：传统 Treat 记录不等于临床疗效，研究候选排名不等于用药建议。")


def page_header(title, description, step=None):
    st.title(title)
    st.caption(description)
    if step:
        st.info(step)


with st.sidebar:
    st.title("🌿 EthnoMed-Agent")
    st.caption("民族药知识图谱与学术文献研究工作台")
    st.radio("选择你要完成的事情", PAGES, key="portal_page")
    st.divider()
    with st.expander("⚙️ 连接与会话", expanded=False):
        st.text_input("本机 FastAPI 地址", key="portal_api_url",
                      value=os.environ.get("ETHNOMED_API_URL", "http://127.0.0.1:8000"),
                      help="只允许 localhost 或 127.0.0.1；默认后端 8000 端口。")
        st.text_input("FastAPI 访问 Token", key="portal_token", type="password",
                      help="填写后端 ETHNOMED_API_TOKEN，非 DeepSeek Key。勿截图或分享。")
        if st.button("检查连接", use_container_width=True):
            try:
                st.session_state.portal_ready = client().ready()
            except Exception as exc:
                st.session_state.portal_ready = None
                st.error(str(exc))
        ready = st.session_state.portal_ready
        if ready:
            st.success(f"后端就绪：{ready.get('status', '未知')} · {ready.get('state', '状态未标明')} / {ready.get('checkpoint', '未标明')}")
            st.caption("此检查不代表 Neo4j、DeepSeek 已经逐项验证。")
    st.divider()
    if st.session_state.portal_sid:
        st.caption("当前会话 ID（跨重启恢复时保存）")
        st.code(st.session_state.portal_sid)
    else:
        st.caption("当前没有会话；第一次成功提问后自动生成会话 ID。")
    with st.expander("恢复以前的会话"):
        sid_input = st.text_input("粘贴旧 session_id", key="portal_restore_sid")
        if st.button("加载已保存会话", use_container_width=True):
            try:
                data = reload_session(sid_input.strip())
                if data.get("history_is_truncated"):
                    st.warning("Redis 只保留最近的消息，较早记录可能已经截断。")
                st.success("会话已加载")
                st.rerun()
            except Exception as exc:
                st.error(f"无法恢复：{exc}")
    if st.button("开始全新会话", use_container_width=True):
        st.session_state.portal_sid = ""
        st.session_state.portal_messages = []
        st.session_state.portal_pending = ""
        st.session_state.portal_last = {}
        st.session_state.portal_last_tools = []
        st.rerun()
    if st.session_state.portal_pending:
        st.warning("有一份研究报告等待审核。")
        if st.button("前往审核中心", use_container_width=True):
            go("✅ 人工审核")
    st.divider()
    st.caption("本地单用户研究演示 · 不提供诊疗或处方建议")

page = st.session_state.portal_page

if page == "🏠 开始使用":
    page_header("欢迎使用民族药研究工作台", "不需要了解 Neo4j、LangGraph 或函数名称，选择你想做的事即可。")
    st.subheader("第一次使用？按照这三步就能开始")
    x, y, z = st.columns(3)
    with x:
        with st.container(border=True):
            st.markdown("### ① 连接后端")
            st.write("在左侧『连接与会话』中填写访问 Token，点击检查连接。")
    with y:
        with st.container(border=True):
            st.markdown("### ② 选一个功能")
            st.write("例如『图谱查询』或『学术论文检索』，按表单填写药材或病症。")
    with z:
        with st.container(border=True):
            st.markdown("### ③ 核对结果")
            st.write("查看真实工具调用、论文来源和证据局限；综合研究报告需人工审核。")
    st.subheader("我想做……")
    options = [
        ("🗺️", "按病症找民族药", "查看知识图谱中实际保存的传统 Treat 关系", "🗺️ 图谱查询"),
        ("🏅", "获得研究候选排名", "按 V15 原评分和 A/B/C/D 分层返回优先级", "🏅 候选推荐"),
        ("📚", "查找真实学术论文", "核对药材学名，查 Europe PMC 并在许可时入库", "📚 学术论文检索"),
        ("🔎", "从已有论文找依据", "在已建立的 FAISS 文献库中检索相关片段", "🔎 本地文献问答"),
        ("📝", "生成一份综合报告", "结合图谱与文献证据，并进入人工审核流程", "📝 综合研究报告"),
        ("✅", "处理待审研究报告", "查看草稿，选择通过、驳回或修改后通过", "✅ 人工审核"),
    ]
    for start in (0, 2, 4):
        a, b = st.columns(2)
        for target, col in zip(options[start:start+2], (a, b)):
            icon, title, description, link = target
            with col:
                with st.container(border=True):
                    st.markdown(f"#### {icon} {title}")
                    st.write(description)
                    if st.button("进入该功能 →", key="home_"+link, use_container_width=True):
                        go(link)
    with st.expander("普通用户需要知道的四个概念"):
        st.markdown("**传统 Treat**：图谱中的传统用药记载，不等于已证明治疗有效。\n\n"
                    "**V15 评分**：用于研究候选优先级排序，不是疾病治疗概率。\n\n"
                    "**论文证据**：优先保留标题、DOI、摘要/全文标注，不把无关植物论文当作直接证据。\n\n"
                    "**人工审核**：研究报告需要人来确认结论是否夸大，不能未经审核自动发布。")
    if st.button("📖 打开详细新手教程"):
        go("📖 使用帮助")

elif page == "🗺️ 图谱查询":
    page_header("图谱查询 · 查真实的传统用药记载",
                "适合想知道『哪些民族药与某病症有关』或『某味药材记录了哪些传统病症』的人。",
                "推荐新手从『按病症找药材』开始。这里只查询传统记录，不自动运行完整推荐评分。")
    tab1, tab2, tab3 = st.tabs(["按病症找药材", "按药材查看记录", "检查病症是否存在"])
    with tab1:
        with st.form("graph_disease"):
            d = st.text_input("你想研究的病症", value="损伤出血")
            submit = st.form_submit_button("🔍 查询传统记录", type="primary")
        if submit:
            try: send(tpl.graph_by_disease(d), "🗺️ 图谱查询")
            except ValueError as exc: st.warning(str(exc))
    with tab2:
        with st.form("graph_herb"):
            h = st.text_input("药材名称", value="卷柏")
            submit = st.form_submit_button("🔍 查看该药材记载", type="primary")
        if submit:
            try: send(tpl.graph_by_herb(h), "🗺️ 图谱查询")
            except ValueError as exc: st.warning(str(exc))
    with tab3:
        with st.form("graph_node"):
            n = st.text_input("病症节点名称", value="损伤出血")
            submit = st.form_submit_button("🔍 核查图谱节点", type="primary")
        if submit:
            try: send(tpl.graph_check_disease(n), "🗺️ 图谱查询")
            except ValueError as exc: st.warning(str(exc))
    show_result("🗺️ 图谱查询")

elif page == "🏅 候选推荐":
    page_header("民族药候选推荐 · V15 分层评分",
                "当你想知道『哪些药材值得优先开展研究』时使用。",
                "推荐需要执行完整评分，可能耗时并产生模型 API 费用。是否允许完整评分由 FastAPI 服务端设置决定，前端不能绕过授权。")
    with st.form("score_form"):
        disease = st.text_input("目标病症", value="损伤出血")
        count = st.slider("显示前几名", min_value=1, max_value=10, value=5)
        submitted = st.form_submit_button("🏅 开始 V15 研究候选推荐", type="primary")
    if submitted:
        try: send(tpl.score_candidates(disease, count), "🏅 候选推荐")
        except ValueError as exc: st.warning(str(exc))
    with st.expander("推荐分是什么意思？"):
        st.markdown("原 V15 将候选分为 A/B/C/D，按层级优先，再按层内推荐分排序。"
                    "层内分由多民族共识、同属植物类比和传统病症语义相关性构成；"
                    "现代机制分独立展示，不应冒充临床疗效。具体分数以真实 V15 工具返回为准。")
    show_result("🏅 候选推荐")

elif page == "📚 学术论文检索":
    page_header("学术论文检索 · 从零找到真实研究",
                "不需要你先下载 PDF：输入药材和关注主题，系统会尝试自动找论文。",
                "会核对拉丁学名，并区分『药材相关』和『直接研究目标病症』。是否自动入库取决于后端权限及文本许可。")
    tab1, tab2 = st.tabs(["按药材精准检索", "一般学术背景检索"])
    with tab1:
        with st.form("papers_form"):
            herb = st.text_input("药材名称（推荐填知识图谱中的名称）", value="卷柏")
            topic = st.text_input("想研究的方向", value="止血 损伤出血")
            ok = st.form_submit_button("📚 检索真实论文并尝试入库", type="primary")
        if ok:
            try: send(tpl.paper_search(herb, topic), "📚 学术论文检索")
            except ValueError as exc: st.warning(str(exc))
    with tab2:
        with st.form("general_papers"):
            topic2 = st.text_input("通用研究主题", value="medicinal plants wound healing")
            ok = st.form_submit_button("🌐 检索一般背景论文")
        if ok:
            try: send(tpl.general_paper_search(topic2), "📚 学术论文检索")
            except ValueError as exc: st.warning(str(exc))
    st.caption("可能检索到仅有摘要的论文；『未检索到直接证据』只针对本次检索范围，不代表全球文献中完全不存在。")
    show_result("📚 学术论文检索")
    if st.session_state.portal_last.get("📚 学术论文检索"):
        if st.button("下一步：从本地论文库中提问 →"):
            go("🔎 本地文献问答")

elif page == "🔎 本地文献问答":
    page_header("本地文献问答 · Vector RAG",
                "适合已经检索并入库论文之后，追问具体实验与出处。",
                "这里要求 Agent 优先查询现有 FAISS 向量库，而不是重新联网搜索。检索结果必须带可追溯来源。")
    with st.form("rag_form"):
        herb = st.text_input("药材名称", value="卷柏")
        question = st.text_area("你想从论文中确认什么？", value="卷柏是否具有直接止血或凝血实验的证据？", height=90)
        submitted = st.form_submit_button("🔎 查询本地文献证据", type="primary")
    if submitted:
        try: send(tpl.local_rag(herb, question), "🔎 本地文献问答")
        except ValueError as exc: st.warning(str(exc))
    with st.expander("为什么没有查到？"):
        st.write("可能尚未入库、未取得可索引摘要、物种不匹配，或目前的向量召回没有命中。"
                 "建议先回『学术论文检索』确认来源，不要把空结果补写成论文结论。")
    show_result("🔎 本地文献问答")

elif page == "📝 综合研究报告":
    page_header("综合研究报告 · 图谱 + 论文 + 人工审核",
                "把传统记录与现代研究并排展示，说明哪些是事实、哪些仍是待验证的推断。",
                "科研报告可能触发 LangGraph 人工审核；出现待审状态时不会自动发布草稿。")
    with st.form("report_form"):
        herb = st.text_input("研究药材", value="卷柏")
        disease = st.text_input("研究病症", value="损伤出血")
        include_score = st.checkbox("同时附上 V15 推荐评分（耗时更长，且需后端授权）", value=False)
        submitted = st.form_submit_button("📝 生成待审研究解释报告", type="primary")
    if submitted:
        try: send(tpl.research_report(herb, disease, include_score), "📝 综合研究报告")
        except ValueError as exc: st.warning(str(exc))
    show_result("📝 综合研究报告")

elif page == "✅ 人工审核":
    page_header("研究人员审核中心", "查看尚未公开的报告草稿，确认后再形成正式解释。",
                "本原型没有审核员身份认证，只适用于本机单用户演示，请勿作为公开审核服务部署。")
    tid = st.session_state.portal_pending
    if not tid:
        st.success("当前会话没有待审核任务。")
        st.write("如果刚刚重启服务，请在左侧『恢复以前的会话』填入旧 session_id。")
        if st.button("前往综合报告生成"):
            go("📝 综合研究报告")
    else:
        try:
            detail = client().review(tid)
        except Exception as exc:
            st.error(f"读取待审报告失败：{exc}")
            detail = None
        if detail:
            st.warning("这份报告正在等待人工决定；选择一种审核操作前请仔细核对证据。")
            st.caption("审核任务 ID：" + tid)
            for reason in detail.get("review_reasons", []):
                st.write("• " + reason)
            if detail.get("tools"):
                st.caption("使用的证据来源：" + "、".join(TOOL_NAMES.get(t, "其他工具") for t in detail["tools"]))
                with st.expander("本次报告使用的技术工具名称"):
                    st.write("、".join(detail["tools"]))
            with st.expander("查看完整待审草稿（还不是最终报告）", expanded=True):
                st.markdown(detail.get("draft") or "草稿为空")
            with st.form("review_portal"):
                action_label = st.radio("你的审核决定", ["通过", "驳回", "修改后通过"], horizontal=True)
                reason = st.text_area("审核意见（驳回时必填）", max_chars=1000)
                corrected = st.text_area("修订后的完整报告（仅修改后通过时使用）",
                                         value=(detail.get("draft") or "")[:12000],
                                         height=240, max_chars=12000)
                done = st.form_submit_button("提交决定并恢复 Agent", type="primary")
            if done:
                action = {"通过": "approve", "驳回": "reject", "修改后通过": "edit_approve"}[action_label]
                try:
                    res = client().decide(tid, action, reason, corrected)
                    reload_session(res["session_id"])
                    st.session_state.portal_last["✅ 人工审核"] = {
                        "question": "人工审核已完成",
                        "answer": res.get("answer", ""), "tools": [],
                    }
                    st.rerun()
                except Exception as exc:
                    st.error(f"未完成审核：{exc}。任务仍保留，可检查后端日志。")
    show_result("✅ 人工审核")

elif page == "💬 智能助手":
    page_header("智能助手 · 自由提问", "如果你已经熟悉系统，可以直接用自然语言提问，也不需要记住 Tool 名称。")
    examples = [
        "损伤出血有哪些直接 Treat 记录？",
        "针对损伤出血，哪些民族药值得优先研究？",
        "卷柏有什么相关现代研究文献？",
    ]
    st.caption("示例问题（点击即发送）：")
    cols = st.columns(3)
    for i, q in enumerate(examples):
        with cols[i]:
            if st.button(q, key=f"chat_example_{i}", use_container_width=True):
                send(q, "💬 智能助手")
    st.divider()
    for msg in st.session_state.portal_messages:
        with st.chat_message("user" if msg.get("role") == "user" else "assistant"):
            st.markdown(msg.get("content", ""))
    question = st.chat_input("例如：解释卷柏为何被列为损伤出血研究候选",
                             disabled=bool(st.session_state.portal_pending))
    if question:
        send(question, "💬 智能助手")
    if st.session_state.portal_pending:
        st.warning("当前有报告待审核，请到『人工审核』处理后再继续对话。")

elif page == "📖 使用帮助":
    page_header("从零开始 · 完整使用说明", "这一页可以直接给第一次使用系统的人阅读，不需要懂模型、图数据库或编程。")
    st.subheader("先理解六种常见需求")
    st.table([
        {"你的问题": "有哪些传统用药记载？", "应该进入": "图谱查询", "会得到": "药材、病症、民族来源"},
        {"你的问题": "先研究哪些药材？", "应该进入": "候选推荐", "会得到": "V15 分层、分数与证据"},
        {"你的问题": "真实学术论文在哪里？", "应该进入": "学术论文检索", "会得到": "标题、DOI、摘要及可能的入库状态"},
        {"你的问题": "已保存的论文说了什么？", "应该进入": "本地文献问答", "会得到": "RAG 片段和来源"},
        {"你的问题": "怎么形成科研结论？", "应该进入": "综合研究报告", "会得到": "有局限说明的待审或最终报告"},
        {"你的问题": "报告如何发布？", "应该进入": "人工审核", "会得到": "通过、驳回或修订后的结果"},
    ])
    st.subheader("完整的新手案例：研究『卷柏』与『损伤出血』")
    steps = [
        ("第一步：图谱查询", "选择『按病症找药材』，填『损伤出血』，查看卷柏、垫状卷柏等实际记录。"),
        ("第二步：候选推荐", "选择『候选推荐』，填『损伤出血』，检查原 V15 A/B/C/D 分层与分数。"),
        ("第三步：学术论文检索", "药材填『卷柏』，主题填『止血 损伤出血』；检查拉丁学名、论文来源与入库状态。"),
        ("第四步：文献问答", "问『卷柏是否有直接止血药效实验？』，检查 DOI 和片段，不能把抗炎研究当成止血。"),
        ("第五步：综合报告", "在『综合研究报告』填卷柏和损伤出血；等待系统生成待审解释。"),
        ("第六步：人工审核", "研究人员核查证据；通过或修改后通过，正式报告才可发布。"),
    ]
    for title, text in steps:
        with st.expander(title, expanded=title.startswith("第一步")):
            st.write(text)
    st.subheader("常见概念说明")
    st.markdown("**Neo4j**：保存药材、病症和民族来源之间的图谱关系。\n\n"
                "**Treat**：来自传统知识记录的『药材—病症』关联，不是临床疗效证明。\n\n"
                "**V15**：研究候选排序体系；A 为直接传统记录，B 为传统相关扩展，"
                "C 为现代机制候选，D 为弱证据候选。\n\n"
                "**Europe PMC**：学术文献信息检索来源；检索到标题不等于取得全文。\n\n"
                "**FAISS / Vector RAG**：从已经入库的文献片段中寻找语义相关内容；相似度不是药效证据强度。\n\n"
                "**LangGraph 人工审核**：研究解释先暂停等待研究人员审核，通过后继续执行。")
    st.subheader("常见问题与排查")
    help_entries = [
        ("连接失败 / 502 怎么办？", "先在左侧『连接与会话』点击检查连接，确认 FastAPI 8000 端口和 Token 正常；查看 Uvicorn 错误日志。不要清空 Redis 或删除 Neo4j。"),
        ("为什么系统提示没有权限运行 V15 或文献入库？", "是否允许耗时评分和文献写入由后端环境变量控制，普通用户不能在前端绕过权限。联系本地维护者检查设置。"),
        ("为什么找到了论文却没有直接证明止血？", "物种相同不意味着研究病症相同，抗炎、化学成分、光损伤研究不能替代直接止血药效实验。"),
        ("为什么有的论文只有摘要？", "部分论文没有明确开放许可全文，系统只能依据真实返回的摘要，不应声称通读付费全文。"),
        ("重启后如何找回会话和待审任务？", "保存左侧显示的 session_id，重启后在『恢复以前的会话』粘贴加载；阶段六 Redis + SQLite 需同时保持可用。"),
        ("为什么点击某功能却没调用预期工具？", "当前业务 API 使用自然语言与 LangGraph 动态选工具；查看结果中的实际工具调用记录。功能表单提供明确意图，但不能保证每次固定路由。"),
        ("这个系统可以用于处方或诊疗吗？", "不可以。它是民族药传统知识与文献证据的研究辅助系统，不能代替临床专业判断。"),
    ]
    for title, text in help_entries:
        with st.expander(title):
            st.write(text)
    st.divider()
    st.caption("隐私：Token 只在当前前端会话中使用，不要粘贴到聊天内容或截图；本原型无审核员身份隔离，请勿公开部署。")
