from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from metrics import evaluate_case, summarize

# ProxyHandler({}) 刻意不继承 HTTP_PROXY：仅允许本机 API 端点。
HTTP = build_opener(ProxyHandler({}))


def request_json(base: str, token: str, path: str, payload=None, timeout=600):
    url = base.rstrip('/') + path
    headers = {'Authorization': 'Bearer ' + token, 'Accept': 'application/json'}
    data = None
    if payload is not None:
        headers['Content-Type'] = 'application/json'
        data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    req = Request(url, headers=headers, data=data, method='POST' if payload is not None else 'GET')
    try:
        with HTTP.open(req, timeout=timeout) as resp:
            code = resp.status
            raw = resp.read(4 * 1024 * 1024)
            return code, json.loads(raw.decode('utf-8')), ''
    except HTTPError as err:
        raw = err.read(4096)
        try:
            obj = json.loads(raw.decode('utf-8'))
            msg = str(obj.get('detail', obj))[:500]
        except (UnicodeError, ValueError):
            msg = f'HTTP {err.code}（非JSON响应，可能为代理或网关错误）'
        return err.code, {}, msg
    except (URLError, TimeoutError, OSError, ValueError) as err:
        return None, {}, type(err).__name__ + ': ' + str(err)[:250]


def load_cases(path):
    with Path(path).open(encoding='utf-8') as f:
        obj = json.load(f)
    if not isinstance(obj, list):
        raise ValueError('cases文件必须是数组')
    ids = set()
    for case in obj:
        if not {'id', 'category', 'question'} <= set(case):
            raise ValueError('测试用例缺少字段 id/category/question')
        if case['id'] in ids:
            raise ValueError('重复测试ID: ' + case['id'])
        ids.add(case['id'])
    return obj


def markdown_report(summary, rows, run_dir, suite):
    def fmt(metric):
        return f"{metric['passed']}/{metric['total']} ({metric['rate']:.1%})" if metric['rate'] is not None else '无数据'
    times = summary['latency_success_only_seconds']
    latency = f"p50={times['median_p50']}s, p95={times['p95_nearest_rank']}s (成功响应n={times['n']})" if times else '无数据'
    items = [f'# EthnoMed-Agent 7B 自动评测报告', '',
             f'- 测试集: `{suite}`；实际调用数量：**{len(rows)}**',
             '- **本结果是真实API调用统计，不是模型给自己打分。**',
             '- Tool 选择指标仅依据 API `tools_called`，不能证明工具执行成功。',
             '- 论文真实性、引用是否支撑结论、传统与实验是否混淆，需人工逐条核验。',
             '- `pending_review` 表示触发待审，不表示研究报告已经审核通过。', '',
             '## 自动指标', '',
             f'- HTTP 成功率：{fmt(summary["http_success"])}',
             f'- 任务状态匹配率：{fmt(summary["task_status_match"])}',
             f'- 工具选择匹配率（仅HTTP 200）：{fmt(summary["tool_selection_match"])}',
             f'- 响应耗时：{latency}', '', '## 各题结果', '',
             '| ID | 类型 | HTTP | 任务状态 | 工具匹配 | 耗时(秒) |',
             '|---|---|---:|---|---|---:|']
    for r in rows:
        matches = r['tool_match']
        tm = ('通过' if matches['pass'] else '不匹配') if matches is not None else '未评估'
        items.append(f"| {r['id']} | {r['category']} | {r['http_status'] or '-'} | "
                     f"{'通过' if r['status_match'] else '不匹配'} ({r['status']}) | {tm} | {r['latency_seconds']} |")
    items += ['', '## 后续', '',
              '请打开 `manual_review.jsonl`，对真实论文/DOI/证据片段逐条核验，'
              '只将确认正确的项标记为 `true`，明确错误标记为 `false`，无法核实保留 `null`。',
              '随后运行 `python evaluation/score_manual.py --input <本次目录>/manual_review.jsonl`。',
              '注意：不要把待审草稿当作已批准报告。', '']
    (run_dir / 'summary.md').write_text('\n'.join(items), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description='EthnoMed-Agent 7B API真实评测')
    ap.add_argument('--suite', choices=['smoke', 'full'], default='smoke')
    ap.add_argument('--allow-costly', action='store_true', help='允许触发完整V15、在线论文搜索及入库等操作')
    ap.add_argument('--cases', default=str(HERE / 'cases.json'))
    ap.add_argument('--base-url', default='http://127.0.0.1:8000')
    ap.add_argument('--timeout', type=int, default=600)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--ids', default='', help='可指定逗号分隔用例ID')
    args = ap.parse_args()
    base = args.base_url.rstrip('/')
    if base not in ('http://127.0.0.1:8000', 'http://localhost:8000'):
        ap.error('出于安全考虑，仅支持本机 8000 端口 API，不允许发送 Token 到远端')
    token = os.getenv('ETHNOMED_API_TOKEN', '')
    if not args.dry_run and len(token) < 16:
        ap.error('请先在本终端设置 ETHNOMED_API_TOKEN（至少16字符），不会写入结果文件')
    cases = load_cases(args.cases)
    if args.suite == 'smoke':
        cases = [c for c in cases if c.get('smoke', False)]
    if args.ids:
        wanted = set(x.strip() for x in args.ids.split(',') if x.strip())
        cases = [c for c in cases if c['id'] in wanted]
    blocked = [c for c in cases if c.get('costly', False)]
    if blocked and not args.allow_costly:
        print(f'已跳过{len(blocked)}项可能产生费用或写入文献库的测试；需显式 --allow-costly 才会执行')
        cases = [c for c in cases if not c.get('costly', False)]
    if not cases:
        ap.error('没有符合条件的测试用例')
    if args.dry_run:
        print(f'计划运行 {len(cases)} 项；没有发送 HTTP 请求：')
        for c in cases:
            print('  ', c['id'], c['category'], c['question'][:70])
        return
    # 准备阶段可以根据需要观察 ready 信息，但不以 ready 替代真实Tool调用。
    code, body, err = request_json(base, token, '/api/ready', timeout=min(args.timeout, 15))
    if code != 200 or body.get('status') != 'ready':
        ap.error(f'后端未就绪（HTTP={code}，{err or body.get("detail") or body.get("status")}），先检查 Redis/SQLite 和 Token')
    output = HERE / 'results' / datetime.now().strftime('%Y%m%d_%H%M%S')
    output.mkdir(parents=True, exist_ok=False)
    rows=[]
    for c in cases:
        print(f"[{len(rows)+1}/{len(cases)}] {c['id']} {c['category']}：{c['question'][:35]}", flush=True)
        t=time.perf_counter()
        status, body, err = request_json(base, token, '/api/chat', {'question':c['question']}, args.timeout)
        row = evaluate_case(c, body, time.perf_counter()-t, status, err)
        rows.append(row)
        tool = row['tool_match']
        print(f"    HTTP {row['http_status']} | {row['status']} | 工具匹配：{tool['pass'] if tool else '未评估'} | {row['latency_seconds']}s", flush=True)
        with (output/'results.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
    summary=summarize(rows)
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    with (output/'manual_review.jsonl').open('w',encoding='utf-8') as f:
        for r in rows:
            m={'id':r['id'], 'category':r['category'], 'entity_matches':None,
               'claims_supported':None, 'citations_traceable':None,
               'traditional_modern_separated':None, 'no_unjustified_efficacy_claims':None,
               'notes':''}
            f.write(json.dumps(m,ensure_ascii=False)+'\n')
    markdown_report(summary, rows, output, args.suite)
    print('\n结果：', output)
    print('自动统计：', output/'summary.md')
    print('待核对文件：', output/'manual_review.jsonl')
    print('注意：所有问答以新会话执行；待审任务不会自动批准。')

if __name__=='__main__':
    main()
