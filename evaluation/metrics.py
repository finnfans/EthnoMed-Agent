"""阶段7B指标：只度量API可观察内容；无法证明事实正确性。"""
from __future__ import annotations
from statistics import median
from typing import Any, Dict, List, Sequence


def tool_selection(case: Dict[str, Any], tools: Sequence[str]) -> Dict[str, Any]:
    observed = set(str(x) for x in tools)
    required = set(case.get('required_tools', []))
    groups = [set(group) for group in case.get('required_any_groups', [])]
    prohibited = set(case.get('forbidden_tools', []))
    missed = sorted(required - observed)
    unmet = [sorted(g) for g in groups if g and not (g & observed)]
    forbidden_used = sorted(prohibited & observed)
    return {'pass': not(missed or unmet or forbidden_used),
            'missing_required': missed, 'unmet_any_groups': unmet,
            'forbidden_used': forbidden_used}


def evaluate_case(case: Dict[str, Any], response: Dict[str, Any] | None,
                  latency_s: float, http_code: int | None, error: str = '') -> Dict[str, Any]:
    response = response if isinstance(response, dict) else {}
    status = response.get('status')
    expected = case.get('expected_status', ['completed'])
    if isinstance(expected, str):
        expected = [expected]
    tools = response.get('tools_called', [])
    if not isinstance(tools, list):
        tools = []
    tool_result = tool_selection(case, tools) if http_code == 200 else None
    # 不从自由生成文本评估引用真实性、事实支持或模型解释可靠性。
    return {'id': case['id'], 'category': case['category'], 'question': case['question'],
            'costly': bool(case.get('costly', False)), 'http_status': http_code,
            'status': status, 'expected_status': expected,
            'http_ok': http_code == 200, 'status_match': http_code == 200 and status in expected,
            'tools_called': tools, 'tool_match': tool_result,
            'latency_seconds': round(latency_s, 3),
            'session_id': response.get('session_id'), 'thread_id': response.get('thread_id'),
            'answer': response.get('answer'), 'error': error,
            'review_reasons': response.get('review_reasons', []),
            'tool_observation_note': 'tools_called仅证明尝试调用，不能单独证明工具执行成功'}


def _fraction(rows: List[Dict[str, Any]], key: str):
    return {'passed': sum(bool(r[key]) for r in rows), 'total': len(rows),
            'rate': (round(sum(bool(r[key]) for r in rows)/len(rows), 4) if rows else None)}


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    tool_scored = [r for r in rows if r.get('tool_match') is not None]
    successful_times = sorted(float(r['latency_seconds']) for r in rows if r.get('http_ok'))
    out = {'total': len(rows), 'http_success': _fraction(rows, 'http_ok'),
           'task_status_match': _fraction(rows, 'status_match'),
           'tool_selection_match': {
               'passed': sum(bool(r['tool_match']['pass']) for r in tool_scored),
               'total': len(tool_scored),
               'rate': (round(sum(bool(r['tool_match']['pass']) for r in tool_scored)/len(tool_scored),4)
                        if tool_scored else None)},
           'latency_success_only_seconds': None,
           'categories': {}}
    if successful_times:
        idx = max(0, __import__('math').ceil(.95*len(successful_times))-1)
        out['latency_success_only_seconds'] = {
            'median_p50': round(median(successful_times), 3),
            'p95_nearest_rank': round(successful_times[idx], 3),
            'n': len(successful_times)}
    for cat in sorted(set(row['category'] for row in rows)):
        items = [r for r in rows if r['category'] == cat]
        out['categories'][cat] = {
            'n': len(items),
            'http_success_rate': _fraction(items, 'http_ok')['rate'],
            'status_match_rate': _fraction(items, 'status_match')['rate']}
    return out


def manual_summary(manual_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    fields = ['entity_matches', 'claims_supported', 'citations_traceable',
              'traditional_modern_separated', 'no_unjustified_efficacy_claims']
    metrics = {}
    for field in fields:
        answered = [r[field] for r in manual_rows if type(r.get(field)) is bool]
        metrics[field] = {'yes': sum(answered), 'reviewed': len(answered),
                          'rate': round(sum(answered)/len(answered), 4) if answered else None}
    return metrics
