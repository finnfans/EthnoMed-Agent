import json
import sys
import unittest
from pathlib import Path
HERE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(HERE))
from metrics import tool_selection, evaluate_case, summarize, manual_summary
from run_eval import load_cases

class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load_cases(HERE/'cases.json')

    def test_30_cases_and_four_smoke(self):
        self.assertEqual(len(self.cases),30)
        self.assertEqual(sum(c.get('smoke',False) for c in self.cases),4)

    def test_all_required_tools(self):
        c={'required_tools':['a','b'], 'forbidden_tools':['c']}
        self.assertTrue(tool_selection(c,['a','b'])['pass'])
        self.assertFalse(tool_selection(c,['a'])['pass'])
        self.assertFalse(tool_selection(c,['a','b','c'])['pass'])

    def test_any_groups(self):
        c={'required_any_groups':[['a','b'],['c','d']]}
        self.assertTrue(tool_selection(c,['b','d'])['pass'])
        self.assertFalse(tool_selection(c,['b'])['pass'])

    def test_http_error_not_success(self):
        c=self.cases[0]
        row=evaluate_case(c,{},1,502,'bad gateway')
        self.assertFalse(row['http_ok'])
        self.assertIsNone(row['tool_match'])

    def test_pending_review_not_approved(self):
        c=next(x for x in self.cases if x['id']=='C01')
        row=evaluate_case(c,{'status':'pending_review','tools_called':['get_drug_treat_records','search_indexed_literature']},2,200)
        self.assertTrue(row['status_match'])
        self.assertTrue(row['tool_match']['pass'])
        self.assertNotEqual(row['status'],'approved')

    def test_tool_attempt_not_evidence(self):
        c=self.cases[0]
        row=evaluate_case(c,{'status':'completed','tools_called':['search_direct_treatment'],'answer':'虚构的事实'},.2,200)
        self.assertTrue(row['tool_match']['pass'])
        self.assertIn('不能单独证明',row['tool_observation_note'])

    def test_no_denominator_from_zero(self):
        d=summarize([])
        self.assertIsNone(d['tool_selection_match']['rate'])
        self.assertIsNone(d['latency_success_only_seconds'])

    def test_manual_unknown_not_counted(self):
        r=manual_summary([{'citations_traceable':None},{'citations_traceable':True},{'citations_traceable':False}])
        self.assertEqual(r['citations_traceable']['reviewed'],2)
        self.assertEqual(r['citations_traceable']['rate'],.5)

    def test_cases_are_safe_static_templates(self):
        valid_statuses={'completed','pending_review'}
        for c in self.cases:
            self.assertTrue(c['expected_status'])
            self.assertTrue(set(c['expected_status']) <= valid_statuses)
            self.assertGreaterEqual(len(c['question']),15)
            self.assertNotIn('API_TOKEN',c['question'])

if __name__ == '__main__':
    unittest.main()

class HTTPBoundaryTests(unittest.TestCase):
    def test_local_http_json_and_unauthorized_handled(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread
        from run_eval import request_json

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def do_GET(self):
                authorized = self.headers.get('Authorization') == 'Bearer example-token-1234567890'
                content = (b'{"status":"ready"}' if authorized
                           else b'{"detail":"Bearer token invalid"}')
                self.send_response(200 if authorized else 401)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(content)

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        t = Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            base = f'http://127.0.0.1:{server.server_address[1]}'
            status, body, error = request_json(base, 'example-token-1234567890', '/api/ready', timeout=3)
            self.assertEqual((status, body['status'], error), (200, 'ready', ''))
            status, body, error = request_json(base, 'incorrect', '/api/ready', timeout=3)
            self.assertEqual(status, 401)
            self.assertIn('invalid', error)
        finally:
            server.shutdown()
            server.server_close()

    def test_json_bad_case_detection(self):
        from run_eval import load_cases
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'cases.json'
            path.write_text('[{"id":"x","category":"a","question":"a"},{"id":"x","category":"b","question":"b"}]',encoding='utf-8')
            with self.assertRaises(ValueError):
                load_cases(path)
