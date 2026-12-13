# -*- coding: utf-8 -*-
import unittest
import httpx
from app.ui.api_client import PortalAPI, PortalAPIError, valid_id


class PortalApiTest(unittest.TestCase):
    def test_only_loopback(self):
        for invalid in ['http://8.8.8.8:8000', 'https://127.0.0.1:8000',
                        'http://localhost:8000@evil.com', 'http://localhost:8000/path']:
            with self.subTest(invalid=invalid), self.assertRaises(PortalAPIError):
                PortalAPI(invalid, 'testtoken')

    def test_request_token_and_question(self):
        def handler(r):
            self.assertEqual(r.headers.get('authorization'), 'Bearer abcdefgh')
            self.assertEqual(r.url.path, '/api/chat')
            self.assertEqual(r.method, 'POST')
            return httpx.Response(200, json={'status':'completed','session_id':'a'*32,'answer':'查询成功'})
        cli = PortalAPI('http://127.0.0.1:8000', 'abcdefgh', httpx.MockTransport(handler))
        self.assertEqual(cli.chat('损伤出血')['status'], 'completed')

    def test_json_error(self):
        cli = PortalAPI('http://localhost:8000', 'abcdefgh',
                        httpx.MockTransport(lambda r: httpx.Response(502, text='<html>Bad Gateway</html>',
                                                               headers={'content-type':'text/html'})))
        with self.assertRaisesRegex(PortalAPIError, '非 JSON'):
            cli.ready()

    def test_unauthorized_is_safe(self):
        cli = PortalAPI('http://localhost:8000', 'abcdefgh',
                        httpx.MockTransport(lambda r: httpx.Response(401, json={'detail':'not authorized'})))
        with self.assertRaises(PortalAPIError) as c:
            cli.ready()
        self.assertNotIn('abcdefgh', str(c.exception))

    def test_ids(self):
        self.assertTrue(valid_id('a'*32))
        self.assertFalse(valid_id('../abc'))
        cli = PortalAPI('http://localhost:8000', 'abcdefgh')
        with self.assertRaises(PortalAPIError):
            cli.review('../etc')
        with self.assertRaises(PortalAPIError):
            cli.decide('a'*32, 'reject', '')


if __name__ == '__main__':
    unittest.main()
