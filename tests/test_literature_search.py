# -*- coding: utf-8 -*-
"""离线单元测试：模拟 Europe PMC 回包，不进行网络请求。"""
import unittest
from unittest.mock import Mock, patch

from app.literature.europe_pmc import search_europe_pmc


class LiteratureSearchTests(unittest.TestCase):
    @patch("app.literature.europe_pmc.requests.get")
    def test_real_api_shape_parsing(self, mocked_get):
        r = Mock()
        r.raise_for_status.return_value = None
        r.json.return_value = {
            "hitCount": 1,
            "resultList": {"result": [{
                "title": "Mock article (not a real citation)", "authorString": "Example A",
                "pubYear": "2024", "source": "MED", "id": "123456",
                "doi": "10.9999/mock", "isOpenAccess": "N",
                "abstractText": "<p>Test <b>abstract</b>.</p>",
            }]}
        }
        mocked_get.return_value = r
        data = search_europe_pmc("wound healing", max_results=3)
        self.assertEqual(data["returned"], 1)
        self.assertEqual(data["papers"][0]["abstract"], "Test abstract .")
        self.assertEqual(data["papers"][0]["doi"], "10.9999/mock")
        self.assertFalse(data["papers"][0]["is_open_access"])
        self.assertIn("resultType", mocked_get.call_args.kwargs["params"])

    @patch("app.literature.europe_pmc.requests.get")
    def test_empty_result_is_not_hallucinated(self, mocked_get):
        r = Mock()
        r.raise_for_status.return_value = None
        r.json.return_value = {"hitCount": 0, "resultList": {"result": []}}
        mocked_get.return_value = r
        result = search_europe_pmc("unknown fictional medicine")
        self.assertEqual(result["returned"], 0)
        self.assertEqual(result["papers"], [])

    def test_short_query_rejected_without_http(self):
        data = search_europe_pmc("x")
        self.assertIn("error", data)
        self.assertEqual(data["papers"], [])


if __name__ == "__main__":
    unittest.main()
