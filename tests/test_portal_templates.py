# -*- coding: utf-8 -*-
import unittest

from app.ui import task_templates as t


class TestPortalTemplates(unittest.TestCase):
    def test_graph_does_not_request_scoring(self):
        text = t.graph_by_disease(' 损伤出血 ')
        self.assertIn('损伤出血', text)
        self.assertIn('不要执行完整 V15', text)

    def test_herb_query(self):
        self.assertIn('卷柏', t.graph_by_herb('卷柏'))
        self.assertIn('损伤出血', t.graph_check_disease('损伤出血'))

    def test_score_is_authority_aware(self):
        text = t.score_candidates('损伤出血', 99)
        self.assertIn('前 10 名', text)
        self.assertIn('未授权', text)

    def test_paper_provenance(self):
        text = t.paper_search('卷柏', '止血')
        self.assertIn('拉丁学名', text)
        self.assertIn('实际入库', text)
        self.assertIn('非开放获取', text)

    def test_local_does_not_ingest(self):
        text = t.local_rag('卷柏', '有无直接止血实验')
        self.assertIn('仅从已经入库', text)
        self.assertIn('不要重新搜索', text)

    def test_report_optional_scoring(self):
        no = t.research_report('卷柏','损伤出血')
        yes = t.research_report('卷柏','损伤出血', True)
        self.assertIn('不要求完整 V15', no)
        self.assertIn('完整 V15', yes)
        self.assertIn('等待人工决定', yes)

    def test_validation(self):
        for fn in [lambda: t.graph_by_disease(''),
                   lambda: t.paper_search('卷柏', ' '),
                   lambda: t.local_rag(' ', '止血')]:
            with self.assertRaises(ValueError): fn()

    def test_examples(self):
        self.assertEqual(len(t.example_questions()), 5)
        self.assertTrue(all(text for _, text in t.example_questions()))


if __name__ == '__main__':
    unittest.main()
