# -*- coding: utf-8 -*-
import ast
from pathlib import Path
import unittest


class PortalStructure(unittest.TestCase):
    def test_ui_does_not_import_database_or_graph_or_recommender(self):
        p = Path(__file__).resolve().parents[1] / "agent_ui_portal.py"
        tree = ast.parse(p.read_text(encoding="utf-8"))
        paths = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                paths.extend(alias.name for alias in node.names)
            if isinstance(node, ast.ImportFrom) and node.module:
                paths.append(node.module)
        for name in paths:
            self.assertFalse(name.startswith('app.database'), name)
            self.assertFalse(name.startswith('app.services'), name)
            self.assertFalse(name.startswith('app.agent.workflow'), name)
            self.assertFalse(name.startswith('faiss'), name)
            self.assertFalse(name.startswith('neo4j'), name)

    def test_every_feature_has_visible_guide(self):
        ui = (Path(__file__).resolve().parents[1] / 'agent_ui_portal.py').read_text(encoding='utf-8')
        for label in ['图谱查询', '候选推荐', '学术论文检索', '本地文献问答',
                      '综合研究报告', '人工审核', '智能助手', '使用帮助']:
            self.assertIn(label, ui)


if __name__ == '__main__':
    unittest.main()
