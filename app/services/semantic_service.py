# -*- coding: utf-8 -*-
import json
import time
from pathlib import Path
from typing import Any, Dict, Set

from app.core.config import DeepSeekConfig
from app.utils.text_utils import normalize_text

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


class SemanticService:
    def __init__(self, config: DeepSeekConfig):
        self.config = config
        self.cache_file = Path(config.cache_file)
        self.rel_cache = self._load_cache()

    def _load_cache(self) -> Dict[str, Any]:
        if self.cache_file.exists():
            try:
                return json.loads(self.cache_file.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_cache(self) -> None:
        try:
            self.cache_file.write_text(
                json.dumps(self.rel_cache, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    @staticmethod
    def heuristic_tags(name: str) -> Set[str]:
        s = normalize_text(name)
        tags = set()
        rules = {
            "出血": ["出血", "衄", "便血", "吐血", "尿血", "血淋", "崩漏", "咯血", "呕血"],
            "外伤": ["损伤", "外伤", "创伤", "跌打", "扭伤", "伤口", "刀伤"],
            "瘀血": ["瘀", "瘀血", "血瘀"],
            "疼痛": ["痛", "疼", "疼痛"],
            "炎症": ["炎", "肿", "热", "红肿"],
            "消化道": ["胃", "肠", "腹", "消化"],
            "妇科": ["崩漏", "月经", "带下", "子宫", "产后"],
            "呼吸": ["咳", "喘", "肺", "喉", "咽"],
            "皮肤": ["疮", "疡", "皮", "癣", "疹", "痒"],
        }
        for tag, kws in rules.items():
            if any(k in s for k in kws):
                tags.add(tag)
        return tags

    def fallback_relevance(self, a: str, b: str) -> Dict[str, Any]:
        if normalize_text(a) == normalize_text(b):
            return {
                "relevance": 1.0,
                "shared_symptom_tags": ["完全相同"],
                "reason": "名称完全相同",
            }

        ta, tb = self.heuristic_tags(a), self.heuristic_tags(b)
        inter = sorted(ta & tb)

        if not inter:
            score = 0.0
        elif "出血" in inter and "外伤" in inter:
            score = 0.85
        elif "出血" in inter:
            score = 0.65
        elif "外伤" in inter or "瘀血" in inter:
            score = 0.55
        else:
            score = 0.40

        return {
            "relevance": score,
            "shared_symptom_tags": inter,
            "reason": "规则兜底：" + "、".join(inter),
        }

    def _call_deepseek_json(self, prompt: str) -> Dict[str, Any]:
        if not self.config.api_key:
            raise RuntimeError("缺少 DeepSeek API Key")
        if OpenAI is None:
            raise RuntimeError("未安装 openai 包，请先 pip install openai")

        client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
        )

        try:
            resp = client.chat.completions.create(
                model=self.config.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
        except Exception:
            resp = client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt + "\n只输出JSON，不要输出Markdown。",
                    }
                ],
                temperature=0.0,
            )

        text = (
            resp.choices[0].message.content.strip()
            .replace("```json", "")
            .replace("```", "")
            .strip()
        )
        return json.loads(text)

    def tcmd_relevance(self, target_name: str, other_name: str) -> Dict[str, Any]:
        key = "TCMD|" + normalize_text(target_name) + "|" + normalize_text(other_name)

        if (not self.config.bypass_cache) and key in self.rel_cache:
            return self.rel_cache[key]

        if normalize_text(target_name) == normalize_text(other_name):
            res = {
                "relevance": 1.0,
                "shared_symptom_tags": ["完全相同"],
                "reason": "目标病症与记录病症完全相同。",
            }
            self.rel_cache[key] = res
            self._save_cache()
            return res

        prompt = f"""
你是中医药知识图谱语义评分助手。请判断两个中医/民族医病症是否存在症状表型、病位、病机或治疗方向相关性。
注意：相关性不代表二者是同一种病，也不代表治疗方案相同；只用于民族药推荐系统的证据加权。
请严格评分，避免把所有疾病都评高：
1.00：完全相同或明确同义词；0.80-0.95：核心症状高度一致且病位/病机高度重合；
0.60-0.79：共享明确核心症状表型（如均以出血为核心），但病位、病因或病机存在明显差异；
0.40-0.59：弱到中等相关，只共享外伤、疼痛、炎症、瘀血等部分表型；
0.00-0.39：低相关或无明显相关。请不要因为都属于“损伤/疼痛/炎症”就给高分，0.80以上必须有非常明确的核心表型一致性。
目标病症A：{target_name}
待评估病症B：{other_name}
只返回 JSON：{{"relevance":0.xx,"shared_symptom_tags":["共同标签"],"reason":"一句话理由"}}
"""

        try:
            res = self._call_deepseek_json(prompt)
            res["relevance"] = max(
                0.0,
                min(1.0, float(res.get("relevance", 0))),
            )
        except Exception as e:
            res = self.fallback_relevance(target_name, other_name)
            res["api_error"] = str(e)

        self.rel_cache[key] = res
        self._save_cache()
        time.sleep(0.03)
        return res

    def mmd_relevance(self, target_name: str, mmd_name: str) -> Dict[str, Any]:
        key = "MMD|" + normalize_text(target_name) + "|" + normalize_text(mmd_name)

        if (not self.config.bypass_cache) and key in self.rel_cache:
            return self.rel_cache[key]

        prompt = f"""
你是中西医结合知识图谱语义评分助手。请判断一个中医/民族医病症与一个现代医学疾病是否存在症状表型、组织器官或病理机制相关性。
注意：相关性不代表二者完全等价，也不代表可以直接替代临床诊断；只用于民族药推荐系统现代机制证据加权。
请严格评分：1.00 基本等价；0.80-0.95 核心症状、病位或机制高度一致；0.60-0.79 共享关键症状表型；0.40-0.59 弱到中等相关；0-0.39 低相关。
TCMD：{target_name}
MMD：{mmd_name}
只返回 JSON：{{"relevance":0.xx,"shared_symptom_tags":["共同标签"],"reason":"一句话理由"}}
"""

        try:
            res = self._call_deepseek_json(prompt)
            res["relevance"] = max(
                0.0,
                min(1.0, float(res.get("relevance", 0))),
            )
        except Exception as e:
            res = self.fallback_relevance(target_name, mmd_name)
            res["api_error"] = str(e)

        self.rel_cache[key] = res
        self._save_cache()
        time.sleep(0.03)
        return res
