from dataclasses import dataclass
from pathlib import Path


@dataclass
class Neo4jConfig:
    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    password: str = "12345678"
    database: str = "drugdata"


@dataclass
class DeepSeekConfig:
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    bypass_cache: bool = False
    cache_file: Path = Path("deepseek_relevance_cache_v13.json")


@dataclass
class ScoringConfig:
    top_n: int = 30
    candidate_limit: int = 150
    relevance_threshold: float = 0.65
    min_b_tcmd_score: float = 30.0
    min_b_related_count: int = 2
    min_c_modern_score: float = 18.0
    max_tcmd_eval: int = 6
    enable_modern: bool = False
    max_mmd_eval: int = 5
    modern_candidate_limit: int = 120
