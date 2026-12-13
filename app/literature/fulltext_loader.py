import re
from defusedxml import ElementTree as SafeET
import requests

# 不凭 Europe PMC 的 OA 标记就认定拥有全文再利用权限；其余一律回退摘要。
_ALLOWED_LICENSE = re.compile(r"(?:creativecommons\.org/(?:licenses/(?:by|by-sa)/(?:[0-9.]+)|publicdomain/zero/(?:[0-9.]+)))", re.I)
FULL_TEXT_LIMIT_BYTES = 2_000_000


def _read_limited_bytes(response, limit: int) -> bytes:
    data = bytearray()
    for block in response.iter_content(chunk_size=65536):
        if not block:
            continue
        data.extend(block)
        if len(data) > limit:
            raise ValueError("全文 XML 超过安全大小限制")
    return bytes(data)


def load_licensed_fulltext(pmcid: str, *, is_open_access: bool, timeout: int = 20) -> dict:
    if not is_open_access or not re.fullmatch(r"PMC[0-9]+", str(pmcid or "")):
        return {"status": "abstract_only", "reason": "非 OA 或无有效 PMCID"}
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
    try:
        with requests.get(url, timeout=timeout, stream=True,
                          headers={"User-Agent": "EthnoMed-Agent/0.3B academic research"}) as response:
            response.raise_for_status()
            raw = _read_limited_bytes(response, FULL_TEXT_LIMIT_BYTES)
        root = SafeET.fromstring(raw)
        licenses = root.findall(".//{*}license")
        license_urls = []
        for item in licenses:
            for descendant in item.iter():
                license_urls.extend(str(x) for x in descendant.attrib.values() if isinstance(x, str))
            license_urls.append(" ".join(item.itertext()))
        license_string = " ".join(license_urls)
        match = _ALLOWED_LICENSE.search(license_string)
        if not match:
            return {"status": "abstract_only", "reason": "未找到允许全文入库的明确 CC BY/CC BY-SA/CC0 许可证"}
        body = root.find(".//{*}body")
        if body is None:
            return {"status": "abstract_only", "reason": "未发现可解析的正文节点"}
        paragraphs = []
        for element in body.iter():
            if element.tag.rsplit("}", 1)[-1] in ("p", "title"):
                content = " ".join(" ".join(element.itertext()).split())
                if len(content) > 15:
                    paragraphs.append(content)
        fulltext = "\n\n".join(paragraphs)[:250_000]
        if len(fulltext) < 150:
            return {"status": "abstract_only", "reason": "正文内容不足"}
        return {"status": "fulltext", "text": fulltext,
                "license": match.group(0), "source_url": url}
    except (requests.RequestException, ValueError, SafeET.ParseError) as exc:
        return {"status": "abstract_only", "reason": f"全文获取失败：{type(exc).__name__}"}
