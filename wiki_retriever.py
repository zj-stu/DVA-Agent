"""
wiki_retriever.py — 第二层证据: 关键实体 -> Wikipedia 词条首段知识(MMD-Agent 风格)

与 SerperRetriever(caption -> Google 新闻)并列, 构成"两层搜索":
  Layer 1 (SerperRetriever): caption  -> 谷歌网页/新闻证据(已有)
  Layer 2 (WikiRetriever)  : 关键实体 -> 维基百科背景知识(本模块, 新增)

抓取逻辑沿用 MMFakeBench MMD-Agent 的 search_step / get_page_obs(requests + BeautifulSoup),
在其上加: 实体级磁盘缓存(sha1, JSONL, 与 Serper 同款)、offline 只读缓存、asyncio 包装
(同步 requests 放到线程池, 不阻塞事件循环)、并发上限、消歧递归的深度保护。

依赖: requests, beautifulsoup4  (pip install requests beautifulsoup4)
"""

import asyncio
import hashlib
import json
import os
import re
import time

import requests
from bs4 import BeautifulSoup

try:  # verify=False 会刷 InsecureRequestWarning, 关掉它
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
except Exception:
    pass


# ══════════════════════════════════════════════════════════════
#  抓取与清洗(沿用 MMD-Agent, 加深度保护)
# ══════════════════════════════════════════════════════════════

def clean_str(p):
    try:
        return p.encode().decode("unicode-escape").encode("latin1").decode("utf-8")
    except Exception:
        return p


def get_page_obs(page, max_sentences=5):
    """取词条正文前 max_sentences 句作为知识片段。"""
    paragraphs = page.split("\n")
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    sentences = []
    for p in paragraphs:
        sentences += p.split(". ")
    sentences = [s.strip() + "." for s in sentences if s.strip()]
    return " ".join(sentences[:max_sentences])


def _search_step(entity, max_sentences=5, timeout=5.0, _depth=0):
    """
    同步: 在英文维基百科搜索 entity, 返回首段知识文本。
    - 命中消歧页("may refer to:")时取第一义项, 加深度保护(最多 2 层)防死循环。
    - 搜不到时返回 "Could not find ...", 由上层置空。
    """
    entity_ = str(entity).replace(" ", "+")
    search_url = f"https://en.wikipedia.org/w/index.php?search={entity_}"

    response_text = ""
    tries = 0
    while response_text == "" and tries < 3:
        tries += 1
        try:
            s = requests.session()
            s.keep_alive = False
            s_get = s.get(search_url, verify=False, timeout=(timeout, timeout))
            response_text = s_get.text
            s_get.close()
            break
        except Exception:
            time.sleep(2)
            continue
    if response_text == "":
        return f"Could not find {entity}."

    soup = BeautifulSoup(response_text, features="html.parser")
    result_divs = soup.find_all("div", {"class": "mw-search-result-heading"})

    if result_divs:  # 没有直接命中词条, 给出相似条目(视为未找到)
        result_titles = [clean_str(div.get_text().strip()) for div in result_divs]
        return f"Could not find {entity}. Similar: {result_titles[:5]}."

    page = [p.get_text().strip() for p in soup.find_all("p") + soup.find_all("ul")]
    if any("may refer to:" in p for p in page):
        if _depth >= 2:
            return f"Could not find {entity}."
        return _search_step("[" + str(entity) + "]", max_sentences=max_sentences,
                             timeout=timeout, _depth=_depth + 1)

    page_re = ""
    for p in page:
        if len(p.split(" ")) > 2:
            page_re += clean_str(p)
            if not p.endswith("\n"):
                page_re += "\n"
    return get_page_obs(page_re, max_sentences=max_sentences)


def clean_entity(text):
    """轻量清洗 entity-extractor 的输出。返回干净专名或 ""(无可查实体)。"""
    if not text:
        return ""
    s = str(text).strip().strip('"').strip("'").strip()
    s = re.sub(r"\s+", " ", s)
    low = s.lower()
    if low in ("", "none", "n/a", "na", "null", "unknown", "empty", "no entity", "generic"):
        return ""
    if len(s.split()) > 6:   # 太长基本不是一个可查询的专名
        return ""
    return s


# ══════════════════════════════════════════════════════════════
#  WikiRetriever: 异步包装 + 缓存 + 离线
# ══════════════════════════════════════════════════════════════

class WikiRetriever:
    def __init__(self, cache_path="./wiki_cache.jsonl", concurrency=8,
                 max_sentences=5, timeout=5.0, offline=False):
        self.cache_path = cache_path
        self.max_sentences = max_sentences
        self.timeout = timeout
        self.offline = offline

        self._sem = asyncio.Semaphore(concurrency)
        self._lock = asyncio.Lock()
        self._cache = {}
        self._load_cache()
        if self.offline:
            print(f"[Wiki] offline 模式: 只读缓存, 不访问维基 (已加载 {len(self._cache)} 条)")

    def _load_cache(self):
        if self.cache_path and os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            rec = json.loads(line)
                            self._cache[rec["key"]] = rec["result"]
                print(f"[Wiki] 缓存 {len(self._cache)} 条: {self.cache_path}")
            except Exception as e:
                print(f"[Wiki] 缓存加载失败: {e}")

    def _key(self, entity):
        return hashlib.sha1(f"wiki::{entity.lower()}".encode("utf-8")).hexdigest()

    async def _save(self, key, result):
        if not self.cache_path:
            return
        async with self._lock:
            self._cache[key] = result
            try:
                with open(self.cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "result": result}, ensure_ascii=False) + "\n")
            except Exception as e:
                print(f"[Wiki] 缓存写入失败: {e}")

    async def search(self, entity):
        """entity -> {"entity": entity, "knowledge": <首段或空串>}。空实体/未找到 -> knowledge=""。"""
        entity = clean_entity(entity)
        if not entity:
            return {"entity": "", "knowledge": ""}

        key = self._key(entity)
        if key in self._cache:
            return self._cache[key]

        if self.offline:  # 离线且未命中 -> 不访问网络
            return {"entity": entity, "knowledge": ""}

        async with self._sem:
            if key in self._cache:
                return self._cache[key]
            try:
                obs = await asyncio.to_thread(
                    _search_step, entity, self.max_sentences, self.timeout, 0
                )
            except Exception as e:
                print(f"[Wiki] 检索失败 entity='{entity[:40]}': {e}")
                obs = ""
            if "Could not find" in (obs or ""):
                obs = ""
            result = {"entity": entity, "knowledge": (obs or "").strip()}
            await self._save(key, result)
            return result

    def format_evidence(self, wiki_result, max_chars=1200):
        """组织成给 verifier 的百科背景块。无知识时返回空串(调用方不追加, 不污染 generic 样本)。"""
        ent = (wiki_result or {}).get("entity", "")
        kn = (wiki_result or {}).get("knowledge", "")
        if not ent or not kn:
            return ""
        block = (
            f'[Encyclopedic background — Wikipedia lookup of key entity "{ent}"]\n'
            f"{kn}\n"
            f'(Use this ONLY to check whether the caption\'s factual CLAIM about "{ent}" is plausible/true '
            f"-> informs the TEXTUAL dimension. It does NOT prove image authenticity, and it does NOT prove "
            f"the image actually depicts this entity — a real, well-documented entity can still be paired with "
            f"a WRONG image, so do NOT treat this as evidence the cross-modal pairing is correct.)"
        )
        if max_chars and len(block) > max_chars:
            block = block[:max_chars] + "\n...[truncated]"
        return block

    async def aclose(self):
        pass