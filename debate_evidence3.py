"""
debate_evidence.py
==================
供双 Planner + Master 辩论结构使用的证据模块。

第一阶段(保留, 向后兼容):
  - SerperRetriever: caption -> Google(Serper) 检索, 磁盘缓存, 异步并发, 支持 offline 只读缓存
  - VERIFIER_PROMPT / parse_assessment / evidence_reward / build_reward_feedback (旧的 +1/-1/0)

第二阶段(新增, 当前默认使用):
  Training-Free Evidence-Critic Reinforcement for Policy Revision
    retrieved news -> evidence state -> evidence critic diagnosis
      -> source-attribution reward / counterfactual credit
      -> planner context-level policy revision (no parameter update)
  - EVIDENCE_CRITIC_PROMPT
  - parse_evidence_critic_output(raw)
  - build_critic_feedback(planner_name, planner_label, critic_result)

Serper key 仅从环境变量 SERPER_API_KEY 读取。
依赖: httpx  (pip install httpx)
"""

import asyncio
import hashlib
import json
import os
import re
from urllib.parse import urlparse

try:
    import httpx
except ImportError as e:  # pragma: no cover
    raise ImportError("需要 httpx: pip install httpx") from e


SERPER_API_KEY = os.environ.get("SERPER_API_KEY", "")

FOUR_LABELS = [
    "original",
    "textual_veracity_distortion",
    "visual_veracity_distortion",
    "cross_modal_consistency_distortion",
]

_OUTCOME_TO_LABEL = {
    "original": "original",
    "textual": "textual_veracity_distortion",
    "visual": "visual_veracity_distortion",
    "cross_modal": "cross_modal_consistency_distortion",
}

_VALID_DIAGNOSED_STATES = {
    "correct_or_supported",
    "textual_as_cross",
    "cross_as_textual",
    "unsupported_visual",
    "evidence_ignoring_original",
    "unfamiliarity_based_textual",
    "underdetermined",
    "other_source_misattribution",
}


# ══════════════════════════════════════════════════════════════
#  小工具(独立, 不依赖主文件)
# ══════════════════════════════════════════════════════════════

def _try_json(text):
    text = (text or "").strip()
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.I)
    obj = re.search(r"\{[\s\S]*\}", text)
    for cand in (text, fence.group(1) if fence else None, obj.group(0) if obj else None):
        if not cand:
            continue
        try:
            d = json.loads(cand)
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return None


try_parse_json_object = _try_json


def normalize_m3d_label(value, default=None):
    if isinstance(value, list):
        value = value[0] if value else ""
    s = re.sub(r"[^a-z_]", "", str(value or "").lower())
    if "textual" in s or s == "text":
        return "textual_veracity_distortion"
    if "visual" in s or s == "image":
        return "visual_veracity_distortion"
    if "cross" in s or "mismatch" in s:
        return "cross_modal_consistency_distortion"
    if "original" in s or "real" in s or "authentic" in s:
        return "original"
    return default


def clean_verdict(value, default="cross_modal_consistency_distortion"):
    lab = normalize_m3d_label(value, default=None)
    return lab if lab in FOUR_LABELS else default


def _clean_label(value, default="cross_modal_consistency_distortion"):
    return clean_verdict(value, default)


def as_float(value, default=0.0, lo=-1.0, hi=1.0):
    try:
        value = float(value)
    except Exception:
        return default
    return max(lo, min(hi, value))


def as_bool(value, default=False):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("true", "yes", "1", "present", "confirmed"):
            return True
        if s in ("false", "no", "0", "absent", "contradicted"):
            return False
    if value is None:
        return default
    return bool(value)


def list_of_strings(value, max_items=None):
    if value is None:
        return []
    if isinstance(value, str):
        items = [value.strip()] if value.strip() else []
    elif isinstance(value, list):
        items = []
        for x in value:
            s = json.dumps(x, ensure_ascii=False) if isinstance(x, dict) else str(x)
            s = s.strip()
            if s:
                items.append(s)
    else:
        s = str(value).strip()
        items = [s] if s else []
    return items[:max_items] if max_items is not None else items


# ══════════════════════════════════════════════════════════════
#  Serper 检索器(新增 offline 只读缓存开关)
# ══════════════════════════════════════════════════════════════

class SerperRetriever:
    def __init__(self, api_key=None, top_k=5, cache_path="./serper_cache.jsonl",
                 concurrency=8, timeout=20.0, query_max_chars=300,
                 gl="us", hl="en", use_news=True, offline=False):
        self.api_key = api_key or SERPER_API_KEY
        self.top_k = top_k
        self.cache_path = cache_path
        self.timeout = timeout
        self.query_max_chars = query_max_chars
        self.gl = gl
        self.hl = hl
        self.use_news = use_news
        self.offline = offline  # True: 只读缓存, 永不调用 API

        self._sem = asyncio.Semaphore(concurrency)
        self._lock = asyncio.Lock()
        self._cache = {}
        self._load_cache()
        self._client = httpx.AsyncClient(timeout=self.timeout)
        if not self.api_key and not self.offline:
            print("[Serper] 警告: 未检测到 API key")
        if self.offline:
            print(f"[Serper] offline 模式: 只读缓存, 不调用 API (已加载 {len(self._cache)} 条)")

    def _load_cache(self):
        if self.cache_path and os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            rec = json.loads(line)
                            self._cache[rec["key"]] = rec["results"]
                print(f"[Serper] 缓存 {len(self._cache)} 条: {self.cache_path}")
            except Exception as e:
                print(f"[Serper] 缓存加载失败: {e}")

    def _key(self, q):
        return hashlib.sha1(f"serper::{q}".encode("utf-8")).hexdigest()

    async def _save(self, key, results):
        if not self.cache_path:
            return
        async with self._lock:
            self._cache[key] = results
            try:
                with open(self.cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "results": results}, ensure_ascii=False) + "\n")
            except Exception as e:
                print(f"[Serper] 缓存写入失败: {e}")

    def build_query(self, caption):
        q = (caption or "").strip().replace("\n", " ")
        if self.query_max_chars and len(q) > self.query_max_chars:
            q = q[: self.query_max_chars]
        return q

    async def _post(self, endpoint, query):
        resp = await self._client.post(
            f"https://google.serper.dev/{endpoint}",
            headers={"X-API-KEY": self.api_key, "Content-Type": "application/json"},
            json={"q": query, "num": self.top_k, "gl": self.gl, "hl": self.hl},
        )
        resp.raise_for_status()
        return resp.json()

    async def search(self, caption):
        query = self.build_query(caption)
        if not query:
            return {"query": query, "organic": [], "news": []}

        key = self._key(query)
        if key in self._cache:
            return self._cache[key]

        # offline: 缓存没命中也不发请求, 直接返回空
        if self.offline:
            return {"query": query, "organic": [], "news": []}

        if not self.api_key:
            return {"query": query, "organic": [], "news": []}

        async with self._sem:
            if key in self._cache:
                return self._cache[key]
            organic, news = [], []
            for retry in range(3):
                try:
                    data = await self._post("search", query)
                    for it in (data.get("organic") or [])[: self.top_k]:
                        organic.append({"title": it.get("title", ""), "snippet": it.get("snippet", ""),
                                        "link": it.get("link", ""), "date": it.get("date", "")})
                    if self.use_news:
                        nd = await self._post("news", query)
                        for it in (nd.get("news") or [])[: self.top_k]:
                            news.append({"title": it.get("title", ""), "snippet": it.get("snippet", ""),
                                        "link": it.get("link", ""), "date": it.get("date", ""),
                                        "source": it.get("source", "")})
                    break
                except Exception as e:
                    if retry < 2:
                        await asyncio.sleep(2 ** retry)
                    else:
                        print(f"[Serper] 检索失败 q='{query[:50]}...': {e}")
            results = {"query": query, "organic": organic, "news": news}
            await self._save(key, results)
            return results

    def format_evidence(self, results, max_chars=2600):
        organic = results.get("organic", []) or []
        news = results.get("news", []) or []
        if not organic and not news:
            return ("(No web results found when searching the caption text. "
                    "Note: a fabricated/altered textual claim often returns no matching real news.)")
        lines = ["[Web evidence — Google search of the caption text]"]
        if news:
            lines.append("News results:")
            for i, r in enumerate(news, 1):
                dom = r.get("source") or urlparse(r.get("link", "")).netloc
                date = f", {r['date']}" if r.get("date") else ""
                lines.append(f"  N{i}. {r.get('title','')}")
                if r.get("snippet"):
                    lines.append(f"      {r['snippet']}")
                lines.append(f"      (source: {dom}{date})")
        if organic:
            lines.append("Organic results:")
            for i, r in enumerate(organic, 1):
                dom = urlparse(r.get("link", "")).netloc
                date = f", {r['date']}" if r.get("date") else ""
                lines.append(f"  O{i}. {r.get('title','')}")
                if r.get("snippet"):
                    lines.append(f"      {r['snippet']}")
                lines.append(f"      (source: {dom}{date})")
        block = "\n".join(lines)
        if max_chars and len(block) > max_chars:
            block = block[:max_chars] + "\n...[truncated]"
        return block

    async def aclose(self):
        try:
            await self._client.aclose()
        except Exception:
            pass


# ══════════════════════════════════════════════════════════════
#  第一阶段(旧, 保留向后兼容): verifier + evidence_reward(+1/-1/0)
# ══════════════════════════════════════════════════════════════

VERIFIER_PROMPT = """You are an evidence verifier. You SEE the sample image. You are given a caption and web evidence from Google-searching that caption text.

Caption:
"{caption}"

Web evidence:
{evidence_block}

Decide, using the image you see + the evidence text:
1. found_real_news: does the evidence contain a real news article clearly about the SAME event/entities as the caption? (true/false)
2. claim_consistent: if found, are the caption's who/what/when/where consistent with the article, not contradicted? (true/false/unknown)
3. image_matches_event: does the IMAGE depict the same event/scene/entities that the found real article describes? (true/false/unknown; unknown if no real article)
4. image_manipulation_suspected: independent of text, does the image show signs of manipulation / AI-generation / splicing? (true/false)

Map to evidence_outcome with this PRIORITY:
- if image_manipulation_suspected is true                            -> "visual"
- elif found_real_news AND claim_consistent AND image_matches_event   -> "original"
- elif found_real_news AND image_matches_event is false              -> "cross_modal"
- elif found_real_news is false OR claim_consistent is false          -> "textual"
- else                                                                -> "inconclusive"

Output ONLY this JSON:
{{
  "found_real_news": true,
  "claim_consistent": "true" | "false" | "unknown",
  "image_matches_event": "true" | "false" | "unknown",
  "image_manipulation_suspected": false,
  "evidence_outcome": "original" | "textual" | "visual" | "cross_modal" | "inconclusive",
  "reason": "1-2 sentences citing the specific evidence item"
}}
"""


def parse_assessment(raw):
    obj = _try_json(raw) or {}
    outcome = str(obj.get("evidence_outcome", "inconclusive")).lower().strip()
    if outcome not in ("original", "textual", "visual", "cross_modal", "inconclusive"):
        outcome = "inconclusive"
    return {
        "found_real_news": obj.get("found_real_news"),
        "claim_consistent": obj.get("claim_consistent"),
        "image_matches_event": obj.get("image_matches_event"),
        "image_manipulation_suspected": obj.get("image_manipulation_suspected"),
        "evidence_outcome": outcome,
        "expected_label": _OUTCOME_TO_LABEL.get(outcome),
        "reason": str(obj.get("reason", "")).strip(),
        "raw": raw or "",
    }


def evidence_reward(verdict, assessment):
    """旧版 +1 一致 / 0 证据不足 / -1 冲突。保留以兼容旧脚本。"""
    expected = assessment.get("expected_label")
    if expected is None:
        return 0.0
    return 1.0 if clean_verdict(verdict) == expected else -1.0


def build_reward_feedback(verdict, assessment):
    """旧版文字反馈。保留以兼容旧脚本。"""
    reward = evidence_reward(verdict, assessment)
    expected = assessment.get("expected_label")
    lines = [
        f"Web-evidence reward for your verdict '{verdict}': {reward:+.0f}",
        "  (+1 = matches the web evidence; -1 = conflicts; 0 = inconclusive)",
        f"Evidence outcome: {assessment.get('evidence_outcome')}"
        + (f" -> evidence-expected label: {expected}" if expected else " (no strong expectation)"),
        f"Verifier note: {assessment.get('reason', '')}",
        "The reward is guidance, not an order.",
    ]
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════
#  第二阶段(新): Training-Free Evidence-Critic Reinforcement
# ══════════════════════════════════════════════════════════════

EVIDENCE_CRITIC_PROMPT = """You are an Evidence Critic in a Training-Free Evidence-Critic Reinforcement procedure.

You DO NOT output a final label. You convert retrieved news into an EVIDENCE STATE, estimate
source-attribution action values for the four M3D labels, and DIAGNOSE the observable attribution
state of two planners. Your signal is used for context-level policy revision; no parameter update is assumed.

Caption:
"{caption}"

Retrieved web/news evidence (Google search of the caption text):
{evidence_block}

Planner1 initial judgment (observable attribution state):
{planner1_json}

Planner2 initial judgment (observable attribution state):
{planner2_json}

MasterJudge initial review:
{master_json}

Four M3D source-attribution labels:
- textual_veracity_distortion: the caption / textual claim ITSELF is refuted, fabricated, misleading, or unfound by the news evidence.
- visual_veracity_distortion: the IMAGE itself is forged / manipulated / AI-generated / visually fact-conflicting. News evidence usually CANNOT prove this unless there is explicit visual evidence.
- cross_modal_consistency_distortion: caption and image may each be plausible, but core event / person / place / object / action / context do NOT match (e.g. a real caption paired with a wrong image).
- original: caption is supported or not refuted, image is credible, and there is no concrete image-text inconsistency.

You MUST avoid:
- judging fake merely because no news was found;
- judging textual fake merely because an entity is unfamiliar;
- judging visual fake without explicit visual manipulation evidence;
- conflating textual falsity with cross-modal mismatch;
- equating "news is findable" with "original": a real caption may be paired with a wrong image (cross_modal).

Scoring rules:
- mean, lcb, current_action_value, best_counterfactual_value are all in [-1.0, 1.0].
- lcb is a conservative lower-confidence-bound: when evidence is weak, lcb should be clearly below mean.
- counterfactual_credit = current_action_value - best_counterfactual_value.
- If evidence is insufficient/underdetermined, DO NOT assign large negative values; counterfactual_credit should be near 0.
- visual_veracity_distortion requires explicit visual manipulation evidence; otherwise its conservative value must be low.
- Keep textual vs cross strictly separate: a refuted textual CLAIM is textual; a real caption with a WRONG image is cross.

Output ONLY this strict JSON object:

{{
  "stage": "evidence_critic_reinforcement",
  "evidence_profile": {{
    "news_claim_status": "supported" | "refuted" | "not_found" | "ambiguous",
    "event_existence": "confirmed" | "contradicted" | "unknown",
    "caption_core_claim": "short summary of caption claim",
    "news_core_event": "short summary of retrieved news evidence",
    "textual_contradiction": true,
    "image_news_alignment": "aligned" | "contradicted" | "insufficient",
    "visual_manipulation_evidence": "present" | "absent" | "insufficient",
    "cross_modal_mismatch_evidence": "present" | "absent" | "insufficient",
    "evidence_confidence": 0.0
  }},
  "action_values": {{
    "original": {{"mean": 0.0, "lcb": 0.0, "reason": "why this label is or is not supported"}},
    "textual_veracity_distortion": {{"mean": 0.0, "lcb": 0.0, "reason": "why this label is or is not supported"}},
    "visual_veracity_distortion": {{"mean": 0.0, "lcb": 0.0, "reason": "why this label is or is not supported"}},
    "cross_modal_consistency_distortion": {{"mean": 0.0, "lcb": 0.0, "reason": "why this label is or is not supported"}}
  }},
  "conservative_best_label": "original" | "textual_veracity_distortion" | "visual_veracity_distortion" | "cross_modal_consistency_distortion",
  "planner_diagnoses": {{
    "planner1": {{
      "previous_action": "original" | "textual_veracity_distortion" | "visual_veracity_distortion" | "cross_modal_consistency_distortion",
      "observable_attribution_state": "brief description of planner's visible decision state",
      "diagnosed_state": "correct_or_supported" | "textual_as_cross" | "cross_as_textual" | "unsupported_visual" | "evidence_ignoring_original" | "unfamiliarity_based_textual" | "underdetermined" | "other_source_misattribution",
      "is_error_state": true,
      "current_action_value": 0.0,
      "best_counterfactual_action": "original" | "textual_veracity_distortion" | "visual_veracity_distortion" | "cross_modal_consistency_distortion",
      "best_counterfactual_value": 0.0,
      "counterfactual_credit": 0.0,
      "diagnosis_reason": "why this planner's attribution is compatible or incompatible with the evidence profile",
      "revision_instruction": "specific instruction for planner reanalysis"
    }},
    "planner2": {{
      "previous_action": "original" | "textual_veracity_distortion" | "visual_veracity_distortion" | "cross_modal_consistency_distortion",
      "observable_attribution_state": "brief description of planner's visible decision state",
      "diagnosed_state": "correct_or_supported" | "textual_as_cross" | "cross_as_textual" | "unsupported_visual" | "evidence_ignoring_original" | "unfamiliarity_based_textual" | "underdetermined" | "other_source_misattribution",
      "is_error_state": true,
      "current_action_value": 0.0,
      "best_counterfactual_action": "original" | "textual_veracity_distortion" | "visual_veracity_distortion" | "cross_modal_consistency_distortion",
      "best_counterfactual_value": 0.0,
      "counterfactual_credit": 0.0,
      "diagnosis_reason": "why this planner's attribution is compatible or incompatible with the evidence profile",
      "revision_instruction": "specific instruction for planner reanalysis"
    }}
  }},
  "global_critic_summary": "one concise summary of evidence-based source attribution"
}}
"""


def _default_action_values():
    return {lab: {"mean": 0.0, "lcb": 0.0, "reason": ""} for lab in FOUR_LABELS}


def _default_diagnosis(prev_label="cross_modal_consistency_distortion"):
    return {
        "previous_action": clean_verdict(prev_label),
        "observable_attribution_state": "",
        "diagnosed_state": "underdetermined",
        "is_error_state": False,
        "current_action_value": 0.0,
        "best_counterfactual_action": clean_verdict(prev_label),
        "best_counterfactual_value": 0.0,
        "counterfactual_credit": 0.0,
        "diagnosis_reason": "",
        "revision_instruction": "Evidence underdetermined; keep uncertainty and follow your role-bias fallback.",
    }


def _default_critic_result():
    return {
        "stage": "evidence_critic_reinforcement",
        "evidence_profile": {
            "news_claim_status": "ambiguous",
            "event_existence": "unknown",
            "caption_core_claim": "",
            "news_core_event": "",
            "textual_contradiction": False,
            "image_news_alignment": "insufficient",
            "visual_manipulation_evidence": "insufficient",
            "cross_modal_mismatch_evidence": "insufficient",
            "evidence_confidence": 0.0,
        },
        "action_values": _default_action_values(),
        "conservative_best_label": "cross_modal_consistency_distortion",
        "planner_diagnoses": {
            "planner1": _default_diagnosis(),
            "planner2": _default_diagnosis(),
        },
        "global_critic_summary": "",
        "raw": "",
    }


def _parse_one_diagnosis(d, fallback_prev="cross_modal_consistency_distortion"):
    if not isinstance(d, dict):
        return _default_diagnosis(fallback_prev)

    diag_state = str(d.get("diagnosed_state", "underdetermined")).strip().lower()
    if diag_state not in _VALID_DIAGNOSED_STATES:
        diag_state = "underdetermined"

    current_v = as_float(d.get("current_action_value", 0.0), 0.0)
    best_v = as_float(d.get("best_counterfactual_value", 0.0), 0.0)
    # 按定义强制 credit = current - best, 避免 LLM 给的不一致
    credit = as_float(current_v - best_v, 0.0)

    return {
        "previous_action": clean_verdict(d.get("previous_action"), fallback_prev),
        "observable_attribution_state": str(d.get("observable_attribution_state", "")).strip(),
        "diagnosed_state": diag_state,
        "is_error_state": as_bool(
            d.get("is_error_state", diag_state not in ("correct_or_supported", "underdetermined")),
            diag_state not in ("correct_or_supported", "underdetermined"),
        ),
        "current_action_value": current_v,
        "best_counterfactual_action": clean_verdict(d.get("best_counterfactual_action"), fallback_prev),
        "best_counterfactual_value": best_v,
        "counterfactual_credit": credit,
        "diagnosis_reason": str(d.get("diagnosis_reason", "")).strip(),
        "revision_instruction": str(d.get("revision_instruction", "")).strip()
            or "Revise only if evidence supports the counterfactual attribution.",
    }


def parse_evidence_critic_output(raw):
    """Robust 解析 Evidence Critic 输出; 任何缺失/异常都回落到安全默认结构。"""
    obj = _try_json(raw)
    if not isinstance(obj, dict):
        res = _default_critic_result()
        res["raw"] = raw or ""
        return res

    ep_in = obj.get("evidence_profile", {}) or {}
    ncs = str(ep_in.get("news_claim_status", "ambiguous")).strip().lower()
    if ncs not in ("supported", "refuted", "not_found", "ambiguous"):
        ncs = "ambiguous"
    ee = str(ep_in.get("event_existence", "unknown")).strip().lower()
    if ee not in ("confirmed", "contradicted", "unknown"):
        ee = "unknown"
    ina = str(ep_in.get("image_news_alignment", "insufficient")).strip().lower()
    if ina not in ("aligned", "contradicted", "insufficient"):
        ina = "insufficient"
    vme = str(ep_in.get("visual_manipulation_evidence", "insufficient")).strip().lower()
    if vme not in ("present", "absent", "insufficient"):
        vme = "insufficient"
    cmme = str(ep_in.get("cross_modal_mismatch_evidence", "insufficient")).strip().lower()
    if cmme not in ("present", "absent", "insufficient"):
        cmme = "insufficient"

    evidence_profile = {
        "news_claim_status": ncs,
        "event_existence": ee,
        "caption_core_claim": str(ep_in.get("caption_core_claim", "")).strip(),
        "news_core_event": str(ep_in.get("news_core_event", "")).strip(),
        "textual_contradiction": as_bool(ep_in.get("textual_contradiction", False), False),
        "image_news_alignment": ina,
        "visual_manipulation_evidence": vme,
        "cross_modal_mismatch_evidence": cmme,
        "evidence_confidence": as_float(ep_in.get("evidence_confidence", 0.0), 0.0, lo=0.0, hi=1.0),
    }

    av_in = obj.get("action_values", {}) or {}
    action_values = {}
    for lab in FOUR_LABELS:
        cell = av_in.get(lab, {}) or {}
        action_values[lab] = {
            "mean": as_float(cell.get("mean", 0.0), 0.0),
            "lcb": as_float(cell.get("lcb", 0.0), 0.0),
            "reason": str(cell.get("reason", "")).strip(),
        }

    conservative_best = clean_verdict(obj.get("conservative_best_label"), "cross_modal_consistency_distortion")

    pd_in = obj.get("planner_diagnoses", {}) or {}
    diag1 = _parse_one_diagnosis(pd_in.get("planner1", {}))
    diag2 = _parse_one_diagnosis(pd_in.get("planner2", {}))

    return {
        "stage": "evidence_critic_reinforcement",
        "evidence_profile": evidence_profile,
        "action_values": action_values,
        "conservative_best_label": conservative_best,
        "planner_diagnoses": {"planner1": diag1, "planner2": diag2},
        "global_critic_summary": str(obj.get("global_critic_summary", "")).strip(),
        "raw": raw or "",
    }


def build_critic_feedback(planner_name, planner_label, critic_result):
    """把 Evidence-Critic 诊断组织成给 planner reanalysis 的 context-level reinforcement 反馈。"""
    critic_result = critic_result or _default_critic_result()
    ep = critic_result.get("evidence_profile", {}) or {}
    av = critic_result.get("action_values", {}) or {}
    diag = (critic_result.get("planner_diagnoses", {}) or {}).get(planner_name, {}) or _default_diagnosis(planner_label)

    lines = []
    lines.append("Training-Free Evidence-Critic Reinforcement Feedback")
    lines.append("")
    lines.append("Evidence state:")
    lines.append(f"- News claim status: {ep.get('news_claim_status')}")
    lines.append(f"- Event existence: {ep.get('event_existence')}")
    lines.append(f"- Caption core claim: {ep.get('caption_core_claim')}")
    lines.append(f"- Retrieved news core event: {ep.get('news_core_event')}")
    lines.append(f"- Textual contradiction: {ep.get('textual_contradiction')}")
    lines.append(f"- Image-news alignment: {ep.get('image_news_alignment')}")
    lines.append(f"- Visual manipulation evidence: {ep.get('visual_manipulation_evidence')}")
    lines.append(f"- Cross-modal mismatch evidence: {ep.get('cross_modal_mismatch_evidence')}")
    lines.append(f"- Evidence confidence: {ep.get('evidence_confidence')}")
    lines.append("")
    lines.append(f"Conservative best label (source-attribution): {critic_result.get('conservative_best_label')}")
    lines.append("")
    lines.append("Your previous action (observable attribution state):")
    lines.append(f"- Previous action: {diag.get('previous_action', clean_verdict(planner_label))}")
    lines.append(f"- Observable attribution state: {diag.get('observable_attribution_state')}")
    lines.append("")
    lines.append("Critic diagnosis:")
    lines.append(f"- Diagnosed state: {diag.get('diagnosed_state')}")
    lines.append(f"- Is error state: {diag.get('is_error_state')}")
    lines.append(f"- Current action value: {diag.get('current_action_value')}")
    lines.append(f"- Best counterfactual action: {diag.get('best_counterfactual_action')}")
    lines.append(f"- Best counterfactual value: {diag.get('best_counterfactual_value')}")
    lines.append(f"- Counterfactual credit (current - best): {diag.get('counterfactual_credit')}")
    lines.append("")
    lines.append("Diagnosis reason:")
    lines.append(f"{diag.get('diagnosis_reason')}")
    lines.append("")
    lines.append("Source-attribution revision instruction:")
    lines.append(f"{diag.get('revision_instruction')}")
    lines.append("")
    lines.append("Action values (source-attribution reward per label):")
    for lab in FOUR_LABELS:
        cell = av.get(lab, {"mean": 0.0, "lcb": 0.0, "reason": ""})
        lines.append(f"- {lab}: mean={cell.get('mean')}, lcb={cell.get('lcb')} | {cell.get('reason')}")
    lines.append("")
    lines.append("Note: this critic reward is guidance, not an order; "
                 "revise only if evidence supports the counterfactual source attribution. "
                 "If evidence is underdetermined, preserve uncertainty and follow your role-bias fallback. "
                 "This is a context-level policy revision; no parameter update is assumed.")
    return "\n".join(lines)
