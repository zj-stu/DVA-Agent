#!/usr/bin/env python3
"""Isolated-worker hypothesis-world orchestration for four-class detection.

This is a complete label-producing method file.  It imports
``auxiliary_joint_agent_pipeline`` only for dataset/image/retrieval/API I/O and
metric printing.  No baseline assessment, baseline prediction, label vote,
post-hoc flip, or ground-truth-dependent rule is called.

Architecture
------------
1. T -> E_txt and I -> C_img are generated in modality isolation.
2. Narrow workers run with mutually isolated contexts:
   - world simulator: (T, E_txt), observation blind;
   - retrieval worker: T only, returning titles/snippets;
   - factual worker: (T, E_txt, retrieved text), image blind;
   - internal-knowledge worker: (T, E_txt), image/retrieval blind;
   - authenticity worker: (I, C_img), caption and retrieval blind;
   - relation worker: (T, I, E_txt, C_img), retrieval and hypotheses blind.
3. Every worker returns a compact typed conclusion.  Long evidence and raw
   pixels are discarded at the worker boundary.
4. A clean orchestrator receives only the compact hypothesis board and compact
   worker conclusions.  Its single four-world argmax is the only label path.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import hashlib
import html
from io import BytesIO
import json
import os
import random
import re
import urllib.parse
from typing import Any, Dict, List, Tuple

import httpx
import numpy as np
from PIL import Image, ImageDraw

import auxiliary_joint_agent_pipeline as infra


LABEL_ORIGINAL = infra.LABEL_ORIGINAL
LABEL_TEXTUAL = infra.LABEL_TEXTUAL
LABEL_VISUAL = infra.LABEL_VISUAL
LABEL_CROSS = infra.LABEL_CROSS
CLASS_LABELS = infra.CLASS_LABELS

WORLD_TO_LABEL = {
    "original": LABEL_ORIGINAL,
    "textual": LABEL_TEXTUAL,
    "visual": LABEL_VISUAL,
    "cross": LABEL_CROSS,
}
WORLD_KEYS = tuple(WORLD_TO_LABEL)


_LIVE_SEARCH_CACHES: Dict[str, Dict[str, Any]] = {}
_LIVE_SEARCH_SEMAPHORES: Dict[int, asyncio.Semaphore] = {}
_ONLINE_SERPER_RETRIEVERS: Dict[Tuple[int, str], Any] = {}
_REFERENCE_SEARCH_SEMAPHORES: Dict[int, asyncio.Semaphore] = {}


def _strip_html(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", value or "")
    value = html.unescape(value)
    return re.sub(r"\s+", " ", value).strip()


def _parse_duckduckgo_html(page: str, top_k: int) -> List[Dict[str, str]]:
    titles = re.findall(
        r'class="result__a"[^>]*>(.*?)</a>',
        page or "",
        flags=re.I | re.S,
    )
    snippets = re.findall(
        r'class="result__snippet"[^>]*>(.*?)</a>',
        page or "",
        flags=re.I | re.S,
    )
    results: List[Dict[str, str]] = []
    for index, raw_title in enumerate(titles):
        title = _strip_html(raw_title)
        snippet = (
            _strip_html(snippets[index])
            if index < len(snippets)
            else ""
        )
        if title or snippet:
            results.append({"title": title[:300], "snippet": snippet[:700]})
        if len(results) >= top_k:
            break
    return results


def _load_live_cache(path: str) -> Dict[str, Any]:
    if path in _LIVE_SEARCH_CACHES:
        return _LIVE_SEARCH_CACHES[path]
    cache: Dict[str, Any] = {}
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                    if row.get("key"):
                        cache[str(row["key"])] = row
                except Exception:
                    continue
    _LIVE_SEARCH_CACHES[path] = cache
    return cache


async def run_live_search_worker(
    caption: str,
    args,
) -> Dict[str, Any]:
    """Read-only caption search; no image, label or worker state is disclosed."""
    query = re.sub(r"\s+", " ", str(caption or "")).strip()[:300]
    key = hashlib.sha256(("ddg::" + query).encode("utf-8")).hexdigest()
    cache_path = str(args.live_search_cache)
    cache = _load_live_cache(cache_path)
    if key in cache:
        row = cache[key]
        return {
            "query": query,
            "results": list(row.get("results") or []),
            "cache_hit": True,
            "external_fields_sent": ["caption_text"],
        }
    if not query:
        return {
            "query": "",
            "results": [],
            "cache_hit": False,
            "external_fields_sent": [],
        }

    loop_key = id(asyncio.get_running_loop())
    semaphore = _LIVE_SEARCH_SEMAPHORES.setdefault(
        loop_key,
        asyncio.Semaphore(max(1, int(args.live_search_concurrency))),
    )
    url = (
        "https://html.duckduckgo.com/html/?q="
        + urllib.parse.quote_plus(query)
    )
    results: List[Dict[str, str]] = []
    error = ""
    async with semaphore:
        try:
            async with httpx.AsyncClient(
                timeout=float(args.live_search_timeout),
                follow_redirects=True,
                headers={"User-Agent": "Mozilla/5.0"},
            ) as client:
                response = await client.get(url)
                response.raise_for_status()
                results = _parse_duckduckgo_html(
                    response.text,
                    max(1, int(args.live_search_top_k)),
                )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:300]

    row = {
        "key": key,
        "query": query,
        "results": results,
        "error": error,
    }
    cache[key] = row
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "query": query,
        "results": results,
        "cache_hit": False,
        "error": error,
        "external_fields_sent": ["caption_text"],
    }


def format_live_search(result: Dict[str, Any]) -> str:
    rows = list((result or {}).get("results") or [])
    if not rows:
        return "[LIVE SEARCH] no usable result"
    lines = ["[LIVE SEARCH TITLES AND SNIPPETS]"]
    for index, row in enumerate(rows, 1):
        lines.append(
            f"{index}. {_text(row.get('title'), 300)} — "
            f"{_text(row.get('snippet'), 700)}"
        )
    return "\n".join(lines)


async def run_online_serper_worker(
    caption: str,
    args,
) -> Dict[str, Any]:
    """Authorized read-only retrieval; only the caption field is disclosed."""
    loop_key = id(asyncio.get_running_loop())
    cache_path = str(args.online_serper_cache)
    client_key = (loop_key, cache_path)
    retriever = _ONLINE_SERPER_RETRIEVERS.get(client_key)
    if retriever is None:
        retriever = infra.SerperRetriever(
            top_k=max(1, int(args.search_top_k)),
            cache_path=cache_path,
            concurrency=max(1, int(args.online_serper_concurrency)),
            timeout=float(args.online_serper_timeout),
            offline=False,
        )
        _ONLINE_SERPER_RETRIEVERS[client_key] = retriever
    query = retriever.build_query(caption)
    key = retriever._key(query)
    cache_hit = key in retriever._cache
    results = await retriever.search(caption)
    return {
        "query": query,
        "results": results,
        "formatted": retriever.format_evidence(results, max_chars=3200),
        "cache_hit": cache_hit,
        "result_count": (
            len(results.get("organic") or [])
            + len(results.get("news") or [])
        ),
        "external_fields_sent": [] if cache_hit else ["caption_text"],
        "error": "",
    }


async def run_reference_image_search_worker(
    caption: str,
    args,
) -> Dict[str, Any]:
    """Caption-only public reference-image retrieval; current image is local."""
    query = re.sub(r"\s+", " ", str(caption or "")).strip()[:300]
    top_k = max(1, int(args.reference_image_top_k))
    key = hashlib.sha256(
        (f"serper-images-v2::{top_k}::" + query).encode("utf-8")
    ).hexdigest()
    cache_path = str(args.reference_image_cache)
    cache = _load_live_cache(cache_path)
    if key in cache and not (
        cache[key].get("error") and not cache[key].get("images")
    ):
        row = cache[key]
        return {
            "query": query,
            "images": list(row.get("images") or []),
            "provider": str(
                row.get("provider") or "serper_public_images"
            ),
            "cache_hit": True,
            "external_fields_sent": [],
            "error": str(row.get("error", "")),
        }
    loop_key = id(asyncio.get_running_loop())
    semaphore = _REFERENCE_SEARCH_SEMAPHORES.setdefault(
        loop_key,
        asyncio.Semaphore(max(1, int(args.reference_image_concurrency))),
    )
    client_key = (loop_key, str(args.online_serper_cache))
    retriever = _ONLINE_SERPER_RETRIEVERS.get(client_key)
    if retriever is None:
        retriever = infra.SerperRetriever(
            top_k=max(1, int(args.reference_image_top_k)),
            cache_path=str(args.online_serper_cache),
            concurrency=max(1, int(args.online_serper_concurrency)),
            timeout=float(args.online_serper_timeout),
            offline=False,
        )
        _ONLINE_SERPER_RETRIEVERS[client_key] = retriever
    images: List[Dict[str, str]] = []
    error = ""
    provider = "serper_public_images"
    async with semaphore:
        for retry in range(5):
            try:
                data = await retriever._post("images", query)
                for item in (data.get("images") or [])[:top_k]:
                    images.append(
                        {
                            "title": _text(item.get("title"), 300),
                            "image_url": _text(item.get("imageUrl"), 1200),
                            "thumbnail_url": _text(
                                item.get("thumbnailUrl"),
                                1200,
                            ),
                            "source": _text(item.get("source"), 160),
                        }
                    )
                error = ""
                break
            except httpx.HTTPStatusError as exc:
                response_body = _text(exc.response.text, 180)
                error = (
                    f"{type(exc).__name__}: status={exc.response.status_code} "
                    f"body={response_body}"
                )[:300]
                if (
                    exc.response.status_code == 400
                    and "not enough credits" in response_body.lower()
                ):
                    try:
                        images = await _duckduckgo_reference_images(
                            query,
                            top_k,
                            float(args.online_serper_timeout),
                        )
                        provider = "duckduckgo_public_images"
                        error = "" if images else "DuckDuckGo returned no images"
                    except Exception as fallback_exc:
                        try:
                            images = await _bing_reference_images(
                                query,
                                top_k,
                                float(args.online_serper_timeout),
                            )
                            provider = "bing_public_images"
                            error = "" if images else "Bing returned no images"
                        except Exception as bing_exc:
                            error = (
                                "Serper credits exhausted; "
                                f"DuckDuckGo {type(fallback_exc).__name__}; "
                                f"Bing {type(bing_exc).__name__}: {bing_exc}"
                            )[:300]
                    break
                if exc.response.status_code == 429 and retry < 4:
                    await asyncio.sleep(2 ** (retry + 1))
                    continue
                break
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"[:300]
                break
    row = {
        "key": key,
        "query": query,
        "images": images,
        "provider": provider,
        "error": error,
    }
    cache[key] = row
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "query": query,
        "images": images,
        "provider": provider,
        "cache_hit": False,
        "external_fields_sent": ["caption_text"],
        "error": error,
    }


async def _duckduckgo_reference_images(
    query: str,
    top_k: int,
    timeout: float,
) -> List[Dict[str, str]]:
    """Caption-only DuckDuckGo Images fallback with no current-image upload."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "Chrome/124.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=True,
        headers=headers,
    ) as client:
        landing = await client.get("https://duckduckgo.com/", params={"q": query})
        landing.raise_for_status()
        token_match = re.search(
            r"(?:vqd=|vqd['\"]?\\s*[:=]\\s*['\"])([\\d-]+)",
            landing.text,
        )
        if not token_match:
            raise ValueError("missing DuckDuckGo vqd token")
        response = await client.get(
            "https://duckduckgo.com/i.js",
            params={
                "l": "us-en",
                "o": "json",
                "q": query,
                "vqd": token_match.group(1),
                "f": ",,,",
            },
            headers={**headers, "Referer": str(landing.url)},
        )
        response.raise_for_status()
        payload = response.json()
    images: List[Dict[str, str]] = []
    for item in (payload.get("results") or [])[: max(1, int(top_k))]:
        images.append(
            {
                "title": _text(item.get("title"), 300),
                "image_url": _text(item.get("image"), 1200),
                "thumbnail_url": _text(item.get("thumbnail"), 1200),
                "source": _text(item.get("source") or item.get("url"), 160),
            }
        )
    return images


async def _bing_reference_images(
    query: str,
    top_k: int,
    timeout: float,
) -> List[Dict[str, str]]:
    """Caption-only Bing Images HTML fallback."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "Chrome/124.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=True,
        headers=headers,
    ) as client:
        response = await client.get(
            "https://www.bing.com/images/search",
            params={"q": query, "form": "HDRSC2", "first": 1},
        )
        response.raise_for_status()
    images: List[Dict[str, str]] = []
    for raw in re.findall(r'class="iusc"[^>]+m="([^"]+)"', response.text):
        try:
            item = json.loads(html.unescape(raw))
        except Exception:
            continue
        image_url = _text(item.get("murl"), 1200)
        thumbnail_url = _text(item.get("turl"), 1200)
        if not image_url and not thumbnail_url:
            continue
        images.append(
            {
                "title": _text(item.get("t"), 300),
                "image_url": image_url,
                "thumbnail_url": thumbnail_url,
                "source": _text(item.get("purl"), 160),
            }
        )
        if len(images) >= max(1, int(top_k)):
            break
    return images


async def build_reference_collages(
    current_image_path: str,
    reference_result: Dict[str, Any],
    args,
) -> Tuple[List[str], List[Dict[str, str]]]:
    os.makedirs(args.reference_image_dir, exist_ok=True)
    usable: List[Dict[str, str]] = []
    async with httpx.AsyncClient(
        timeout=float(args.reference_download_timeout),
        follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0"},
    ) as client:
        for item in list(reference_result.get("images") or []):
            if len(usable) >= min(6, max(1, int(args.reference_image_top_k))):
                break
            for url in (item.get("thumbnail_url"), item.get("image_url")):
                if not url:
                    continue
                digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
                local_path = os.path.join(
                    args.reference_image_dir,
                    digest + ".img",
                )
                try:
                    if not os.path.exists(local_path):
                        response = await client.get(url)
                        response.raise_for_status()
                        with Image.open(BytesIO(response.content)) as probe:
                            probe.convert("RGB").save(
                                local_path,
                                format="JPEG",
                            )
                    with Image.open(local_path) as probe:
                        probe.verify()
                    usable.append({**item, "local_path": local_path})
                    break
                except Exception:
                    continue
    if not usable:
        return [], []

    collage_paths: List[str] = []
    panel = 384
    for group_index, start in enumerate(range(0, len(usable), 3)):
        group = usable[start : start + 3]
        if not group:
            continue
        canvas = Image.new("RGB", (panel * 2, panel * 2), "white")
        draw = ImageDraw.Draw(canvas)
        cells = [(current_image_path, "CURRENT")] + [
            (item["local_path"], f"REFERENCE {start + index}")
            for index, item in enumerate(group, 1)
        ]
        for index, (path, label) in enumerate(cells):
            x = (index % 2) * panel
            y = (index // 2) * panel
            with Image.open(path) as source:
                image = source.convert("RGB")
                image.thumbnail((panel - 12, panel - 34))
                px = x + (panel - image.width) // 2
                py = y + 28 + (panel - 34 - image.height) // 2
                canvas.paste(image, (px, py))
            draw.rectangle((x, y, x + panel, y + 26), fill="white")
            draw.text((x + 8, y + 7), label, fill="black")
        collage_key = hashlib.sha256(
            (
                current_image_path
                + f"::group{group_index}::"
                + "::".join(item["local_path"] for item in group)
            ).encode("utf-8")
        ).hexdigest()
        collage_path = os.path.join(
            args.reference_image_dir,
            "collage_" + collage_key + ".jpg",
        )
        canvas.save(collage_path, quality=90)
        collage_paths.append(collage_path)
    return collage_paths, usable


WORLD_SIMULATOR_PROMPT = """You are a counterfactual world simulator.
You see ONLY a caption and its caption-only auxiliary representation E_txt.
You never see the real image, image description, web evidence, worker output,
prediction, or dataset label. Do not classify the sample.

CAPTION:
{caption}

E_txt:
{text_aux}

Write a compact expectation board for four mutually exclusive causal worlds.
Each field must be at most 18 English words.

- original: caption factually acceptable, authentic image, visible content
  compatible with the caption.
- textual: a MATERIAL caption assertion is contradicted, explicitly debunked,
  or an extraordinary/high-indexability claim lacks independent corroboration
  beyond repetition of the same rumor/headline.
- visual: caption/scene semantics correspond, but pixels contain concrete
  generation, compositing, anatomy, geometry, lighting or physics artifacts.
- cross: caption and image are individually plausible, but the image positively
  shows a different entity, event, place, action, object or relation.

Do not require pixels to prove dates, careers, opinions, causes, history,
relationships, reported speech or outcomes. Mere search absence is not a
contradiction.

Output ONLY:
{{
  "original": {{"decisive": "brief expected observation"}},
  "textual": {{"decisive": "brief expected observation"}},
  "visual": {{"decisive": "brief expected observation"}},
  "cross": {{"decisive": "brief expected observation"}}
}}
"""


FACT_WORKER_PROMPT = """You are an image-blind evidence-corroboration worker
with one narrow job. You cannot see the image, C_img, hypotheses, other workers
or any previous prediction. Judge whether the UNDERLYING material assertion in
the ORIGINAL caption is independently established by the supplied evidence.

ORIGINAL CAPTION:
{caption}

CAPTION-ONLY E_txt:
{text_aux}

RETRIEVED TEXT:
{evidence}

Rules:
- First classify the claim: generic_visual, verifiable_report,
  subjective_rumor, or extraordinary.
- Then classify the evidence: independent_confirmation, headline_repetition,
  direct_conflict, or irrelevant.
- An exact or near-exact search title proves that the claim was published, not
  that it is true. Gossip/social/video results merely repeating "rumor",
  "report", "claims", anonymous feelings or sensational wording are
  headline_repetition unless reliable independent sources establish the fact.
- supported requires reliable independent evidence for every material
  assertion, not topical overlap or repetition of the same wording.
- contradicted requires a direct same-entity, same-event, same-time conflict,
  reliable explicit debunk, or authoritative correction. A later development
  does not contradict what was scheduled or reported earlier.
- suspicious_unsupported is reserved for a public high-indexability claim,
  extraordinary scientific/medical claim, or concrete sensational allegation
  when results only repeat the allegation or provide no reliable independent
  corroboration. Do not use it for ordinary personal captions or visual scene
  descriptions.
- For ordinary visually descriptive captions with no external fact to check,
  use unverified.
- Audit the original wording literally. Never repair a wrong date/number/role
  by calling it approximate, a peak, context, rollout or interpretation.
- E_txt is fallible and may not replace the original claim.

Return ONLY one compact JSON object; conclusion must be at most 24 words:
{{
  "claim_kind": "generic_visual" | "verifiable_report" | "subjective_rumor" | "extraordinary",
  "evidence_mode": "independent_confirmation" | "headline_repetition" | "direct_conflict" | "irrelevant",
  "status": "supported" | "contradicted" | "suspicious_unsupported" | "unverified",
  "confidence": 0.0,
  "conclusion": "single decisive textual comparison"
}}

Confidence means confidence in YOUR EVIDENCE DIAGNOSIS, not probability that
the caption is true. If the suspicious_unsupported criteria are clearly met,
use 0.90--1.00 even though evidence support for the caption itself is absent.
"""


KNOWLEDGE_WORKER_PROMPT = """You are an image-blind INTERNAL-KNOWLEDGE
falsification worker. You see only the original caption and its caption-only
representation E_txt. You never see the image, C_img, retrieval results,
hypotheses, other workers, predictions or dataset labels.

ORIGINAL CAPTION:
{caption}

CAPTION-ONLY E_txt:
{text_aux}

Use the model's stable factual knowledge to test the caption's material claims.
This worker complements an independent retrieval worker when its offline cache
is missing; do not pretend to have searched the web.

Rules:
- contradicted requires that you can state a specific corrected fact that
  conflicts with the original identity, date, number, role, location, event,
  action, quotation or relation.
- supported requires a stable well-known fact that supports the complete
  material claim, not merely topical plausibility.
- unverified is mandatory for obscure news events, generic scenes, subjective
  language, uncertain memory, or when you cannot state the correction.
- Never infer falsity from awkward wording, rarity, missing context or E_txt.
- Confidence >= 0.90 is allowed only when the corrected fact is concrete and
  you are highly certain. Otherwise use unverified.

Output ONLY one compact JSON object:
{{
  "status": "supported" | "contradicted" | "unverified",
  "confidence": 0.0,
  "corrected_fact": "specific correction if contradicted, otherwise empty",
  "conclusion": "at most 24 words"
}}
"""


CLAIM_RISK_WORKER_PROMPT = """You are a caption-only epistemic-risk worker.
You see only the ORIGINAL caption and E_txt. You never see the image, C_img,
retrieval, hypotheses, other workers, predictions or labels. Do not fact-check
from memory. Classify what KIND of claim would require corroboration.

ORIGINAL CAPTION:
{caption}

CAPTION-ONLY E_txt:
{text_aux}

- ordinary: visually descriptive, personal, humorous, or mundane language.
- reportable: neutral named public event, role, date, location or quotation
  that ordinary reporting could directly establish.
- rumor_like: private feelings, romance, pregnancy rumor, affair, jealousy,
  anonymous insider claim, outrage, sensational accusation, or headline using
  "rumor", "report", "claims", "exposed", "secret", or clickbait certainty.
- extraordinary: dramatic scientific/medical breakthrough, conspiracy,
  impossible communication, sweeping danger or implausible quantitative claim.
- A celebrity name alone is not rumor_like; the epistemic form must be risky.
- Confidence is confidence in the TYPE classification, not truth probability.

Output ONLY:
{{
  "risk": "ordinary" | "reportable" | "rumor_like" | "extraordinary",
  "confidence": 0.0,
  "trigger": "at most 16 words naming the linguistic trigger"
}}
"""


AUTHENTICITY_WORKER_PROMPT = """You are a caption-blind image-authenticity
inspector with one narrow job. You see the raw image and its image-only
description C_img. You never see the caption, E_txt, retrieval, hypotheses,
other workers or any prediction.

C_img:
{image_aux}

Judge only whether the pixels are an authentic coherent photograph or contain
a concrete manipulation/AI-generation cue.

- manipulated requires a localized, nameable cue: impossible anatomy or
  object geometry, malformed text/limbs, incompatible lighting/reflection,
  compositing boundary, repeated texture, impossible attachment or physics.
- Also inspect hands gripping tools/weapons, face-to-neck boundaries, celebrity
  lookalikes, identity/face replacement, pasted digital UI/cursor elements,
  duplicated object parts and inconsistent depth-of-field around composites.
- authentic means a coherent natural image without a concrete cue.
- uncertain means resolution genuinely prevents a decision.
- Blur, compression, odd subject matter or dramatic color alone are not
  manipulation. A meme/screenshot is manipulated only when a localized
  inserted UI, identity replacement or composite boundary is actually visible.
- A surreal inserted object or identity-conditioned impossible physical
  alteration is manipulation when its pixel integration is visibly implausible.

Return ONLY one compact JSON object; cue must be at most 24 words:
{{
  "status": "authentic" | "manipulated" | "uncertain",
  "confidence": 0.0,
  "cue": "single decisive visible cue or no concrete cue"
}}
"""


RELATION_WORKER_PROMPT = """You are a retrieval-blind image-caption relation
checker with one narrow job. You see the raw image, original caption and two
modality-isolated auxiliary representations. You never see web evidence,
hypotheses, other workers or any prediction.

ORIGINAL CAPTION:
{caption}

C_img (image-only, fallible):
{image_aux}

E_txt (caption-only, fallible):
{text_aux}

Judge only the VISUALLY CHECKABLE relationship.

- mismatch requires the pixels to POSITIVELY show a different nameable person,
  object, place, event, action, count, visible attribute or relation.
- match means the visible subject/context is compatible with what the caption
  genuinely requires the picture to depict.
- uncertain means identity/context cannot be resolved.
- Never call it mismatch merely because pixels cannot prove a date, career,
  opinion, cause, history, relationship, reported speech, future outcome,
  identity of a small face, or other nonvisual news fact.
- The expected_visual field in E_txt is a hypothetical aid, NOT a requirement
  that a contextual news photo literally show a chart, purchase, quote,
  ranking, past action, mental state, or every named participant.
- Missing detail, crop, camera angle, unrecognized identity, "not visible", and
  "does not show" are absence, not positive conflict; use uncertain.
- For contextual news photographs, showing the named subject or compatible
  event context is enough. A hospital claim need not show a hospital; a career
  claim need not show a workplace; a quote need not be printed.
- Compare raw pixels first. C_img and E_txt are fallible hints.
- An impossible-looking object that still semantically depicts the caption is
  a visual-authenticity issue, not a cross mismatch.

Return ONLY one compact JSON object; actual/required/conclusion each at most
18 words:
{{
  "status": "match" | "mismatch" | "uncertain",
  "confidence": 0.0,
  "visuality": "direct" | "contextual" | "nonvisual",
  "positive_conflict": true | false,
  "actual": "positively visible content",
  "required": "genuinely required visible content",
  "conclusion": "single actual-versus-required comparison"
}}
"""


EVIDENCE_ALIGNMENT_WORKER_PROMPT = """You are an evidence-grounded visual
alignment worker with one narrow job. You see the raw image, ORIGINAL caption,
C_img and retrieved titles/snippets. You never see E_txt, world hypotheses,
other workers, predictions or labels.

ORIGINAL CAPTION:
{caption}

C_img (image-only, fallible):
{image_aux}

RETRIEVED TEXT:
{evidence}

First decide whether evidence independently establishes a concrete event or
subject corresponding to the caption. Then ask whether the pixels positively
depict that same event/subject or a different nameable one.

- mismatch requires BOTH independently supporting evidence AND a positive
  visible alternative: different person/object/place/event/action/count/text.
- Do not infer mismatch from a missing chart, date, quote, role, statistic,
  identity of a small face, camera crop, or merely absent detail.
- A compatible portrait or contextual news photo is aligned.
- If evidence only repeats a rumor/headline, is irrelevant, or the visible
  identity cannot be resolved, return unknown.
- Image artifacts belong to another worker; judge semantics only.

Output ONLY:
{{
  "evidence_support": "yes" | "no" | "unclear",
  "status": "aligned" | "mismatch" | "unknown",
  "confidence": 0.0,
  "positive_alternative": "nameable visible alternative or empty",
  "conclusion": "at most 22 words"
}}
"""


REFERENCE_IMAGE_WORKER_PROMPT = """You are a local reference-image comparison
worker. The collage contains one CURRENT dataset image and up to three public
REFERENCE images retrieved using only the caption. You never see labels,
hypotheses, other workers or predictions.

ORIGINAL CAPTION:
{caption}

CURRENT IMAGE-ONLY C_img:
{image_aux}

REFERENCE TITLES:
{reference_titles}

Compare visual provenance, not photographic style.
- mismatch: relevant references agree on a concrete person/object/place/event
  signature, while CURRENT positively shows a different nameable signature.
- match: CURRENT and relevant references share the essential event/subject
  signature; crop, pose, viewpoint and time-adjacent context may differ.
- unusable: references are irrelevant, mutually inconsistent, generic stock,
  or identities cannot be resolved.
- Do not call mismatch only because CURRENT is not an exact duplicate.
- same_event_variant covers pose, crop, lighting, model year, time-adjacent
  context, preparation/aftermath, or another valid photo of the same event.
- A mismatch requires at least TWO relevant references that independently
  agree on the same concrete signature and conflict with CURRENT. One search
  result alone is never sufficient, even if it looks convincing.
- State the CURRENT-versus-REFERENCE difference explicitly.

Output ONLY:
{{
  "reference_quality": "relevant" | "mixed" | "irrelevant",
  "status": "match" | "mismatch" | "unusable",
  "conflict_scope": "different_identity_or_object" | "different_event_or_place" | "same_event_variant" | "uncertain",
  "supporting_references": 0,
  "confidence": 0.0,
  "current_signature": "at most 16 words",
  "reference_signature": "at most 16 words",
  "difference": "at most 22 words"
}}
"""


ORCHESTRATOR_PROMPT = """You are the clean orchestrator of isolated
workers. You do NOT see the caption, image, C_img, E_txt, retrieved evidence or
long reasoning. Workers did not see one another and cannot vote. Select the
single causal world that best explains their compact independent conclusions.

EXPECTED WORLD BOARD:
{world_board}

ISOLATED WORKER BOARD:
{worker_board}

PRE-REGISTERED CONTROLLER CONSTRAINT:
{controller_world}

This constraint is computed only from the compact board by the causal
precedence below; it is not a baseline prediction. Your selected_world MUST be
exactly this value and its fit MUST be the unique maximum. Use the expectation
board to score how the constrained world explains the observations.

Causal precedence:
1. A high-confidence direct contradiction or carefully diagnosed
   suspicious_unsupported result from the retrieval FACT worker, or
   a >=0.90 concrete corrected fact from the INTERNAL-KNOWLEDGE worker supports
   textual. Mere search absence and knowledge uncertainty never support it.
   A high-risk CLAIM worker supports textual only when FACT lacks independent
   confirmation; claim style alone never overrides confirmed evidence.
   A relation mismatch must never create textual.
2. A high-confidence concrete manipulation from the caption-blind
   AUTHENTICITY worker supports visual. Semantic oddity alone must not.
3. cross requires a positive mismatch from RELATION, or a positive mismatch
   from EVIDENCE-ALIGNMENT when FACT independently supports the caption, while
   AUTHENTICITY is authentic/uncertain and FACT is not contradicted.
   A high-confidence mismatch from the public REFERENCE-IMAGE worker is direct
   cross-world evidence when reference quality is relevant.
4. original is the least-falsified world when there is no concrete distortion.
5. When FACT says contradicted and RELATION also says mismatch because the
   image visibly exposes the same false caption attribute, prefer textual:
   the contradiction exists inside the caption independently of image choice.
6. When AUTHENTICITY says manipulated and RELATION also says mismatch because
   the artifact changes visible semantics, prefer visual.
7. "unverified" is absence of textual knowledge, not evidence of falsity.
8. Scores are independent fits, not probabilities. Use the full 0--100 range.

Output ONLY:
{{
  "fits": {{
    "original": 0,
    "textual": 0,
    "visual": 0,
    "cross": 0
  }},
  "selected_world": "original" | "textual" | "visual" | "cross",
  "runner_up": "original" | "textual" | "visual" | "cross",
  "reason": "at most 22 words referencing only worker statuses"
}}
"""


def _text(value: Any, limit: int = 500) -> str:
    return str(value or "").strip()[:limit]


def _obj(raw: Any) -> Dict[str, Any]:
    parsed = infra.try_parse_json_object(raw) if isinstance(raw, str) else raw
    if not isinstance(parsed, dict):
        raise ValueError("not a JSON object")
    return parsed


def _enum(value: Any, allowed: Tuple[str, ...]) -> str:
    item = _text(value, 60).lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "real": "authentic",
        "natural": "authentic",
        "fake": "manipulated",
        "forged": "manipulated",
        "consistent": "match",
        "inconsistent": "mismatch",
        "unknown": "uncertain",
        "unclear": "uncertain",
        "direct_visual": "direct",
        "illustrative": "contextual",
        "illustrative_context": "contextual",
        "non_visual": "nonvisual",
    }
    item = aliases.get(item, item)
    if item not in allowed:
        raise ValueError(f"invalid enum: {value!r}")
    return item


def _confidence(value: Any) -> float:
    return round(max(0.0, min(1.0, infra.as_float(value, 0.5))), 3)


def parse_world_board(raw: Any) -> Dict[str, Any]:
    obj = _obj(raw)
    out = {}
    for world in WORLD_KEYS:
        cell = obj.get(world)
        if not isinstance(cell, dict) or not _text(cell.get("decisive")):
            raise ValueError(f"missing {world} expectation")
        out[world] = {"decisive": _text(cell["decisive"], 180)}
    return out


def parse_fact(raw: Any) -> Dict[str, Any]:
    obj = _obj(raw)
    claim_kind = _enum(
        obj.get("claim_kind"),
        (
            "generic_visual",
            "verifiable_report",
            "subjective_rumor",
            "extraordinary",
        ),
    )
    evidence_mode = _enum(
        obj.get("evidence_mode"),
        (
            "independent_confirmation",
            "headline_repetition",
            "direct_conflict",
            "irrelevant",
        ),
    )
    status = _enum(
        obj.get("status"),
        (
            "supported",
            "contradicted",
            "suspicious_unsupported",
            "unverified",
        ),
    )
    confidence = _confidence(obj.get("confidence"))
    if status == "suspicious_unsupported":
        contract_complete = (
            claim_kind in ("subjective_rumor", "extraordinary")
            and evidence_mode in ("headline_repetition", "irrelevant")
        )
        if contract_complete:
            confidence = max(confidence, 0.95)
        else:
            status = "unverified"
            confidence = 0.0
    return {
        "claim_kind": claim_kind,
        "evidence_mode": evidence_mode,
        "status": status,
        "confidence": confidence,
        "conclusion": _text(obj.get("conclusion"), 240),
    }


def parse_knowledge(raw: Any) -> Dict[str, Any]:
    obj = _obj(raw)
    status = _enum(
        obj.get("status"),
        ("supported", "contradicted", "unverified"),
    )
    corrected = _text(obj.get("corrected_fact"), 240)
    confidence = _confidence(obj.get("confidence"))
    if status == "contradicted" and not corrected:
        raise ValueError("knowledge contradiction lacks corrected_fact")
    if status == "contradicted" and confidence < 0.90:
        status = "unverified"
        confidence = 0.0
        corrected = ""
    return {
        "status": status,
        "confidence": confidence,
        "corrected_fact": corrected,
        "conclusion": _text(obj.get("conclusion"), 240),
    }


def parse_claim_risk(raw: Any) -> Dict[str, Any]:
    obj = _obj(raw)
    return {
        "risk": _enum(
            obj.get("risk"),
            ("ordinary", "reportable", "rumor_like", "extraordinary"),
        ),
        "confidence": _confidence(obj.get("confidence")),
        "trigger": _text(obj.get("trigger"), 180),
    }


def parse_authenticity(raw: Any) -> Dict[str, Any]:
    obj = _obj(raw)
    return {
        "status": _enum(
            obj.get("status"),
            ("authentic", "manipulated", "uncertain"),
        ),
        "confidence": _confidence(obj.get("confidence")),
        "cue": _text(obj.get("cue"), 240),
    }


def parse_relation(raw: Any) -> Dict[str, Any]:
    obj = _obj(raw)
    status = _enum(obj.get("status"), ("match", "mismatch", "uncertain"))
    confidence = _confidence(obj.get("confidence"))
    visuality = _enum(
        obj.get("visuality"),
        ("direct", "contextual", "nonvisual"),
    )
    positive_conflict = obj.get("positive_conflict") is True
    if status == "mismatch" and (
        visuality != "direct" or not positive_conflict
    ):
        status = "uncertain"
        confidence = 0.0
    return {
        "status": status,
        "confidence": confidence,
        "visuality": visuality,
        "positive_conflict": positive_conflict,
        "actual": _text(obj.get("actual"), 180),
        "required": _text(obj.get("required"), 180),
        "conclusion": _text(obj.get("conclusion"), 240),
    }


def parse_evidence_alignment(raw: Any) -> Dict[str, Any]:
    obj = _obj(raw)
    evidence_support_raw = (
        _text(obj.get("evidence_support"), 60)
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )
    evidence_support_aliases = {
        "supported": "yes",
        "confirmed": "yes",
        "independent_confirmation": "yes",
        "unsupported": "no",
        "not_supported": "no",
        "irrelevant": "no",
        "uncertain": "unclear",
        "unknown": "unclear",
    }
    evidence_support = evidence_support_aliases.get(
        evidence_support_raw,
        evidence_support_raw,
    )
    if evidence_support not in ("yes", "no", "unclear"):
        raise ValueError(f"invalid evidence support: {evidence_support_raw!r}")
    status_raw = (
        _text(obj.get("status"), 60)
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )
    status_aliases = {
        "match": "aligned",
        "consistent": "aligned",
        "compatible": "aligned",
        "different": "mismatch",
        "inconsistent": "mismatch",
        "conflict": "mismatch",
        "uncertain": "unknown",
        "unclear": "unknown",
    }
    status = status_aliases.get(status_raw, status_raw)
    if status not in ("aligned", "mismatch", "unknown"):
        raise ValueError(f"invalid evidence alignment status: {status_raw!r}")
    confidence = _confidence(obj.get("confidence"))
    positive_alternative = _text(obj.get("positive_alternative"), 200)
    if (
        status == "mismatch"
        and (
            evidence_support != "yes"
            or not positive_alternative
            or confidence < 0.90
        )
    ):
        status = "unknown"
        confidence = 0.0
        positive_alternative = ""
    return {
        "evidence_support": evidence_support,
        "status": status,
        "confidence": confidence,
        "positive_alternative": positive_alternative,
        "conclusion": _text(obj.get("conclusion"), 240),
    }


def parse_reference_image(raw: Any) -> Dict[str, Any]:
    obj = _obj(raw)
    quality = _enum(
        obj.get("reference_quality"),
        ("relevant", "mixed", "irrelevant"),
    )
    status = _enum(obj.get("status"), ("match", "mismatch", "unusable"))
    conflict_scope = _enum(
        obj.get("conflict_scope"),
        (
            "different_identity_or_object",
            "different_event_or_place",
            "same_event_variant",
            "uncertain",
        ),
    )
    confidence = _confidence(obj.get("confidence"))
    supporting_references = int(
        max(0, min(3, infra.as_float(obj.get("supporting_references"), 0)))
    )
    current_signature = _text(obj.get("current_signature"), 180)
    reference_signature = _text(obj.get("reference_signature"), 180)
    difference = _text(obj.get("difference"), 240)
    if (
        status == "mismatch"
        and (
            quality != "relevant"
            or confidence < 0.90
            or supporting_references < 2
            or conflict_scope
            not in ("different_identity_or_object", "different_event_or_place")
            or not current_signature
            or not reference_signature
            or not difference
        )
    ):
        status = "unusable"
        confidence = 0.0
    return {
        "reference_quality": quality,
        "status": status,
        "conflict_scope": conflict_scope,
        "supporting_references": supporting_references,
        "confidence": confidence,
        "current_signature": current_signature,
        "reference_signature": reference_signature,
        "difference": difference,
    }


def causal_selected_world(worker_board: Dict[str, Any]) -> str:
    """Return the world entailed by the pre-registered causal state machine.

    This is an orchestrator contract, not a label correction: it consumes only
    the three isolated worker statuses and never receives a prior prediction or
    ground truth.  The precedence follows causal localization.  A contradiction
    detectable without the image is textual; otherwise a manipulation
    detectable without the caption is visual; otherwise a positive relation
    mismatch is cross; otherwise the sample is least-falsified original.
    """
    fact = worker_board["fact"]
    knowledge = worker_board["knowledge"]
    claim_risk = worker_board["claim_risk"]
    authenticity = worker_board["authenticity"]
    relation = worker_board["relation"]
    evidence_alignment = worker_board["evidence_alignment"]
    reference_image = worker_board["reference_image"]
    if fact["status"] == "contradicted" and fact["confidence"] >= 0.80:
        return "textual"
    if (
        fact["status"] == "suspicious_unsupported"
        and fact["confidence"] >= 0.90
        and fact["claim_kind"] in ("subjective_rumor", "extraordinary")
        and fact["evidence_mode"] in ("headline_repetition", "irrelevant")
        and claim_risk["risk"] in ("rumor_like", "extraordinary")
        and claim_risk["confidence"] >= 0.90
    ):
        return "textual"
    if (
        claim_risk["risk"] in ("rumor_like", "extraordinary")
        and claim_risk["confidence"] >= 0.90
        and (
            fact["claim_kind"] in ("subjective_rumor", "extraordinary")
            or (
                claim_risk["risk"] == "rumor_like"
                and fact["evidence_mode"] == "headline_repetition"
            )
        )
        and not (
            fact["status"] == "supported"
            and fact["evidence_mode"] == "independent_confirmation"
            and fact["confidence"] >= 0.90
        )
    ):
        return "textual"
    if (
        knowledge["status"] == "contradicted"
        and knowledge["confidence"] >= 0.90
        and bool(knowledge.get("corrected_fact"))
        and fact["status"] != "supported"
    ):
        return "textual"
    if (
        authenticity["status"] == "manipulated"
        and authenticity["confidence"] >= 0.80
    ):
        return "visual"
    if relation["status"] == "mismatch" and relation["confidence"] >= 0.80:
        return "cross"
    if (
        evidence_alignment["status"] == "mismatch"
        and evidence_alignment["confidence"] >= 0.90
        and fact["status"] == "supported"
        and fact["evidence_mode"] == "independent_confirmation"
        and fact["confidence"] >= 0.90
    ):
        return "cross"
    if (
        reference_image["status"] == "mismatch"
        and reference_image["reference_quality"] == "relevant"
        and reference_image["confidence"] >= 0.90
    ):
        return "cross"
    return "original"


def parse_orchestration(
    raw: Any,
    worker_board: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    obj = _obj(raw)
    fits_obj = obj.get("fits")
    if not isinstance(fits_obj, dict):
        raise ValueError("missing fits")
    fits = {}
    for world in WORLD_KEYS:
        score = infra.as_float(fits_obj.get(world), -1)
        if not 0 <= score <= 100:
            raise ValueError(f"invalid fit for {world}")
        fits[world] = round(float(score), 2)
    ordered = sorted(WORLD_KEYS, key=lambda key: fits[key], reverse=True)
    selected = _enum(obj.get("selected_world"), WORLD_KEYS)
    if selected != ordered[0]:
        raise ValueError("selected_world is not fit argmax")
    if worker_board is not None:
        causal_selected = causal_selected_world(worker_board)
        if selected != causal_selected:
            raise ValueError(
                "selected_world violates isolated-worker causal precedence"
            )
    runner_up = ordered[1]
    return {
        "fits": fits,
        "selected_world": selected,
        "runner_up": runner_up,
        "margin": round(fits[selected] - fits[runner_up], 2),
        "reason": _text(obj.get("reason"), 260),
    }


async def _text_worker(
    client,
    sem,
    model,
    prompt: str,
    parser,
    max_tokens: int,
    api_pbar=None,
) -> Dict[str, Any]:
    def valid(raw):
        try:
            parser(raw)
            return True
        except Exception:
            return False

    raw = await infra.text_call_with_retry(
        client=client,
        sem=sem,
        model=model,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=0.0,
        validate=valid,
        max_retries=2,
        retry_temperature=0.2,
        api_pbar=api_pbar,
    )
    return parser(raw)


async def _vision_worker(
    client,
    sem,
    model,
    img_url,
    prompt: str,
    parser,
    max_tokens: int,
    api_pbar=None,
) -> Dict[str, Any]:
    def valid(raw):
        try:
            parser(raw)
            return True
        except Exception:
            return False

    raw = await infra.agent_vlm_call_with_retry(
        client=client,
        sem=sem,
        model=model,
        img_url=img_url,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=0.0,
        validate=valid,
        max_retries=2,
        retry_temperature=0.2,
        api_pbar=api_pbar,
    )
    return parser(raw)


def fallback_world_board() -> Dict[str, Any]:
    return {
        "original": {"decisive": "No independent worker finds a concrete distortion."},
        "textual": {"decisive": "Text evidence directly contradicts a material caption assertion."},
        "visual": {"decisive": "Pixels contain a localized concrete authenticity artifact."},
        "cross": {"decisive": "Authentic image positively shows different required visible content."},
    }


def fallback_fact() -> Dict[str, Any]:
    return {
        "claim_kind": "generic_visual",
        "evidence_mode": "irrelevant",
        "status": "unverified",
        "confidence": 0.0,
        "conclusion": "Factual worker unavailable.",
    }


def fallback_knowledge() -> Dict[str, Any]:
    return {
        "status": "unverified",
        "confidence": 0.0,
        "corrected_fact": "",
        "conclusion": "Internal-knowledge worker unavailable.",
    }


def fallback_claim_risk() -> Dict[str, Any]:
    return {
        "risk": "reportable",
        "confidence": 0.0,
        "trigger": "Claim-risk worker unavailable.",
    }


def fallback_authenticity() -> Dict[str, Any]:
    return {
        "status": "uncertain",
        "confidence": 0.0,
        "cue": "Authenticity worker unavailable.",
    }


def fallback_relation() -> Dict[str, Any]:
    return {
        "status": "uncertain",
        "confidence": 0.0,
        "visuality": "contextual",
        "positive_conflict": False,
        "actual": "",
        "required": "",
        "conclusion": "Relation worker unavailable.",
    }


def fallback_evidence_alignment() -> Dict[str, Any]:
    return {
        "evidence_support": "unclear",
        "status": "unknown",
        "confidence": 0.0,
        "positive_alternative": "",
        "conclusion": "Evidence-alignment worker unavailable.",
    }


def fallback_reference_image() -> Dict[str, Any]:
    return {
        "reference_quality": "irrelevant",
        "status": "unusable",
        "conflict_scope": "uncertain",
        "supporting_references": 0,
        "confidence": 0.0,
        "current_signature": "",
        "reference_signature": "",
        "difference": "Reference-image worker unavailable.",
    }


def aggregate_reference_images(
    boards: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Require agreement across isolated public-reference groups.

    Each worker sees CURRENT plus a disjoint set of public references. A
    reference-only cross signal is admitted only when both groups independently
    report the same kind of concrete conflict. This is evidence corroboration,
    not voting over final labels: the workers never see worlds or predictions.
    """
    valid = [board for board in boards if isinstance(board, dict)]
    mismatches = [
        board
        for board in valid
        if board.get("status") == "mismatch"
        and board.get("reference_quality") == "relevant"
        and float(board.get("confidence", 0.0)) >= 0.90
    ]
    matches = [board for board in valid if board.get("status") == "match"]
    if len(mismatches) >= 2:
        scopes = {str(board.get("conflict_scope")) for board in mismatches}
        scope = scopes.pop() if len(scopes) == 1 else "uncertain"
        if scope in ("different_identity_or_object", "different_event_or_place"):
            return {
                **mismatches[0],
                "confidence": min(
                    float(board.get("confidence", 0.0))
                    for board in mismatches
                ),
                "group_agreement": len(mismatches),
                "group_count": len(valid),
                "difference": (
                    "Independent reference groups agree: "
                    + str(mismatches[0].get("difference", ""))
                )[:240],
            }
    if matches:
        return {
            **matches[0],
            "group_agreement": len(matches),
            "group_count": len(valid),
        }
    return {
        **fallback_reference_image(),
        "group_agreement": 0,
        "group_count": len(valid),
        "difference": "Independent reference groups did not corroborate a conflict.",
    }


def deterministic_orchestration(worker_board: Dict[str, Any]) -> Dict[str, Any]:
    """Schema-recovery argmax using the same causal prototypes, never labels."""
    fact = worker_board["fact"]
    knowledge = worker_board["knowledge"]
    visual = worker_board["authenticity"]
    relation = worker_board["relation"]
    fc = fact["confidence"]
    vc = visual["confidence"]
    rc = relation["confidence"]
    selected = causal_selected_world(worker_board)
    signal_confidence = {
        "original": max(
            0.55,
            (1.0 - fc if fact["status"] == "contradicted" else 0.70),
            (1.0 - vc if visual["status"] == "manipulated" else 0.70),
            (1.0 - rc if relation["status"] == "mismatch" else 0.70),
        ),
        "textual": fc,
        "visual": vc,
        "cross": rc,
    }[selected]
    scores = {world: 12.0 for world in WORLD_KEYS}
    scores[selected] = round(72.0 + 24.0 * signal_confidence, 2)
    # Preserve useful counterfactual pressure without allowing a second source
    # to overturn the causal localization selected above.
    if fact["status"] == "contradicted" and selected != "textual":
        scores["textual"] = 42.0
    if knowledge["status"] == "contradicted" and selected != "textual":
        scores["textual"] = max(scores["textual"], 42.0)
    if visual["status"] == "manipulated" and selected != "visual":
        scores["visual"] = 42.0
    if relation["status"] == "mismatch" and selected != "cross":
        scores["cross"] = 42.0
    ordered = sorted(WORLD_KEYS, key=lambda key: scores[key], reverse=True)
    return {
        "fits": scores,
        "selected_world": selected,
        "runner_up": ordered[1],
        "margin": round(scores[selected] - scores[ordered[1]], 2),
        "reason": "Recovered by fixed causal prototypes after orchestrator schema failure.",
        "schema_recovered": True,
    }


async def run_isolated_orchestrator_pipeline(
    client,
    sem,
    model,
    img_url,
    caption,
    args,
    retriever=None,
    forensics_img_url=None,
    wiki_retriever=None,
    api_pbar=None,
    img_path=None,
    probe_tmp_dir=None,
):
    if retriever is None:
        raise RuntimeError("isolated orchestration requires retrieval")
    recovery_events: List[Dict[str, str]] = []

    first_names = ["search", "image_aux", "text_aux"]
    first_coros = [
        retriever.search(caption),
        infra.run_image_auxiliary(client, sem, model, img_url, api_pbar),
        infra.run_text_auxiliary(client, sem, model, caption, api_pbar),
    ]
    if args.live_search:
        first_names.append("live_search")
        first_coros.append(run_live_search_worker(caption, args))
    if args.online_serper:
        first_names.append("online_serper")
        first_coros.append(run_online_serper_worker(caption, args))
    if args.reference_images:
        first_names.append("reference_search")
        first_coros.append(run_reference_image_search_worker(caption, args))
    if args.wiki_search and wiki_retriever is not None:
        first_names.append("wiki_entity")
        first_coros.append(
            infra.run_entity_extractor(client, sem, model, img_url, caption, api_pbar)
        )
    gathered = await asyncio.gather(*first_coros, return_exceptions=True)
    first = dict(zip(first_names, gathered))
    if isinstance(first["search"], Exception):
        raise first["search"]

    image_aux = first["image_aux"]
    if isinstance(image_aux, Exception) or not isinstance(image_aux, dict):
        image_aux = infra.unavailable_auxiliary("image_grounded_caption", image_aux)
        recovery_events.append({"component": "C_img", "status": "unavailable"})
    text_aux = first["text_aux"]
    if isinstance(text_aux, Exception) or not isinstance(text_aux, dict):
        text_aux = infra.unavailable_auxiliary("text_expected_visual", text_aux)
        recovery_events.append({"component": "E_txt", "status": "unavailable"})

    evidence = retriever.format_evidence(first["search"])
    live_search = first.get(
        "live_search",
        {
            "query": caption,
            "results": [],
            "cache_hit": False,
            "external_fields_sent": [],
        },
    )
    if isinstance(live_search, Exception):
        live_search = {
            "query": caption,
            "results": [],
            "cache_hit": False,
            "error": f"{type(live_search).__name__}: {live_search}"[:300],
            "external_fields_sent": ["caption_text"],
        }
        recovery_events.append(
            {"component": "live_search", "status": "unavailable"}
        )
    if args.live_search:
        evidence += "\n\n" + format_live_search(live_search)
    online_serper = first.get(
        "online_serper",
        {
            "query": caption,
            "results": {},
            "formatted": "",
            "cache_hit": False,
            "result_count": 0,
            "external_fields_sent": [],
            "error": "",
        },
    )
    if isinstance(online_serper, Exception):
        online_serper = {
            "query": caption,
            "results": {},
            "formatted": "",
            "cache_hit": False,
            "result_count": 0,
            "external_fields_sent": ["caption_text"],
            "error": f"{type(online_serper).__name__}: {online_serper}"[:300],
        }
        recovery_events.append(
            {"component": "online_serper", "status": "unavailable"}
        )
    if args.online_serper and online_serper.get("formatted"):
        evidence += "\n\n" + str(online_serper["formatted"])
    reference_search = first.get(
        "reference_search",
        {
            "query": caption,
            "images": [],
            "cache_hit": False,
            "external_fields_sent": [],
            "error": "",
        },
    )
    if isinstance(reference_search, Exception):
        reference_search = {
            "query": caption,
            "images": [],
            "cache_hit": False,
            "external_fields_sent": ["caption_text"],
            "error": (
                f"{type(reference_search).__name__}: {reference_search}"
            )[:300],
        }
        recovery_events.append(
            {"component": "reference_search", "status": "unavailable"}
        )
    wiki_entity = first.get("wiki_entity", "")
    if isinstance(wiki_entity, Exception):
        wiki_entity = ""
    wiki_cache_hit = False
    if wiki_entity and args.wiki_search and wiki_retriever is not None:
        try:
            wiki_result = await wiki_retriever.search(wiki_entity)
            wiki_block = wiki_retriever.format_evidence(wiki_result)
            if wiki_block:
                evidence += "\n\n" + wiki_block
            wiki_cache_hit = bool(wiki_result)
        except Exception:
            recovery_events.append({"component": "wiki", "status": "unavailable"})

    compact_e = infra.safe_json(text_aux, max_chars=1800)
    compact_c = infra.safe_json(image_aux, max_chars=1800)
    reference_collage_paths: List[str] = []
    reference_items: List[Dict[str, str]] = []
    if args.reference_images and img_path:
        try:
            reference_collage_paths, reference_items = (
                await build_reference_collages(
                    img_path,
                    reference_search,
                    args,
                )
            )
        except Exception:
            recovery_events.append(
                {"component": "reference_collage", "status": "unavailable"}
            )
    reference_img_urls = [
        infra.image_to_base64_url(path) for path in reference_collage_paths
    ]
    prompts = {
        "world": WORLD_SIMULATOR_PROMPT.format(
            caption=caption,
            text_aux=compact_e,
        ),
        "fact": FACT_WORKER_PROMPT.format(
            caption=caption,
            text_aux=compact_e,
            evidence=evidence[:5000],
        ),
        "knowledge": KNOWLEDGE_WORKER_PROMPT.format(
            caption=caption,
            text_aux=compact_e,
        ),
        "claim_risk": CLAIM_RISK_WORKER_PROMPT.format(
            caption=caption,
            text_aux=compact_e,
        ),
        "authenticity": AUTHENTICITY_WORKER_PROMPT.format(image_aux=compact_c),
        "relation": RELATION_WORKER_PROMPT.format(
            caption=caption,
            image_aux=compact_c,
            text_aux=compact_e,
        ),
        "evidence_alignment": EVIDENCE_ALIGNMENT_WORKER_PROMPT.format(
            caption=caption,
            image_aux=compact_c,
            evidence=evidence[:5000],
        ),
    }
    reference_tasks = []
    for group_index, reference_img_url in enumerate(reference_img_urls):
        start = group_index * 3
        group = reference_items[start : start + 3]
        reference_titles = "\n".join(
            f"R{start + index}. {item.get('title', '')} "
            f"({item.get('source', '')})"
            for index, item in enumerate(group, 1)
        )
        reference_prompt = REFERENCE_IMAGE_WORKER_PROMPT.format(
            caption=caption,
            image_aux=compact_c,
            reference_titles=reference_titles[:1600]
            or "(no usable public reference image)",
        )
        reference_tasks.append(
            _vision_worker(
                client,
                sem,
                model,
                reference_img_url,
                reference_prompt,
                parse_reference_image,
                340,
                api_pbar,
            )
        )
    tasks = [
        _text_worker(
            client, sem, model, prompts["world"], parse_world_board, 420, api_pbar
        ),
        _text_worker(client, sem, model, prompts["fact"], parse_fact, 280, api_pbar),
        _text_worker(
            client,
            sem,
            model,
            prompts["knowledge"],
            parse_knowledge,
            320,
            api_pbar,
        ),
        _text_worker(
            client,
            sem,
            model,
            prompts["claim_risk"],
            parse_claim_risk,
            220,
            api_pbar,
        ),
        _vision_worker(
            client,
            sem,
            model,
            forensics_img_url or img_url,
            prompts["authenticity"],
            parse_authenticity,
            260,
            api_pbar,
        ),
        _vision_worker(
            client,
            sem,
            model,
            img_url,
            prompts["relation"],
            parse_relation,
            340,
            api_pbar,
        ),
        _vision_worker(
            client,
            sem,
            model,
            img_url,
            prompts["evidence_alignment"],
            parse_evidence_alignment,
            320,
            api_pbar,
        ),
        *reference_tasks,
    ]
    task_values = await asyncio.gather(*tasks, return_exceptions=True)
    (
        world_board,
        fact,
        knowledge,
        claim_risk,
        authenticity,
        relation,
        evidence_alignment,
        *reference_boards,
    ) = task_values
    clean_reference_boards: List[Dict[str, Any]] = []
    for board in reference_boards:
        if isinstance(board, Exception) or not isinstance(board, dict):
            recovery_events.append(
                {"component": "reference_image_group", "status": "recovered"}
            )
            clean_reference_boards.append(fallback_reference_image())
        else:
            clean_reference_boards.append(board)
    reference_image = aggregate_reference_images(clean_reference_boards)
    fallbacks = {
        "world": fallback_world_board,
        "fact": fallback_fact,
        "knowledge": fallback_knowledge,
        "claim_risk": fallback_claim_risk,
        "authenticity": fallback_authenticity,
        "relation": fallback_relation,
        "evidence_alignment": fallback_evidence_alignment,
        "reference_image": fallback_reference_image,
    }
    values = {
        "world": world_board,
        "fact": fact,
        "knowledge": knowledge,
        "claim_risk": claim_risk,
        "authenticity": authenticity,
        "relation": relation,
        "evidence_alignment": evidence_alignment,
        "reference_image": reference_image,
    }
    for name, value in list(values.items()):
        if isinstance(value, Exception) or not isinstance(value, dict):
            values[name] = fallbacks[name]()
            recovery_events.append({"component": name, "status": "recovered"})
    world_board = values["world"]
    worker_board = {
        "fact": values["fact"],
        "knowledge": values["knowledge"],
        "claim_risk": values["claim_risk"],
        "authenticity": values["authenticity"],
        "relation": values["relation"],
        "evidence_alignment": values["evidence_alignment"],
        "reference_image": values["reference_image"],
    }

    controller_world = causal_selected_world(worker_board)
    orchestrator_prompt = ORCHESTRATOR_PROMPT.format(
        world_board=infra.safe_json(world_board, max_chars=1100),
        worker_board=infra.safe_json(worker_board, max_chars=4200),
        controller_world=controller_world,
    )
    def parse_causal_orchestration(raw):
        return parse_orchestration(raw, worker_board=worker_board)

    try:
        decision = await _text_worker(
            client,
            sem,
            model,
            orchestrator_prompt,
            parse_causal_orchestration,
            380,
            api_pbar,
        )
    except Exception:
        decision = deterministic_orchestration(worker_board)
        recovery_events.append(
            {"component": "orchestrator", "status": "causal_prototype_recovery"}
        )

    final_label = WORLD_TO_LABEL[decision["selected_world"]]
    confidence = decision["fits"][decision["selected_world"]] / 100.0
    compact_state = {
        "expected_world_board": world_board,
        "isolated_worker_board": worker_board,
        "orchestrator": decision,
        "context_contracts": {
            "world": ["caption", "E_txt"],
            "fact": ["caption", "E_txt", "retrieved_text"],
            "knowledge": ["caption", "E_txt", "model_internal_knowledge"],
            "claim_risk": ["caption", "E_txt"],
            "authenticity": ["raw_image", "C_img"],
            "relation": ["caption", "raw_image", "E_txt", "C_img"],
            "evidence_alignment": [
                "caption",
                "raw_image",
                "C_img",
                "retrieved_text",
            ],
            "reference_image": [
                "caption",
                "current_image",
                "disjoint_public_reference_image_groups",
                "reference_titles",
            ],
            "orchestrator": ["expected_world_board", "isolated_worker_board"],
        },
    }
    return {
        "initial_assessment": compact_state,
        "auxiliary_texts": {
            "image_grounded": image_aux,
            "text_grounded": text_aux,
        },
        "verifier_result": compact_state,
        "evidence_scores": {
            "source": "isolated_orchestrator_world_fit",
            "world_fit_scores": decision["fits"],
        },
        "pipeline_state": {
            "architecture": "isolated_orchestrator_worker_world_model",
            "label_producing_paths": 1,
            "baseline_prediction_anchor": False,
            "neutral_assessment_called": False,
            "preliminary_classifier_exists": False,
            "posthoc_selector_exists": False,
            "workers_see_each_other": False,
            "orchestrator_sees_raw_evidence": False,
            "ground_truth_read": False,
            "live_search": {
                "enabled": bool(args.live_search),
                "provider": "duckduckgo_html",
                "cache_hit": bool(live_search.get("cache_hit", False)),
                "result_count": len(live_search.get("results") or []),
                "external_fields_sent": list(
                    live_search.get("external_fields_sent") or []
                ),
                "error": str(live_search.get("error", ""))[:300],
            },
            "online_serper": {
                "enabled": bool(args.online_serper),
                "provider": "serper_google_search",
                "cache_hit": bool(online_serper.get("cache_hit", False)),
                "result_count": int(online_serper.get("result_count", 0)),
                "external_fields_sent": list(
                    online_serper.get("external_fields_sent") or []
                ),
                "error": str(online_serper.get("error", ""))[:300],
            },
            "reference_image_search": {
                "enabled": bool(args.reference_images),
                "provider": str(
                    reference_search.get("provider")
                    or "serper_public_images"
                ),
                "cache_hit": bool(reference_search.get("cache_hit", False)),
                "result_count": len(reference_search.get("images") or []),
                "usable_count": len(reference_items),
                "isolated_group_count": len(reference_collage_paths),
                "current_image_uploaded": False,
                "external_fields_sent": list(
                    reference_search.get("external_fields_sent") or []
                ),
                "error": str(reference_search.get("error", ""))[:300],
            },
            **compact_state,
            "schema_recovery": {
                "activated": bool(recovery_events),
                "events": recovery_events,
            },
        },
        "final_decision": {
            "architecture": "single_isolated_orchestrator_argmax",
            **decision,
        },
        "veracity_final": {
            "veracity": "real" if final_label == LABEL_ORIGINAL else "fake",
            "confidence": round(confidence, 4),
            "reason": decision["reason"],
        },
        "attribution": (
            None
            if final_label == LABEL_ORIGINAL
            else {
                "verdict": final_label,
                "confidence": round(confidence, 4),
                "reason": decision["reason"],
            }
        ),
        "pred_initial": final_label,
        "pred_final": final_label,
        "abstention": None,
        "evidence_block": evidence,
        "search_query": caption,
        "wiki_entity": wiki_entity,
        "wiki_cache_hit": wiki_cache_hit,
        "text_verify_flip": None,
    }


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Isolated worker/orchestrator hypothesis-world model"
    )
    parser.add_argument("--vals", nargs="+", required=True)
    parser.add_argument("--img_base_dir", required=True)
    parser.add_argument(
        "--output_file",
        default="./output_isolated_orchestrator/results",
    )
    parser.add_argument("--vllm_url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--vllm_model_name", default="auto")
    parser.add_argument(
        "--api_key",
        default=os.environ.get("LOCAL_VLLM_API_KEY", "EMPTY"),
    )
    parser.add_argument("--api_timeout", type=float, default=300.0)
    parser.add_argument("--tmp_base_dir", default="/tmp/MM")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--sample_concurrency", type=int, default=32)
    parser.add_argument("--agent_img_size", type=int, default=384)
    parser.add_argument("--max_img_size", type=int, default=512)
    parser.add_argument("--no_resize", action="store_true")
    parser.add_argument("--search_top_k", type=int, default=5)
    parser.add_argument("--search_concurrency", type=int, default=8)
    parser.add_argument("--serper_cache", default="/tmp/MM/serper_cache.jsonl")
    parser.add_argument(
        "--live_search",
        action="store_true",
        help="Send caption text only to DuckDuckGo HTML for read-only retrieval.",
    )
    parser.add_argument(
        "--live_search_cache",
        default="/tmp/MM/ddg_live_search_cache.jsonl",
    )
    parser.add_argument("--live_search_concurrency", type=int, default=4)
    parser.add_argument("--live_search_timeout", type=float, default=25.0)
    parser.add_argument("--live_search_top_k", type=int, default=5)
    parser.add_argument(
        "--online_serper",
        action="store_true",
        help="Send caption text only to the authorized Serper search endpoint.",
    )
    parser.add_argument(
        "--online_serper_cache",
        default="/tmp/MM/serper_authorized_cache.jsonl",
    )
    parser.add_argument("--online_serper_concurrency", type=int, default=4)
    parser.add_argument("--online_serper_timeout", type=float, default=30.0)
    parser.add_argument(
        "--reference_images",
        action="store_true",
        help="Retrieve caption-only public reference images; never upload current image.",
    )
    parser.add_argument(
        "--reference_image_cache",
        default="/tmp/MM/serper_reference_images.jsonl",
    )
    parser.add_argument(
        "--reference_image_dir",
        default="/tmp/MM/reference_image_cache",
    )
    parser.add_argument("--reference_image_top_k", type=int, default=3)
    parser.add_argument("--reference_image_concurrency", type=int, default=4)
    parser.add_argument("--reference_download_timeout", type=float, default=20.0)
    parser.add_argument("--wiki_cache", default="/tmp/MM/wiki_cache.jsonl")
    parser.add_argument("--wiki_concurrency", type=int, default=8)
    parser.add_argument("--wiki_sentences", type=int, default=5)
    parser.add_argument("--no_wiki", action="store_true")
    parser.add_argument("--no_save_trace", action="store_true")
    parser.add_argument("--force_rerun", action="store_true")
    parser.add_argument("--no_shuffle", action="store_true")
    parser.add_argument("--shuffle_seed", type=int, default=42)
    parser.add_argument("--task_start_index", type=int, default=0)
    parser.add_argument("--task_end_index", type=int, default=-1)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--recovery_passes", type=int, default=2)
    return parser


def complete_infra_args(args) -> None:
    args.wiki_search = not args.no_wiki
    args.auxiliary_texts = True
    args.text_verify = True
    args.text_verify_tau = 0.6
    args.search_prior = False
    args.visual_forensics = True
    args.forensics_img_size = 768
    args.coupling_evidence = False
    args.lambda_coupling = 1.0
    args.decouple = False
    args.abstention = False
    args.abstain_tau = 0.6
    args.abstain_mode = "flag"
    args.probe_entity = False
    # The inherited runner estimates progress from legacy feature switches.
    # Our seven workers add two calls beyond that legacy estimate; this flag is
    # consumed only by the estimate because this file replaces the full
    # pipeline entry point.
    args.probe_visual = True
    args.probe_paraphrase = bool(args.reference_images)
    args.probe_paraphrase_k = 0
    args.probe_no_adjust = True


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _failed(record: Dict[str, Any]) -> bool:
    return bool(
        record.get("parse_failed") or record.get("pred_final") not in CLASS_LABELS
    )


def recover_failed(args, data, records, lp):
    by_idx = {int(record["idx"]): record for record in records}
    for recovery_pass in range(1, max(0, args.recovery_passes) + 1):
        failed_indices = sorted(
            idx for idx, record in by_idx.items() if _failed(record)
        )
        if not failed_indices:
            break
        lp(f"[recovery] pass={recovery_pass} rerunning={len(failed_indices)}")
        regenerated = asyncio.run(
            infra.run_dataset_pipeline(args, [data[idx] for idx in failed_indices])
        )
        for record in regenerated:
            original_idx = failed_indices[int(record["idx"])]
            record["idx"] = original_idx
            by_idx[original_idx] = record
    return [by_idx[idx] for idx in sorted(by_idx)]


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(type(value).__name__)


def main() -> None:
    args = make_parser().parse_args()
    complete_infra_args(args)
    os.makedirs(args.tmp_base_dir, exist_ok=True)
    if os.path.dirname(args.output_file):
        os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    infra.run_neutral_evidence_pipeline = run_isolated_orchestrator_pipeline

    for val_json in args.vals:
        prefix = infra.output_prefix_for_dataset(
            args.output_file,
            val_json,
            len(args.vals),
        )
        if os.path.dirname(prefix):
            os.makedirs(os.path.dirname(prefix), exist_ok=True)
        log_path = prefix + "_log.txt"

        def lp(*items):
            print(*items)
            with open(log_path, "a", encoding="utf-8") as handle:
                print(*items, file=handle)

        data = infra.load_val_json(val_json)
        if not args.no_shuffle:
            random.seed(args.shuffle_seed)
            random.shuffle(data)
        start = max(0, args.task_start_index)
        end = (
            len(data) - 1
            if args.task_end_index < 0
            else min(len(data) - 1, args.task_end_index)
        )
        data = data[start : end + 1]
        if args.max_samples > 0:
            data = data[: args.max_samples]

        lp("")
        lp("#" * 72)
        lp(f"[{datetime.datetime.now()}] Dataset={val_json} Total={len(data)}")
        lp(
            "Isolated workers: world | fact | knowledge | claim-risk | "
            "authenticity | relation | evidence-alignment"
        )
        lp("Orchestrator sees compact boards only; label paths=1; baseline=NONE")
        lp("#" * 72)

        cache_path = prefix + "_records.jsonl"
        if os.path.exists(cache_path) and not args.force_rerun:
            records = _load_jsonl(cache_path)
            lp(f"[cache] loaded {len(records)}")
        else:
            records = asyncio.run(infra.run_dataset_pipeline(args, data))
        if len(records) != len(data):
            raise ValueError(f"records/data mismatch {len(records)} != {len(data)}")
        records = recover_failed(args, data, records, lp)
        with open(cache_path, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        valid, failed = infra._split_records(records)
        metrics = infra.compute_full_metrics(
            valid,
            "FINAL ISOLATED ORCHESTRATOR",
            "pred_final",
            lp,
        )
        infra.print_failed_stats(failed, len(records), lp)
        result = {
            "dataset": val_json,
            "total": len(data),
            "timestamp": str(datetime.datetime.now()),
            "pipeline": "isolated_orchestrator_worker_world_model",
            "method_invariants": {
                "label_producing_paths": 1,
                "baseline_prediction_consumed": False,
                "neutral_assessment_called": False,
                "workers_see_each_other": False,
                "orchestrator_sees_raw_evidence": False,
                "ground_truth_used_during_decision": False,
            },
            "n_valid": len(valid),
            "n_parse_failed": len(failed),
            "labels": CLASS_LABELS,
            "final": metrics,
            "args": vars(args),
        }
        with open(prefix + "_results.json", "w", encoding="utf-8") as handle:
            json.dump(
                result,
                handle,
                ensure_ascii=False,
                indent=2,
                default=_json_default,
            )
        lp(f"[saved] records={cache_path}")
        lp(f"[saved] results={prefix + '_results.json'}")
        lp(f"[saved] log={log_path}")


if __name__ == "__main__":
    main()
