#!/usr/bin/env python3
"""Deterministically generate static/llms.txt from config.toml and git-tracked content/ only.

Strictly reads `git ls-files content/` and excludes `draft = true` so untracked
workspace drafts can never leak into static/llms.txt.
"""
from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

CLUSTER_ORDER = [
    (
        "Selected Articles — Optimizer Numerics & Precision Walls",
        [
            "zipsr-adamw-v020-single-gpu-rl-and-50b-paging",
            "zipsr-adamw-deleting-fp32-master-copy",
            "breaking-precision-walls-field-guide",
            "adam-epsilon-wall-and-replay",
            "flat-where-the-data-isnt",
        ],
    ),
    (
        "Selected Articles — LLM Evaluation, Agents & Edge Deployability",
        [
            "sixteen-clauses-constitutional-ai",
            "weight-space-surgery-demystified",
            "shipped-exit-rule-picks-good-steps",
            "cheap-factors-four-domains",
            "multi-agent-mutation-panel-negative",
            "kill-the-tail-not-cores",
            "edge-llm-cant-tell-time",
        ],
    ),
    (
        "Selected Articles — AI Systems, Hardware & Policy",
        [
            "certqp-ue8m0-farkas-zero-division-gpu",
            "llm-chip-design-environment-is-the-moat",
            "scale-up-interconnect-war",
            "ssi-investigation",
            "fable5-mythos5-export-control-suspension",
        ],
    ),
]
OPTIONAL_SLUGS = {"hello"}

PAPER_SHORT_SUMMARIES = {
    "2612.41052": "Division-free Primal-KKT polytope DCBF Triton kernel (0 divisions, 0 FP64 FN across 400k HiGHS polytopes), stateless antithetic dithering, and causal compliant world model (67.3% OOD peg insertion, 3.0x GPUDrive failure reduction).",
    "2612.32866v2": "Pure Python and Triton masterless BF16 + 4-bit stochastic-rounded AdamW (3.10–3.70 B/p persistent, zero-division Dyn4 SR, v0.1.0–v0.2.8.6 updates incl. Qwen3.5 Phase 2A, MI300X 192 GB, A100 vs torchao, ROCm 2.52x/2.41x, RLVR, FLUX, and PushT).",
    "2611.10730": "Analytical rule for setting the denominator constant across Adam, grafted Shampoo, and zeroth-order Adam.",
    "2611.01868": "Dynamical floor from edge-of-stability oscillation saturating Adam's precision wall below 1e-8.",
    "2610.40485": "Leading-order scaling law predicting rare-direction stalls in division-normalized first-order optimizers.",
    "2610.38169": "Pre-registered causal transformer test showing fixed-trajectory arithmetic misses rare-token displacement by ~10x.",
}


def parse_toml_frontmatter(path: Path) -> dict[str, Any]:
    txt = path.read_text(encoding="utf-8")
    m = re.match(r"^\+\+\+\s*\n(.*?)\n\+\+\+", txt, flags=re.S)
    if not m:
        return {}
    return tomllib.loads(m.group(1))


def slug_from_rel(rel: str) -> str:
    p = Path(rel)
    if p.name == "index.md":
        return p.parent.name
    return p.stem


def main() -> int:
    cfg = tomllib.loads((REPO_ROOT / "config.toml").read_text(encoding="utf-8"))
    base_url = str(cfg["base_url"]).rstrip("/")
    site_title = str(cfg["title"])

    tracked = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-files", "content/"], text=True
    ).splitlines()

    posts_by_slug: dict[str, dict[str, Any]] = {}
    for rel in sorted(tracked):
        if not rel.startswith("content/blog/") or not rel.endswith(".md"):
            continue
        if rel.endswith("_index.md"):
            continue
        fm = parse_toml_frontmatter(REPO_ROOT / rel)
        if fm.get("draft", False):
            continue
        slug = slug_from_rel(rel)
        posts_by_slug[slug] = {
            "slug": slug,
            "title": str(fm.get("title", slug)).strip(),
            "description": str(fm.get("description", "")).strip(),
            "date": str(fm.get("date", "")),
            "url": f"{base_url}/blog/{slug}/",
        }

    paper_fm = parse_toml_frontmatter(REPO_ROOT / "content/paper/_index.md")
    papers = paper_fm.get("extra", {}).get("papers", [])

    lines: list[str] = [
        f"# {site_title}",
        "",
        "> Pre-registered ML systems notes, optimizer numerics research, edge/on-prem AI infrastructure benchmarks, and arXiv preprints.",
        "",
        "## Core Pages",
        "",
        f"- [Home]({base_url}/): Overview and recent technical articles.",
        f"- [Articles]({base_url}/blog/): Full chronological index of published engineering notes.",
        f"- [Papers]({base_url}/paper/): Published arXiv preprints with full abstracts.",
        f"- [About]({base_url}/about/): Engineering background, methodology, and upstream work.",
        f"- [Atom Feed]({base_url}/atom.xml): Full-text syndication feed.",
        "",
        "## Papers (arXiv Preprints)",
        "",
    ]

    for p in papers:
        ptitle = str(p.get("title", "")).strip()
        purl = str(p.get("url", "")).strip()
        arxiv_id = purl.rstrip("/").split("/")[-1]
        short_desc = PAPER_SHORT_SUMMARIES.get(arxiv_id)
        if not short_desc:
            raw_sum = " ".join(str(p.get("summary", "")).split())
            short_desc = (raw_sum[:155].rsplit(" ", 1)[0] + "...") if len(raw_sum) > 160 else raw_sum
        lines.append(f"- [{ptitle}]({purl}): {short_desc}")

    emitted: set[str] = set()
    for heading, slugs in CLUSTER_ORDER:
        items = [posts_by_slug[s] for s in slugs if s in posts_by_slug]
        if not items:
            continue
        lines.extend(["", f"## {heading}", ""])
        for it in items:
            lines.append(f"- [{it['title']}]({it['url']}): {it['description']}")
            emitted.add(it["slug"])

    unassigned = [
        v for k, v in posts_by_slug.items() if k not in emitted and k not in OPTIONAL_SLUGS
    ]
    unassigned.sort(key=lambda x: x["date"], reverse=True)
    if unassigned:
        lines.extend(["", "## Additional Articles", ""])
        for it in unassigned:
            lines.append(f"- [{it['title']}]({it['url']}): {it['description']}")
            emitted.add(it["slug"])

    opt_items = [posts_by_slug[s] for s in sorted(OPTIONAL_SLUGS) if s in posts_by_slug]
    if opt_items:
        lines.extend(["", "## Optional", ""])
        for it in opt_items:
            lines.append(f"- [{it['title']}]({it['url']}): {it['description']}")
            emitted.add(it["slug"])

    out_path = REPO_ROOT / "static/llms.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {out_path} ({len(emitted)} articles, {len(papers)} papers)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
