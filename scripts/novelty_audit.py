#!/usr/bin/env python3
"""Run the frozen novelty re-audit queries and flag direct-hit candidates (T21; ESC-004 D10).

Contract:

- The queries, the known works and the candidate rule come only from
  ``configs/novelty_queries.yaml``; the report records its SHA-256.
- Online mode queries the public arXiv API with a generic client name. ``--offline FIXTURE``
  replays stored results (JSON ``{query_id: [{id, title, abstract, url, published}]}``) so the
  audit is reproducible and testable without network.
- Every result is classified ``known`` (a seed or NEAR work), ``candidate`` (unknown and matching
  every term group) or ``other``. Candidates are reported for review; a reviewed direct hit is
  escalated (ESC-novelty).
- The report is appended to ``--out`` as a dated section; rerunning the same date and query file
  replaces that section. Exit code 0 without candidates, 3 with candidates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ElementTree
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.utils.config import load_yaml  # noqa: E402

ARXIV_API = "https://export.arxiv.org/api/query"
USER_AGENT = "bsf-novelty-audit/1.0"
_ATOM = "{http://www.w3.org/2005/Atom}"
EXIT_CANDIDATES = 3


@dataclass(frozen=True)
class Result:
    query_id: str
    work_id: str
    title: str
    abstract: str
    url: str
    published: str


@dataclass(frozen=True)
class Classified:
    result: Result
    label: str


def normalize_id(raw: str) -> str:
    """``http://arxiv.org/abs/2502.02407v2`` -> ``2502.02407``; other ids are kept."""

    match = re.search(r"(\d{4}\.\d{4,5})(?:v\d+)?", raw)
    return match.group(1) if match else raw.strip()


def load_queries(path: Path) -> dict[str, Any]:
    config = load_yaml(path)
    if not isinstance(config, Mapping) or config.get("schema") != "novelty_queries/v1":
        raise ValueError(f"{path} is not a novelty_queries/v1 file")
    ids = [str(query["id"]) for query in config["queries"]]
    if len(ids) != len(set(ids)):
        raise ValueError("novelty query ids must be unique")
    groups = config["direct_hit_term_groups"]
    if not isinstance(groups, Mapping) or not groups or not all(groups.values()):
        raise ValueError("direct_hit_term_groups must be a non-empty mapping of term lists")
    return dict(config)


def fetch_arxiv(query: str, *, max_results: int) -> list[dict[str, str]]:
    parameters = urllib.parse.urlencode(
        {"search_query": f"all:{query}", "start": 0, "max_results": max_results}
    )
    request = urllib.request.Request(
        f"{ARXIV_API}?{parameters}", headers={"User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        root = ElementTree.fromstring(response.read())
    entries = []
    for entry in root.findall(f"{_ATOM}entry"):
        entries.append(
            {
                "id": entry.findtext(f"{_ATOM}id", default=""),
                "title": " ".join(entry.findtext(f"{_ATOM}title", default="").split()),
                "abstract": " ".join(entry.findtext(f"{_ATOM}summary", default="").split()),
                "url": entry.findtext(f"{_ATOM}id", default=""),
                "published": entry.findtext(f"{_ATOM}published", default=""),
            }
        )
    return entries


def collect(
    config: Mapping[str, Any], *, offline: Mapping[str, Sequence[Mapping[str, str]]] | None
) -> list[Result]:
    results: list[Result] = []
    for index, query in enumerate(config["queries"]):
        query_id = str(query["id"])
        if offline is not None:
            if query_id not in offline:
                raise ValueError(f"offline fixture lacks query {query_id}")
            entries = list(offline[query_id])
        else:
            if index:
                time.sleep(3.0)  # arXiv API etiquette
            entries = fetch_arxiv(
                str(query["text"]), max_results=int(config["max_results_per_query"])
            )
        for entry in entries:
            results.append(
                Result(
                    query_id=query_id,
                    work_id=normalize_id(str(entry["id"])),
                    title=str(entry.get("title", "")),
                    abstract=str(entry.get("abstract", "")),
                    url=str(entry.get("url", "")),
                    published=str(entry.get("published", "")),
                )
            )
    return results


def classify(results: Sequence[Result], config: Mapping[str, Any]) -> list[Classified]:
    known = {
        normalize_id(str(value)) for values in config["known_ids"].values() for value in values
    }
    groups = {
        name: [term.lower() for term in terms]
        for name, terms in config["direct_hit_term_groups"].items()
    }
    classified = []
    for result in results:
        text = f"{result.title} {result.abstract}".lower()
        if result.work_id in known:
            label = "known"
        elif all(any(term in text for term in terms) for terms in groups.values()):
            label = "candidate"
        else:
            label = "other"
        classified.append(Classified(result, label))
    return classified


def render(
    classified: Sequence[Classified],
    *,
    queries_path: Path,
    queries_sha256: str,
    date: str,
    mode: str,
) -> str:
    by_work: dict[str, list[Classified]] = {}
    for item in classified:
        by_work.setdefault(item.result.work_id, []).append(item)
    counts = {
        label: len({item.result.work_id for item in classified if item.label == label})
        for label in ("known", "candidate", "other")
    }
    lines = [
        f"## Re-auditoría scripted {date} ({mode}; `{queries_path.as_posix()}` "
        f"sha256 `{queries_sha256[:16]}`)",
        "",
        f"- Resultados únicos: {len(by_work)} (conocidos {counts['known']}, "
        f"candidatos {counts['candidate']}, otros {counts['other']}).",
    ]
    candidates = sorted({item.result.work_id for item in classified if item.label == "candidate"})
    if not candidates:
        lines.append("- Sin candidatos a hit directo.")
    else:
        lines += [
            "- Candidatos a hit directo (revisión obligatoria; hit confirmado → ESC-novelty):",
            "",
            "| id | título | consultas | URL |",
            "|---|---|---|---|",
        ]
        for work_id in candidates:
            items = by_work[work_id]
            queries = ", ".join(sorted({item.result.query_id for item in items}))
            title = items[0].result.title.replace("|", "\\|")
            lines.append(f"| {work_id} | {title} | {queries} | {items[0].result.url} |")
    known = sorted({item.result.work_id for item in classified if item.label == "known"})
    lines.append(f"- Conocidos recuperados: {', '.join(known) or 'ninguno'}.")
    return "\n".join(lines) + "\n"


def append_section(path: Path, section: str) -> None:
    """Append ``section``; a section with the same header line is replaced, not duplicated."""

    header = section.splitlines()[0]
    text = path.read_text(encoding="utf-8") if path.is_file() else "# Re-auditorías de novedad\n"
    blocks = re.split(r"(?m)^(?=## )", text)
    kept = [block for block in blocks if not block.startswith(header)]
    body = "".join(kept).rstrip("\n") + "\n\n" + section
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--queries", type=Path, default=Path("configs/novelty_queries.yaml"))
    parser.add_argument("--out", type=Path, default=Path("docs/novelty_recheck.md"))
    parser.add_argument("--offline", type=Path, help="replay stored results instead of the API")
    parser.add_argument("--date", default=None, help="section date (default: today, UTC)")
    args = parser.parse_args(argv)
    config = load_queries(args.queries)
    offline = (
        json.loads(args.offline.read_text(encoding="utf-8")) if args.offline is not None else None
    )
    classified = classify(collect(config, offline=offline), config)
    section = render(
        classified,
        queries_path=args.queries,
        queries_sha256=hashlib.sha256(args.queries.read_bytes()).hexdigest(),
        date=args.date or datetime.now(UTC).date().isoformat(),
        mode="offline" if offline is not None else "arXiv API",
    )
    append_section(args.out, section)
    candidates = sum(item.label == "candidate" for item in classified)
    print(f"{args.out}\tresults={len(classified)}\tcandidates={candidates}")
    return EXIT_CANDIDATES if candidates else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as error:
        print(f"novelty_audit: {error}", file=sys.stderr)
        raise SystemExit(2) from error
