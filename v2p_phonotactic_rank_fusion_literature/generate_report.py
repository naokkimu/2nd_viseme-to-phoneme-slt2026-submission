#!/usr/bin/env python3
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml


BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        if all(isinstance(x, str) for x in value):
            return ", ".join(value)
        return "<br>".join(fmt(x) for x in value)
    if isinstance(value, dict):
        return "; ".join(f"{k}: {fmt(v)}" for k, v in value.items())
    return str(value)


def uncertain_skip(name: str, value: Any, uncertain: list[Any]) -> bool:
    if name in uncertain:
        return True
    return isinstance(value, str) and "[uncertain]" in value


def main() -> None:
    outline = load_yaml(BASE / "outline.yaml")
    fields_yaml = load_yaml(BASE / "fields.yaml")
    field_names = [f["name"] for f in fields_yaml.get("fields", []) if isinstance(f, dict) and "name" in f]
    rows = [read_json(p) for p in sorted(RESULTS.glob("*.json"))]

    lines: list[str] = []
    lines.append("# V2P Phonotactic Rank Fusion Literature Map")
    lines.append("")
    lines.append(f"Topic: {outline.get('topic', '')}")
    lines.append("")
    lines.append("This report maps external literature to the project's no-retrain phonotactic rank-fusion claim. Local smoke or expanded artifacts are described only as project relation notes, not as bibliographic evidence.")
    lines.append("")
    lines.append("## Table of Contents")
    lines.append("")
    lines.append("| # | Item | Citation use | Relation |")
    lines.append("|---:|---|---|---|")
    for i, row in enumerate(rows, 1):
        item = row.get("item_name", row.get("bibliographic_identity", {}).get("short_name", f"Item {i}"))
        citation_use = fmt(row.get("citation_use", ""))
        relation = fmt(row.get("relation_to_project_claims", ""))
        if len(relation) > 180:
            relation = relation[:177] + "..."
        lines.append(f"| {i} | [{item}](#{slug(item)}) | {citation_use} | {relation} |")

    lines.append("")
    lines.append("## Detailed Items")
    for row in rows:
        item = row.get("item_name", "Unnamed item")
        uncertain = row.get("uncertain", [])
        if not isinstance(uncertain, list):
            uncertain = []
        lines.append("")
        lines.append(f"### {item}")
        lines.append("")
        for name in field_names:
            if name in {"sources", "uncertain"}:
                continue
            value = row.get(name)
            if value is None or value == "" or uncertain_skip(name, value, uncertain):
                continue
            lines.append(f"**{name}**")
            lines.append("")
            lines.append(fmt(value))
            lines.append("")
        sources = row.get("sources", [])
        lines.append("**sources**")
        lines.append("")
        if isinstance(sources, list):
            for source in sources:
                if not isinstance(source, dict):
                    continue
                title = source.get("title", "Untitled")
                url = source.get("url", "")
                year = source.get("year", "")
                doi = source.get("doi", "")
                suffix = f", {year}" if year else ""
                doi_part = f", DOI: {doi}" if doi else ""
                lines.append(f"- {title}{suffix}{doi_part}: {url}")
        if uncertain:
            lines.append("")
            lines.append("**uncertain**")
            lines.append("")
            for entry in uncertain:
                lines.append(f"- {entry}")

    lines.append("")
    lines.append("## Project Evidence Separation")
    lines.append("")
    lines.append("The generated bibliography aggregates only `sources` entries from result JSON files. Local project paths named in relation fields remain provenance notes for this repository and must not be cited as external evidence.")
    (BASE / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {(BASE / 'report.md')}")


if __name__ == "__main__":
    main()
