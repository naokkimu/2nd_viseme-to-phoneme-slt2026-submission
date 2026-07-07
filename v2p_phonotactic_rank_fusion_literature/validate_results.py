#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


VALID_SOURCE_TYPES = {"academic", "documentation", "web"}


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def required_fields(fields_path: Path) -> list[str]:
    data = load_yaml(fields_path)
    fields = data.get("fields", [])
    names: list[str] = []
    for item in fields:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            names.append(item["name"])
    return names


def is_empty(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def validate(fields_path: Path, json_path: Path, require_all: bool, require_sources: bool, min_sources: int) -> list[str]:
    errors: list[str] = []
    with json_path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        return ["JSON root must be an object"]

    fields = required_fields(fields_path)
    if require_all:
        for name in fields:
            if name not in data:
                errors.append(f"missing required field: {name}")
            elif name not in {"uncertain"} and is_empty(data[name]):
                errors.append(f"empty required field: {name}")

    uncertain = data.get("uncertain")
    if not isinstance(uncertain, list):
        errors.append("uncertain must be an array")

    sources = data.get("sources")
    if require_sources:
        if not isinstance(sources, list):
            errors.append("sources must be an array")
        elif len(sources) < min_sources:
            errors.append(f"sources must contain at least {min_sources} entries")
        else:
            for i, source in enumerate(sources):
                if not isinstance(source, dict):
                    errors.append(f"sources[{i}] must be an object")
                    continue
                for key in ("url", "title", "retrieved_at", "source_type"):
                    if is_empty(source.get(key)):
                        errors.append(f"sources[{i}] missing {key}")
                st = source.get("source_type")
                if st and st not in VALID_SOURCE_TYPES:
                    errors.append(f"sources[{i}] invalid source_type: {st}")

    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate research-full JSON result files.")
    ap.add_argument("-f", "--fields", required=True)
    ap.add_argument("-j", "--json", required=True)
    ap.add_argument("--require-all", action="store_true")
    ap.add_argument("--require-sources", action="store_true")
    ap.add_argument("--min-sources", type=int, default=3)
    args = ap.parse_args()

    errors = validate(
        fields_path=Path(args.fields),
        json_path=Path(args.json),
        require_all=args.require_all,
        require_sources=args.require_sources,
        min_sources=args.min_sources,
    )
    if errors:
        for error in errors:
            print(f"[ERROR] {args.json}: {error}")
        raise SystemExit(1)
    print(f"[OK] {args.json}")


if __name__ == "__main__":
    main()
