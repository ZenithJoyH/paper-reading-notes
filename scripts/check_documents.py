#!/usr/bin/env python3
"""Check Markdown local targets, JSON metadata and historical report windows."""
import json
from pathlib import Path
import re
import sys
from datetime import datetime, timedelta
from urllib.parse import unquote, urlsplit
from zoneinfo import ZoneInfo


def main():
    root = Path(__file__).resolve().parents[1]
    documents = sorted(root.rglob("*.md"))
    errors = []
    outside = set()
    incoming = set()
    links = 0
    for document in documents:
        text = re.sub(r"```.*?```", "", document.read_text(), flags=re.S)
        for match in re.finditer(r'!?\[[^\]]*\]\((<[^>]+>|[^\s)]+)(?:\s+"[^\"]*")?\)', text):
            target = match.group(1).strip("<>")
            if re.match(r"^[A-Za-z][\w+.-]*:", target):
                continue
            path = unquote(urlsplit(target).path)
            if not path:
                continue
            resolved = (document.parent / path).resolve()
            links += 1
            if not resolved.exists():
                errors.append(f"{document.relative_to(root)}: missing {target}")
            if not resolved.is_relative_to(root):
                outside.add(str(resolved))
            incoming.add(resolved)
    for path in sorted((root / "sources").rglob("*.json")):
        try:
            json.loads(path.read_text())
        except (ValueError, OSError) as error:
            errors.append(f"{path.relative_to(root)}: {error}")
    for document in documents:
        if document.name not in {"README.md", "AGENTS.md"} and document.resolve() not in incoming:
            errors.append(f"{document.relative_to(root)}: no incoming document link")
    report_windows = []
    timestamp = r"\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?"
    for path in sorted((root / "LLM推理研究与工程周报").glob("LLM推理研究与工程周报_*.md")):
        line = next((line for line in path.read_text().splitlines()[:8] if "检索窗口" in line), "")
        times = re.findall(timestamp, line)
        if len(times) < 2:
            continue  # The 10-14 pilot only records calendar dates.
        start, end = (datetime.fromisoformat(value).replace(tzinfo=ZoneInfo("Asia/Shanghai")) for value in times[:2])
        if end - start != timedelta(days=7):
            errors.append(f"{path.name}: regular window is not seven days")
        report_windows.append((path.name, start, end))
    historical_gaps = []
    for previous, current in zip(report_windows, report_windows[1:]):
        delta = current[1] - previous[2]
        if delta.total_seconds() > 0:
            historical_gaps.append({"before": previous[0], "after": current[0], "seconds": delta.total_seconds()})
    result = {"markdown_files": len(documents), "local_links": links, "errors": errors, "cross_project_targets": sorted(outside), "historical_gaps_preserved": historical_gaps, "gap_review": "LLM推理研究与工程周报/历史检索窗口补查_2026-12-01.md"}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
