#!/usr/bin/env python3
"""Offline checks for the reading index, local inline links, snapshots and reports."""
import argparse
import hashlib
import json
import re
from datetime import date, datetime, time, timedelta
from pathlib import Path
from urllib.parse import unquote, urlsplit

from arxiv_weekly import validate as validate_weekly

LLM = "LLM推理研究与工程周报"
DOMESTIC = "国产加速器"
PILOT = date(2026, 10, 14)
RERUN = date(2026, 10, 19)
WEEK = timedelta(days=7)
# Before fixed cutoffs these reports used the actual launch time (Asia/Shanghai).
# Pin only the documented exceptions. New drift must not become "history".
LEGACY_ENDS = {
    "2026-10-16": "09:34:49",
    "2026-10-23": "09:33:57.945",
    "2026-10-30": "12:39:12.919",
    "2026-11-06": "09:29:46.088",
    "2026-11-13": "09:29:38",
    "2026-11-20": "09:31:44",
    "2026-11-27": "09:28:45",
}
TIMESTAMP = r"\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?"
LINK = re.compile(r'!?\[[^\]\n]*\]\((<[^>]+>|[^\s)]+)(?:\s+"[^"]*")?\)')
ROLLING = re.compile(r"/(?:main|master|latest|stable)/")
SIBLINGS = ("新模型适配", "端到端推理优化")


def read_links(root, docs, errors):
    graph = {p: set() for p in docs}
    outside, urls, unavailable = set(), set(), set()
    local = external = 0
    for doc, text in docs.items():
        # The repository uses inline links. Skip examples in fenced code.
        text = re.sub(r"^`{3}.*?^`{3}[ \t]*$", "", text, flags=re.S | re.M)
        for match in LINK.finditer(text):
            target = match[1].strip("<>")
            try:
                url = urlsplit(target)
            except ValueError:
                errors.append(f"{doc.relative_to(root)}: invalid link {target}")
                continue
            if url.scheme or url.netloc:
                if url.scheme in {"http", "https"}:
                    urls.add(target)
                    external += 1
                continue
            if not url.path:
                continue
            path = (doc.parent / unquote(url.path)).resolve()
            local += 1
            if not path.is_relative_to(root):
                outside.add(str(path))
                # Standalone clones may not have the two separate evidence repositories.
                if any(path.is_relative_to(root.parent / name) and not (root.parent / name).exists()
                       for name in SIBLINGS):
                    unavailable.add(str(path))
                    continue
            if not path.exists():
                errors.append(f"{doc.relative_to(root)}: missing {target}")
            graph[doc].add(path)

    pending = [root / "README.md"]
    seen = set()
    while pending:
        doc = pending.pop()
        if doc not in seen:
            seen.add(doc)
            pending.extend(graph.get(doc, set()) - seen)
    for doc in sorted(docs.keys() - seen):
        errors.append(f"{doc.relative_to(root)}: unreachable from README.md")
    return graph, {
        "local_links": local,
        "cross_project_targets": sorted(outside),
        "unavailable_sibling_files": sorted(unavailable),
        "rolling_urls": sorted(url for url in urls if ROLLING.search(urlsplit(url).path)),
        "web_links": external,
        "unique_web_urls": len(urls),
    }


def check_index(root, graph, errors):
    for index in (root / "README.md", root / LLM / "README.md", root / DOMESTIC / "README.md"):
        if index not in graph:
            errors.append(f"missing {index.relative_to(root)}")
    for path, links in graph.items():
        if not path.name.endswith("_summary.md"):
            continue
        if re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?_summary.md", path.name):
            errors.append(f"{path.name}: use the full title, not the arXiv id")
        if path.parent == root:
            index = root / "README.md"
        elif path.is_relative_to(root / LLM):
            index = root / LLM / "README.md"
            if path not in graph.get(root / "README.md", ()):
                errors.append(f"{path.name}: not listed in root topic index")
            stamp = path.parent.name
            owners = [index.parent / f"{prefix}_{stamp}.md" for prefix in (LLM, "历史检索窗口补查")]
            if not any(p in links and path in graph.get(p, ()) for p in owners):
                errors.append(f"{path.name}: missing reciprocal links with report or review for {stamp}")
        else:
            continue
        if path not in graph.get(index, ()):
            errors.append(f"{path.name}: not listed in {index.relative_to(root)}")


def check_snapshots(root, errors, stats):
    files = sorted((root / "sources").rglob("*.json"))
    recorded, fingerprints = set(), {}
    missing_baselines = []
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if path.name in {"github_links.json", "document_links.json", "engineering_links.json"}:
                if date.fromisoformat(data["checked_on"]).isoformat() != path.parent.name:
                    raise ValueError("snapshot date differs from folder")
                for link, item in data["links"].items():
                    if path.name == "engineering_links.json":
                        if not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
                            raise ValueError(f"invalid engineering file digest: {link}")
                        # Only hash files already linked from the reading project.
                        fingerprints[str((root / link).resolve())] = item["sha256"]
                        continue
                    if path.name == "document_links.json" and not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
                        raise ValueError(f"invalid document digest: {link}")
                    if item.get("commit") or item.get("pinned_url"):
                        sha = item["commit"]
                        if (not re.fullmatch(r"[0-9a-f]{40}", sha)
                                or ROLLING.sub(f"/{sha}/", link, count=1) != item["pinned_url"]):
                            raise ValueError(f"inconsistent pinned URL: {link}")
                    elif path.name == "github_links.json":
                        continue  # Previously missing targets are not verified references.
                    if item.get("anchor_in_html") is not False:
                        recorded.add(link)
                    if item.get("replacement_url"):
                        recorded.add(item["replacement_url"])
            if path.name == "arxiv_weekly.json":
                validate_weekly(path, data)
                if data["issue"] >= "2026-12-18":
                    for field, diff in data["previous_diff"].items():
                        if not diff["baseline_available"]:
                            missing_baselines.append(f"{data['issue']} {field}")
            if path.name == "arxiv_review.json":
                batch = data["recheck"]
                entries = batch["entries_published_utc"]
                if not isinstance(entries, dict) or len(entries) != batch["result_count"]:
                    raise ValueError("arXiv result count mismatch")
                for records in (entries, data["indexed_notes_published_utc"]):
                    if not isinstance(records, dict) or not records:
                        raise ValueError("empty arXiv manifest")
                    for version, published in records.items():
                        if not re.fullmatch(r"\d{4}\.\d{4,5}v[1-9]\d*", version):
                            raise ValueError(f"invalid arXiv version {version}")
                        datetime.strptime(published, "%Y-%m-%dT%H:%M:%SZ")
            if path.name == "renamed_notes.json":
                for record in data["notes"]:
                    if not (root / record["new"]).is_file():
                        errors.append(f"{path.name}: missing {record['new']}")
            if path.name == "automation_update.json":
                # The stored digest covers the prompt string, excluding the file's final LF.
                source = (root / data["prompt_file"]).resolve()
                if not source.is_relative_to(root) or not source.is_file():
                    raise ValueError("prompt_file must be a file in the project")
                prompt = source.read_bytes()
                variants = (prompt, prompt.removesuffix(b"\n"))
                if data["prompt_sha256"] not in {hashlib.sha256(b).hexdigest() for b in variants}:
                    errors.append(f"{path.name}: prompt SHA256 mismatch")
        except (ValueError, OSError, KeyError, TypeError, AttributeError) as error:
            errors.append(f"{path.relative_to(root)}: {error}")
    rolling = stats.pop("rolling_urls")
    stats["rolling_url_count"] = len(rolling)
    stats["unrecorded_rolling_urls"] = sorted(set(rolling) - recorded)
    targets = set(stats["cross_project_targets"]) - set(stats["unavailable_sibling_files"])
    stats["unrecorded_engineering_files"] = sorted(targets - fingerprints.keys())
    changed = []
    for filename in sorted(targets & fingerprints.keys()):
        path = Path(filename)
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() != fingerprints[filename]:
            changed.append(filename)
    stats["changed_engineering_files"] = changed
    stats["missing_arxiv_baselines"] = missing_baselines
    return len(files)


def check_series(folder, docs, graph, through, errors):
    llm = folder.name == LLM
    prefix = LLM if llm else "国产AI加速器推理生态周报"
    label = "检索窗口" if llm else "统计窗口"
    first = date(2026, 10, 16) if llm else date(2026, 10, 23)
    special = PILOT if llm else RERUN
    dates, windows = set(), []
    for path in sorted(folder.glob(f"{prefix}_*.md")):
        stamp = path.stem[len(prefix) + 1:]
        try:
            day = date.fromisoformat(stamp)
            if day.isoformat() != stamp:
                raise ValueError
        except ValueError:
            errors.append(f"{path.name}: invalid issue date")
            continue
        dates.add(day)
        if day != special and (day.weekday() != 4 or day < first):
            errors.append(f"{path.name}: unexpected issue date")
        if path not in graph.get(folder / "README.md", ()):
            errors.append(f"{path.name}: not listed in series README.md")
        text = docs[path].strip()
        lines = text.splitlines()
        if not lines or not lines[0].startswith("# ") or not lines[0].endswith(stamp):
            errors.append(f"{path.name}: missing or inconsistent title date")
        if not llm:
            marker = f"<!-- REPORT_COMPLETE: {stamp} -->"
            if not text.endswith(marker) or text.count("<!-- REPORT_COMPLETE:") != 1:
                errors.append(f"{path.name}: missing, misplaced or duplicate completion marker")
        line = next((s for s in lines[:8] if label in s), "")
        if llm and day == PILOT:
            if "2026-10-08—2026-10-14" not in line:
                errors.append(f"{path.name}: missing pilot date range")
            continue
        # Some headers also state the crawl time. Never use it as a window endpoint.
        line = line.split("检索截止")[0]
        times = re.findall(TIMESTAMP, line)
        try:
            start, end = map(datetime.fromisoformat, times[:2])
        except ValueError:
            errors.append(f"{path.name}: missing or invalid {label}")
            continue
        cutoff = LEGACY_ENDS.get(stamp, "09:30") if llm else ("17:00" if day == RERUN else "10:00")
        if end != datetime.combine(day, time.fromisoformat(cutoff)):
            errors.append(f"{path.name}: expected cutoff {stamp} {cutoff} Asia/Shanghai")
        if end - start != WEEK:
            errors.append(f"{path.name}: window is not seven days")
        windows.append((path.name, start, end))

    if special not in dates:
        errors.append(f"{prefix}: missing special issue {special}")
    last = max(dates | {through or first})
    while first <= last:
        if first not in dates:
            errors.append(f"{prefix}: missing Friday issue {first}")
        first += WEEK
    gaps, overlaps = [], []
    for prev, cur in zip(windows, windows[1:]):
        delta = (cur[1] - prev[2]).total_seconds()
        if delta:
            item = {"before": prev[0], "after": cur[0], "seconds": abs(delta)}
            (gaps if delta > 0 else overlaps).append(item)
    return len(dates), gaps, overlaps


def check(root, through=None):
    root = root.resolve()
    docs = {p: p.read_text(encoding="utf-8") for p in sorted(root.rglob("*.md"))
            if not {".git", "work", "tmp", ".venv"} & set(p.relative_to(root).parts)}
    errors = []
    graph, stats = read_links(root, docs, errors)
    check_index(root, graph, errors)
    snapshots = check_snapshots(root, errors, stats)
    missing_captures = []
    for report in sorted((root / LLM).glob(f"{LLM}_*.md")):
        stamp = report.stem[len(LLM) + 1:]
        if stamp >= "2026-12-18" and re.fullmatch(r"\d{4}-\d{2}-\d{2}", stamp):
            capture = root / "sources" / stamp / "arxiv_weekly.json"
            if not capture.is_file() or capture not in graph.get(report, ()):
                missing_captures.append(stamp)
    stats["missing_or_unlinked_arxiv_captures"] = missing_captures
    llm, gaps, overlaps = check_series(root / LLM, docs, graph, through, errors)
    domestic, dgaps, doverlaps = check_series(root / DOMESTIC, docs, graph, through, errors)
    return {
        "markdown_files": len(docs),
        "summaries": sum(p.name.endswith("_summary.md") for p in docs),
        **stats,
        "json_files": snapshots,
        "issues": {LLM: llm, DOMESTIC: domestic},
        "errors": errors,
        "historical_gaps_preserved": gaps,
        "historical_overlaps": overlaps,
        "domestic_gaps": dgaps,
        "domestic_overlaps": doverlaps,
        "gap_review": f"{LLM}/历史检索窗口补查_2026-12-01.md",
        "migration_review": f"{LLM}/{LLM}_2026-12-04.md",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=date.fromisoformat, metavar="YYYY-MM-DD",
                        help="also require all Friday issues through this Shanghai calendar date")
    result = check(Path(__file__).resolve().parents[1], parser.parse_args().through)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return bool(result["errors"])


if __name__ == "__main__":
    raise SystemExit(main())
