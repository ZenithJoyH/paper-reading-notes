#!/usr/bin/env python3
"""Collect the current and previous Friday windows from public Atom metadata."""
import argparse
from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path
import re
import time as clock
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

from snapshot_io import save_new

SHANGHAI = ZoneInfo("Asia/Shanghai")
UTC = timezone.utc
WEEK = timedelta(days=7)
FILTER = "(ti:inference OR ti:serving OR ti:KV OR ti:decoding)"
PAGE = 100
BASE = "https://export.arxiv.org/api/query?"
ID = re.compile(r"(\d{4}\.\d{4,5}|[a-z]+(?:-[a-z]+)*(?:\.[A-Z]{2})?/\d{7})v([1-9]\d*)")
REPLAY_ISSUE = date(2026, 12, 11)
REPLAY_DIR = "2026-12-12"


def version_parts(key):
    match = ID.fullmatch(key)
    if not match:
        raise ValueError(f"invalid arXiv version {key}")
    return match[1], int(match[2])


def cutoff(issue):
    if issue.weekday() != 4:
        raise ValueError("issue must be a Friday in Asia/Shanghai")
    return datetime.combine(issue, time(9, 30), SHANGHAI).astimezone(UTC)


def timestamp(value):
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def query(start, end, updated, offset):
    # lastUpdatedDate is a sort key, not a documented date filter.
    term = FILTER
    if not updated:
        last = end - timedelta(minutes=1)
        term = f"submittedDate:[{start:%Y%m%d%H%M} TO {last:%Y%m%d%H%M}] AND " + FILTER
    return BASE + urlencode({"search_query": term, "start": offset, "max_results": PAGE,
                             "sortBy": "lastUpdatedDate" if updated else "submittedDate",
                             "sortOrder": "descending"}, quote_via=quote)


def request(url):
    try:
        with urlopen(Request(url, headers={"User-Agent": "paper-reading-notes/1.0"}), timeout=35) as r:
            return r.read()
    finally:
        clock.sleep(3.2)


def scan(start, end, updated=False, fetch=request):
    """Fail closed on inconsistent pages. Only retain bibliographic metadata."""
    seen, selected, sizes = set(), {}, []
    offset, total, last = 0, None, None
    while True:
        feed = ET.fromstring(fetch(query(start, end, updated, offset)))
        count = int(feed.findtext("{*}totalResults", "-1"))
        cursor = int(feed.findtext("{*}startIndex", "-1"))
        entries = feed.findall("{*}entry")
        if count < 0 or (total is not None and count != total) or cursor != offset:
            raise ValueError("inconsistent Atom count or offset")
        total = count
        if not entries and total > offset:
            raise ValueError("premature empty page")
        sizes.append(len(entries))
        for entry in entries:
            # Pre-2007 identifiers retain the archive, e.g. solv-int/9901001v2.
            key = entry.findtext("{*}id", "").rpartition("/abs/")[-1]
            base, _ = version_parts(key)
            if base in seen:
                raise ValueError(f"duplicate entry {key}")
            seen.add(base)
            pub = entry.findtext("{*}published", "")
            change = entry.findtext("{*}updated", "")
            published, modified = timestamp(pub), timestamp(change)
            event = modified if updated else published
            if modified < published or (last is not None and event > last):
                raise ValueError(f"unexpected date/order at {key}")
            last = event
            if start <= event < end:
                selected[key] = {"title": " ".join(entry.findtext("{*}title", "").split()),
                                 "published": pub, "updated": change}
            elif not updated:
                raise ValueError(f"submission outside requested window: {key}")
        offset += len(entries)
        if offset > total:
            raise ValueError("more entries than reported")
        if offset == total or (updated and last < start):
            break
    return selected, {"query": query(start, end, updated, 0), "sizes": sizes,
                      "reported_total": total, "in_window": len(selected)}


def changes(current, prior):
    if prior is None:
        return {"baseline_available": False}
    versions = dict(version_parts(key) for key in prior)
    bases = {version_parts(key)[0] for key in current}
    result = {"baseline_available": True, "new_ids": [], "new_versions": [],
              "older_versions": [], "not_returned": sorted(k for k in prior if version_parts(k)[0] not in bases),
              "unchanged": len(set(current) & set(prior))}
    for key in sorted(set(current) - set(prior)):
        base, version = version_parts(key)
        if base not in versions:
            result["new_ids"].append(key)
        elif version > versions[base]:
            result["new_versions"].append(key)
        else:
            result["older_versions"].append(key)
    return result


def classify(issue, rows, prior):
    end = cutoff(issue)
    bases = set()
    for key, item in rows.items():
        base, _ = version_parts(key)
        published, updated = timestamp(item["published"]), timestamp(item["updated"])
        if (base in bases or not item["title"] or updated < published
                or not any(end - 2 * WEEK <= t < end for t in (published, updated))):
            raise ValueError(f"invalid metadata or inconsistent version for {key}")
        bases.add(base)
    windows = {}
    for name, upper in (("current", end), ("previous", end - WEEK)):
        items = [k for k, v in rows.items() if upper - WEEK <= timestamp(v["published"]) < upper]
        revisions = [k for k, v in rows.items()
                     if upper - WEEK <= timestamp(v["updated"]) < upper
                     and version_parts(k)[1] > 1]
        windows[name] = {"issue": upper.date().isoformat(), "submissions": sorted(items),
                         "revisions": sorted(revisions)}
    prev = windows["previous"]
    if prior is not None and prior["issue"] != prev["issue"]:
        raise ValueError("baseline issue mismatch")
    diffs = {field: changes(prev[field], prior.get(field) if prior else None)
             for field in ("submissions", "revisions")}
    return windows, diffs


def collect(issue, prior=None, fetch=request):
    end = cutoff(issue)
    middle, start = end - WEEK, end - 2 * WEEK
    current, cq = scan(middle, end, fetch=fetch)
    previous, pq = scan(start, middle, fetch=fetch)
    updated, uq = scan(start, end, updated=True, fetch=fetch)
    rows = {**previous, **current}
    if any(rows[k] != updated[k] for k in rows.keys() & updated.keys()):
        raise ValueError("metadata changed between queries")
    rows.update(updated)
    windows, diffs = classify(issue, rows, prior)
    if (windows["current"]["submissions"] != sorted(current)
            or windows["previous"]["submissions"] != sorted(previous)
            or any(start <= timestamp(v["updated"]) < end and k not in updated for k, v in rows.items())):
        raise ValueError("missing entries between queries")
    return {"issue": issue.isoformat(), "filter": FILTER, "fetched_at_utc": datetime.now(UTC).isoformat(),
            "pages": {"current": cq, "previous": pq, "updates_both_windows": uq},
            "windows": windows, "previous_diff": diffs, "papers": dict(sorted(rows.items()))}


def baseline(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if path.name == "arxiv_review.json":
        # 12-12 retrospective baseline, not the 195 results observed on 12-11.
        old = data["recheck"]
        if len(old["entries_published_utc"]) != old["result_count"]:
            raise ValueError("incomplete legacy baseline")
        return {"issue": old["issue"], "submissions": list(old["entries_published_utc"])}
    if data["filter"] != FILTER:
        raise ValueError("baseline title filter mismatch")
    return data["windows"]["current"]


def weekly_paths(sources, issue):
    # The first two-window capture was made the day after the original issue.
    regular = sources / str(issue) / "arxiv_weekly.json"
    if issue == REPLAY_ISSUE:
        return (sources / REPLAY_DIR / regular.name, regular)
    return (regular,)


def previous_candidates(sources, issue):
    paths = weekly_paths(sources, issue - WEEK)
    if issue - WEEK == REPLAY_ISSUE:
        paths += (sources / REPLAY_DIR / "arxiv_review.json",)
    return paths


def previous_path(sources, issue):
    paths = previous_candidates(sources, issue)
    return next((p for p in paths if p.exists()), paths[0])


def validate(path, data):
    """Check the saved snapshot offline against its original baseline, if available."""
    issue = date.fromisoformat(data["issue"])
    end = cutoff(issue)
    sources = path.parent.parent
    if path not in weekly_paths(sources, issue):
        raise ValueError("snapshot folder and issue differ")
    if data["filter"] != FILTER or datetime.fromisoformat(data["fetched_at_utc"]) < end:
        raise ValueError("unexpected filter or capture before cutoff")
    prior = None
    if data["baseline"] is not None:
        # Validate against the recorded baseline even if another has since appeared.
        candidates = previous_candidates(sources, issue)
        if data["baseline"] not in {str(p.relative_to(sources)) for p in candidates}:
            raise ValueError("wrong baseline file")
        prior = baseline(sources / data["baseline"])
    rows = data["papers"]
    windows, diffs = classify(issue, rows, prior)
    if windows != data["windows"] or diffs != data["previous_diff"]:
        raise ValueError("inconsistent window IDs or previous diff")
    start = end - 2 * WEEK
    counts = {name: len(w["submissions"]) for name, w in windows.items()}
    counts["updates_both_windows"] = sum(start <= timestamp(v["updated"]) < end for v in rows.values())
    for name, count in counts.items():
        page = data["pages"][name]
        sizes = page["sizes"]
        updated = name == "updates_both_windows"
        upper = end - WEEK if name == "previous" else end
        expected = query(start if updated else upper - WEEK, upper, updated, 0)
        if (page["query"] != expected or page["in_window"] != count or not sizes
                or not all(0 < n <= PAGE for n in sizes if sizes != [0])
                or not count <= sum(sizes) <= page["reported_total"]
                or (not updated and count != page["reported_total"])):
            raise ValueError(f"invalid query or page counts: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", required=True, type=date.fromisoformat, help="scheduled Friday YYYY-MM-DD")
    parser.add_argument("--sources", type=Path, default=Path(__file__).resolve().parents[1] / "sources")
    args = parser.parse_args()
    issue, sources = args.issue, args.sources
    if cutoff(issue) > datetime.now(UTC):
        parser.error("the requested window has not closed")
    target = sources / str(issue) / "arxiv_weekly.json"
    for path in weekly_paths(sources, issue):
        if path.exists():
            parser.error(f"snapshot already exists, reuse it: {path}")
    before = previous_path(sources, issue)
    prior = baseline(before) if before.exists() else None
    result = collect(issue, prior)
    result["baseline"] = str(before.relative_to(sources)) if prior else None
    validate(target, result)
    save_new(target, result)
    print(json.dumps({"snapshot": str(target), "baseline": result["baseline"],
                      "in_window": {k: v["in_window"] for k, v in result["pages"].items()},
                      "previous_diff": result["previous_diff"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
