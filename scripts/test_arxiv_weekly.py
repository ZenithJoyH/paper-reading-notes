"""In-memory Atom fixtures. No network access, no changes to source snapshots."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr
from datetime import date
from unittest.mock import patch

import arxiv_weekly as weekly
import capture_model_metadata as metadata
from snapshot_io import save_new

ISSUE = date(2026, 12, 11)
END = weekly.cutoff(ISSUE)
MID = "2026-12-04T01:30:00Z"
START = "2026-11-27T01:30:00Z"


def paper(key, published=MID, updated=None):
    return (f"<entry><id>https://arxiv.org/abs/{key}</id><title>Title</title>"
            f"<published>{published}</published><updated>{updated or published}</updated></entry>")


def feed(*rows, total=None, offset=0):
    n = len(rows) if total is None else total
    return (f"<feed><totalResults>{n}</totalResults><startIndex>{offset}</startIndex>"
            + "".join(rows) + "</feed>").encode()


def pages(*values):
    seq = iter(values)
    return lambda url: next(seq)


class Weekly(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.target = self.root / str(ISSUE) / "arxiv_weekly.json"

    def test_scheduled_window(self):
        self.assertEqual(END.isoformat(), "2026-12-11T01:30:00+00:00")
        with self.assertRaises(ValueError):
            weekly.cutoff(date(2026, 12, 12))
        url = weekly.query(END - weekly.WEEK, END, True, 0)
        self.assertIn("sortBy=lastUpdatedDate", url)
        self.assertNotIn("submittedDate", url)

    def test_boundaries_and_revision_of_previous_submission(self):
        a = paper("2612.12345v1")
        b = paper("2611.12345v2", START, MID)
        c = paper("2611.12346v2", "2026-11-21T00:00:00Z", START)
        outside = paper("2612.45678v1", "2026-12-11T01:30:00Z")
        d = weekly.collect(ISSUE, fetch=pages(feed(a), feed(b), feed(outside, a, b, c)))
        self.assertEqual(d["windows"]["current"]["submissions"], ["2612.12345v1"])
        self.assertEqual(d["windows"]["current"]["revisions"], ["2611.12345v2"])
        self.assertEqual(d["windows"]["previous"]["submissions"], ["2611.12345v2"])
        self.assertEqual(d["windows"]["previous"]["revisions"], ["2611.12346v2"])
        self.assertFalse(d["previous_diff"]["submissions"]["baseline_available"])
        d["baseline"] = None
        weekly.validate(self.target, d)
        d["windows"]["previous"]["submissions"] = []
        with self.assertRaises(ValueError):
            weekly.validate(self.target, d)

    def test_zero_and_missing_are_different(self):
        prior = {"issue": "2026-12-04", "submissions": []}
        d = weekly.collect(ISSUE, prior, fetch=pages(feed(), feed(), feed()))
        self.assertTrue(d["previous_diff"]["submissions"]["baseline_available"])
        self.assertEqual(d["previous_diff"]["submissions"]["new_ids"], [])
        self.assertEqual(d["previous_diff"]["revisions"], {"baseline_available": False})

    def test_submission_pages_must_match_window_and_total(self):
        for outside in (START, "2026-12-11T01:30:00Z"):
            row = paper("2612.12345v1", outside)
            with self.subTest(outside=outside), self.assertRaisesRegex(ValueError, "outside"):
                weekly.scan(END - weekly.WEEK, END, fetch=pages(feed(row)))
        a, b = paper("2612.12345v1"), paper("2611.12345v1", START)
        for name in ("current", "previous"):
            d = weekly.collect(ISSUE, fetch=pages(feed(a), feed(b), feed(a, b)))
            d["baseline"] = None
            d["pages"][name].update(sizes=[2], reported_total=2)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "page counts"):
                weekly.validate(self.target, d)

    def test_legacy_archive_ids_survive_update_scan_and_diff(self):
        old = "1999-01-05T00:00:00Z"
        keys = ["hep-th/9901001v2", "solv-int/9901001v10", "solv-int/9901002v2"]
        updates = feed(*(paper(k, old, START) for k in keys))
        prior = {"issue": "2026-12-04", "submissions": [],
                 "revisions": ["solv-int/9901001v9", "solv-int/9901003v1"]}
        d = weekly.collect(ISSUE, prior, pages(feed(), feed(), updates))
        self.assertEqual(d["windows"]["previous"]["revisions"], keys)
        diff = d["previous_diff"]["revisions"]
        self.assertEqual(diff["new_ids"], [keys[0], keys[2]])
        self.assertEqual(diff["new_versions"], [keys[1]])
        self.assertEqual(diff["not_returned"], ["solv-int/9901003v1"])
        for bad in ("../9901001v2", "hep-th/9901001", "9901001v2"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                weekly.version_parts(bad)

    def test_diff_classes(self):
        d = weekly.changes(["2612.1111v1","2612.2222v2","2612.3333v2","2612.4444v1"],
                           ["2612.1111v1","2612.2222v1","2612.3333v3","2612.5555v1"])
        self.assertEqual(d, dict(baseline_available=True, unchanged=1, new_ids=["2612.4444v1"],
                                new_versions=["2612.2222v2"], older_versions=["2612.3333v2"],
                                not_returned=["2612.5555v1"]))

    def test_invalid_pages(self):
        a = paper("2612.12345v1")
        for bad in [feed(total=2, offset=1), feed(a, total=3, offset=1), feed(a, total=2, offset=1),
                    feed(a, total=2, offset=0), feed(paper("2612.12345v2"), total=2, offset=1)]:
            with self.subTest(page=bad), self.assertRaises(ValueError):
                weekly.scan(END - weekly.WEEK, END, fetch=pages(feed(a, total=2), bad))

    def test_mismatched_channels(self):
        a = paper("2612.12345v1")
        with self.assertRaises(ValueError):
            weekly.collect(ISSUE, fetch=pages(feed(a), feed(), feed()))
        with self.assertRaises(ValueError):
            weekly.collect(ISSUE, {"issue":"2026-12-03"}, pages(feed(), feed(), feed()))

    def test_replay_and_next_issue(self):
        d = weekly.collect(ISSUE, fetch=pages(feed(), feed(), feed()))
        d["baseline"] = None
        review = self.root / "2026-12-12" / self.target.name
        save_new(review, d)
        with patch("sys.argv", ["capture", "--issue", str(ISSUE), "--sources", str(self.root)]), \
                patch.object(weekly, "collect") as collect, redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                weekly.main()
        collect.assert_not_called()
        self.assertIn(str(review), err.getvalue())
        self.assertFalse(self.target.exists())
        next_issue = ISSUE + weekly.WEEK
        b = weekly.previous_path(self.root, next_issue)
        self.assertEqual(b, review)
        capture = weekly.collect(next_issue, weekly.baseline(b), pages(feed(), feed(), feed()))
        capture["baseline"] = str(b.relative_to(self.root))
        capture["fetched_at_utc"] = "2026-12-18T01:31:00+00:00"
        path = self.root / str(next_issue) / self.target.name
        weekly.validate(path, capture)
        save_new(self.target, d)
        self.assertEqual(weekly.previous_path(self.root, next_issue), review)
        weekly.validate(path, capture)
        with self.assertRaisesRegex(ValueError, "wrong baseline"):
            weekly.validate(path, dict(capture, baseline="../arxiv_weekly.json"))
        capture["previous_diff"]["revisions"]["unchanged"] = 1
        with self.assertRaises(ValueError):
            weekly.validate(path, capture)

    def test_recorded_legacy_baseline_survives_later_replay(self):
        legacy = self.root / "2026-12-12/arxiv_review.json"
        save_new(legacy, {"recheck": {"issue": str(ISSUE), "result_count": 0,
                                      "entries_published_utc": {}}})
        next_issue = ISSUE + weekly.WEEK
        self.assertEqual(weekly.previous_path(self.root, next_issue), legacy)
        capture = weekly.collect(next_issue, weekly.baseline(legacy), pages(feed(), feed(), feed()))
        capture["baseline"] = str(legacy.relative_to(self.root))
        capture["fetched_at_utc"] = "2026-12-18T01:31:00+00:00"
        replay = weekly.collect(ISSUE, fetch=pages(feed(), feed(), feed()))
        replay["baseline"] = None
        save_new(legacy.with_name("arxiv_weekly.json"), replay)
        weekly.validate(self.root / str(next_issue) / self.target.name, capture)

    def test_atomic_snapshot(self):
        with self.assertRaises(TypeError):
            save_new(self.target, {"data": object()})
        self.assertEqual(list(self.target.parent.iterdir()), [])
        save_new(self.target, {"data": 1})
        with self.assertRaises(FileExistsError):
            save_new(self.target, {"data": 2})
        self.assertEqual(json.loads(self.target.read_text()), {"data": 1})
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])

    def test_model_capture_stops_before_network(self):
        save_new(self.root / "model_metadata.json", {})
        with patch("sys.argv", ["capture", "--output-dir", str(self.root)]), patch.object(metadata, "fetch") as fetch:
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                metadata.main()
            fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
