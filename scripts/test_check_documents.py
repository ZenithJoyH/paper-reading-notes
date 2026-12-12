"""Regression cases for the offline checker, using only temporary fixtures."""
import hashlib
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from check_documents import DOMESTIC, LLM, check


class DocumentChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.put("README.md", f"[LLM]({LLM}/README.md) [AI]({DOMESTIC}/README.md)")
        self.issue(LLM, "2026-10-14", "检索窗口 2026-10-08—2026-10-14")
        self.issue(LLM, "2026-10-16", "检索窗口 2026-10-09 09:34:49—2026-10-16 09:34:49")
        self.issue(DOMESTIC, "2026-10-19", "统计窗口 2026-10-12 17:00—2026-10-19 17:00")
        self.domestic = self.issue(DOMESTIC, "2026-10-23", "统计窗口 2026-10-16 10:00—2026-10-23 10:00")

    def put(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def issue(self, folder, stamp, window):
        prefix = LLM if folder == LLM else "国产AI加速器推理生态周报"
        name = f"{prefix}_{stamp}.md"
        marker = "" if folder == LLM else f"\n<!-- REPORT_COMPLETE: {stamp} -->"
        path = self.put(f"{folder}/{name}", f"# {prefix}｜{stamp}\n{window}{marker}")
        with (path.parent / "README.md").open("a", encoding="utf-8") as f:
            f.write(f"[{stamp}]({name})\n")
        return path

    def expect(self, message):
        self.assertIn(message, "\n".join(check(self.root)["errors"]))

    def test_special_issues_and_fenced_example(self):
        self.put("README.md", (self.root / "README.md").read_text() + "\n```md\n[x](absent)\n```\n")
        result = check(self.root)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["domestic_overlaps"][0]["seconds"], 79 * 3600)

    def test_missing_window(self):
        self.issue(LLM, "2026-10-23", "缺少精确时间")
        self.expect("missing or invalid 检索窗口")

    def test_seven_day_shift(self):
        # Even when exactly seven days, a late start is a gap.
        self.issue(LLM, "2026-12-11", "检索窗口 2026-12-04 09:31—2026-12-11 09:31")
        self.expect("expected cutoff 2026-12-11 09:30")

    def test_completion_marker(self):
        for bad in ("", "<!-- REPORT_COMPLETE: 2026-10-24 -->"):
            self.domestic.write_text("# 周报｜2026-10-23\n统计窗口 2026-10-16 10:00—2026-10-23 10:00\n" + bad)
            self.expect("completion marker")

    def test_bad_domestic_window(self):
        self.put(self.domestic, self.domestic.read_text().replace("10-16 10:00", "10-16 10:01"))
        self.expect("not seven days")

    def test_missing_friday(self):
        self.issue(DOMESTIC, "2026-11-06", "统计窗口 2026-10-30 10:00—2026-11-06 10:00")
        self.expect("missing Friday issue 2026-10-30")

    def test_missing_last_issue(self):
        result = check(self.root, date(2026, 10, 23))
        self.assertEqual(result["errors"], [f"{LLM}: missing Friday issue 2026-10-23"])

    def test_weekly_capture_warning_begins_at_migration(self):
        self.issue(LLM, "2026-12-11", "检索窗口 2026-12-04 09:30—2026-12-11 09:30")
        self.issue(LLM, "2026-12-18", "检索窗口 2026-12-11 09:30—2026-12-18 09:30")
        self.assertEqual(check(self.root)["missing_or_unlinked_arxiv_captures"], ["2026-12-18"])

    def test_unreachable_cycle(self):
        self.put("a.md", "[b](b.md)")
        self.put("b.md", "[a](a.md)")
        self.expect("a.md: unreachable")

    def test_indirect_index_only(self):
        self.put("A_summary.md", "# A")
        self.put(f"{LLM}/README.md", (self.root / LLM / "README.md").read_text() + "[A](../A_summary.md)")
        self.expect("A_summary.md: not listed in README.md")

    def test_missing_return_link(self):
        self.put(f"{LLM}/原文/2026-10-14/Test_summary.md", "# Test")
        self.expect("missing reciprocal links")

    def test_incomplete_arxiv_page(self):
        batch = {"result_count": 2, "entries_published_utc": {"2612.15982v1": "2026-12-10T01:47:31Z"}}
        self.put("sources/archive/arxiv_review.json", json.dumps({"recheck": batch}))
        self.expect("arXiv result count mismatch")

    def test_prompt_digest_and_broken_target(self):
        self.put("prompt.txt", "abc\n")
        data = {"prompt_file": "prompt.txt", "prompt_sha256": hashlib.sha256(b"abc").hexdigest()}
        self.put("sources/archive/automation_update.json", json.dumps(data))
        self.assertEqual(check(self.root)["errors"], [])
        self.put("prompt.txt", "abcd\n")
        self.expect("prompt SHA256 mismatch")
        self.put("sources/archive/renamed_notes.json", '{"notes": [{"new":"missing.md"}]}')
        self.expect("missing missing.md")

    def test_rolling_anchor_and_pin(self):
        old = "https://docs.example.org/latest/api/#old"
        new = "https://docs.example.org/latest/api/#new"
        self.put("README.md", (self.root / "README.md").read_text() + f"\n[a]({old}) [b]({new})")
        docs = {"checked_on": "2026-12-13", "links": {
            old: {"replacement_url": new, "anchor_in_html": False, "sha256": "a" * 64}}}
        self.put("sources/2026-12-13/document_links.json", json.dumps(docs))
        self.assertEqual(check(self.root)["unrecorded_rolling_urls"], [old])
        git = {"checked_on": "2026-12-13", "links": {
            "https://github.com/org/name/blob/main/path": {"commit": "b" * 40, "pinned_url": old}}}
        self.put("sources/2026-12-13/github_links.json", json.dumps(git))
        self.expect("inconsistent pinned URL")

    def test_sibling_absent_missing_and_changed(self):
        # Keep both fake workspaces inside the same temporary directory.
        self.root = self.root / "reading"
        self.root.mkdir()
        link = "../新模型适配/evidence.md"
        self.put("README.md", f"[result]({link})")
        name = str((self.root / link).resolve())
        self.assertEqual(check(self.root)["unavailable_sibling_files"], [name])
        (self.root.parent / "新模型适配").mkdir()
        self.expect("missing ../新模型适配/evidence.md")
        self.put(link, "result")
        self.assertEqual(check(self.root)["unrecorded_engineering_files"], [name])
        data = {"checked_on": "2026-12-13", "links": {link: {"sha256": hashlib.sha256(b"result").hexdigest()}}}
        self.put("sources/2026-12-13/engineering_links.json", json.dumps(data))
        self.assertFalse(check(self.root)["changed_engineering_files"])
        self.put(link, "changed")
        self.assertEqual(check(self.root)["changed_engineering_files"], [name])


if __name__ == "__main__":
    unittest.main()
