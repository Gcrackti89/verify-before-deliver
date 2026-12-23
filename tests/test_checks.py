"""Unit tests for checks.py. Run: python3 -m unittest discover -s tests"""

import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import checks


class ExtractPathsTest(unittest.TestCase):
  def test_extracts_and_dedupes(self):
    text = (
        "Write `deliverables/report.pdf` and results.xlsx. "
        "Again deliverables/report.pdf. See https://example.com/spec.pdf "
        "and ./notes.md, plus drawing.dxf."
    )
    paths = checks.extract_deliverable_paths(text)
    self.assertIn("deliverables/report.pdf", paths)
    self.assertIn("results.xlsx", paths)
    self.assertIn("notes.md", paths)
    self.assertIn("drawing.dxf", paths)
    self.assertEqual(paths.count("deliverables/report.pdf"), 1)
    self.assertFalse(any("example.com" in p for p in paths))

  def test_limit(self):
    text = " ".join(f"file{i}.pdf" for i in range(60))
    self.assertEqual(len(checks.extract_deliverable_paths(text)), 40)


class ScanTest(unittest.TestCase):
  def test_placeholder_and_broken_number(self):
    issues = checks.scan_text_issues("Load = TODO kN, ratio = NaN")
    self.assertTrue(any("placeholder" in i for i in issues))
    self.assertTrue(any("broken number" in i for i in issues))

  def test_clean_text(self):
    self.assertEqual(checks.scan_text_issues("Load = 120 kN, OK"), [])

  def test_units(self):
    self.assertEqual(
        checks.unit_mentions("120 kN over 3 m at 50 Hz"),
        ["Hz", "kN", "m"],
    )


class AuditScriptTest(unittest.TestCase):
  def test_audit_reports_missing_empty_ok_and_placeholder(self):
    with tempfile.TemporaryDirectory() as tmp:
      with open(os.path.join(tmp, "report.md"), "w") as f:
        f.write("Bearing capacity 250 kPa. TODO check settlement.\n")
      open(os.path.join(tmp, "empty.csv"), "w").close()
      cmd = checks.audit_script(["report.md", "empty.csv", "gone.pdf"])
      out = subprocess.run(
          ["bash", "-c", cmd], cwd=tmp, capture_output=True, text=True,
          timeout=30,
      ).stdout
      self.assertIn("AUDIT OK: report.md", out)
      self.assertIn("AUDIT PLACEHOLDER: report.md", out)
      self.assertIn("AUDIT UNITS: report.md: kPa", out)
      self.assertIn("AUDIT EMPTY: empty.csv", out)
      self.assertIn("AUDIT MISSING: gone.pdf", out)
      self.assertTrue(checks.audit_has_failures(out))

  def test_audit_clean(self):
    with tempfile.TemporaryDirectory() as tmp:
      with open(os.path.join(tmp, "memo.md"), "w") as f:
        f.write("Flow 12 L/s through a 300 mm pipe.\n")
      cmd = checks.audit_script(["memo.md"])
      out = subprocess.run(
          ["bash", "-c", cmd], cwd=tmp, capture_output=True, text=True,
          timeout=30,
      ).stdout
      self.assertIn("AUDIT OK: memo.md", out)
      self.assertFalse(checks.audit_has_failures(out))


if __name__ == "__main__":
  unittest.main()
