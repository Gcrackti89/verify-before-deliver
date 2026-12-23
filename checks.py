"""Deterministic deliverable checks for the verify-before-deliver harness.

These checks run without a model: they extract the deliverable paths named in
the task and plan, generate a small audit script that runs inside the task
container, and scan deliverable text for placeholders and broken numbers.
The model verifier then judges engineering correctness on top of facts the
audit established, instead of spending its turns rediscovering missing files.
"""

import json
import re

# File extensions that count as engineering deliverables or inputs worth
# checking for existence. Deliberately excludes source-code extensions the
# worker may create as scratch (py, js, sh) unless they are named as paths.
DELIVERABLE_EXTS = (
    "pdf", "docx", "xlsx", "csv", "md", "txt", "json", "yaml", "yml",
    "dxf", "dwg", "ifc", "png", "jpg", "jpeg", "svg", "html", "pptx",
    "zip", "step", "stp", "iges", "igs", "sat", "rfa", "nwd",
)

_PATH_RE = re.compile(
    r"(?<![\w.-])((?:/?[\w.-]+/)*[\w.-]+\.(?:"
    + "|".join(DELIVERABLE_EXTS)
    + r"))(?![\w-])",
    re.IGNORECASE,
)

_PLACEHOLDER_RE = re.compile(
    r"\b(TODO|TBD|FIXME|XXX|lorem ipsum|placeholder|insert .{0,30} here|"
    r"to be (?:determined|completed|filled)|n/a - pending)\b",
    re.IGNORECASE,
)
_BROKEN_NUMBER_RE = re.compile(r"(?<![\w.])(NaN|nan|inf|-inf|Infinity)(?![\w])")
_UNIT_RE = re.compile(
    r"\b(kN|MN|N|kPa|MPa|GPa|Pa|mm|cm|m|km|in|ft|kg|t|kW|MW|W|kVA|MVA|"
    r"A|V|kV|Hz|rpm|L/s|m3/s|m2|m3|mm2|degC|K)\b"
)


def extract_deliverable_paths(*texts, limit=40):
  """Extracts candidate deliverable paths named in task/plan text.

  Args:
    *texts: Task instruction, plan, and summary strings.
    limit: Maximum number of paths to return.

  Returns:
    Deduplicated paths in first-seen order, with markdown punctuation and
    leading ``./`` stripped. URLs are excluded.
  """
  seen, out = set(), []
  for text in texts:
    if not text:
      continue
    for match in _PATH_RE.finditer(text):
      path = match.group(1).strip("`'\"),;:")
      before = text[max(0, match.start() - 12):match.start()]
      if ("://" in path or re.search(r"https?:/+$", before)
          or path.startswith("www.")):
        continue
      if path.startswith("./"):
        path = path[2:]
      # A bare filename mentioned in prose (e.g. "the report.pdf template")
      # is still worth an existence check; keep it.
      if path not in seen:
        seen.add(path)
        out.append(path)
        if len(out) >= limit:
          return out
  return out


def scan_text_issues(text):
  """Scans deliverable text for placeholders and broken numbers.

  Args:
    text: Deliverable content as text.

  Returns:
    A list of short issue strings; empty when nothing suspicious is found.
  """
  issues = []
  for match in _PLACEHOLDER_RE.finditer(text or ""):
    issues.append(f"placeholder text: {match.group(0)!r}")
    if len(issues) >= 5:
      break
  for match in _BROKEN_NUMBER_RE.finditer(text or ""):
    issues.append(f"broken number: {match.group(0)!r}")
    if len(issues) >= 10:
      break
  return issues


def unit_mentions(text):
  """Returns the set of engineering units mentioned in text.

  A deliverable that states results with no units at all is a common
  failure mode; the verifier is told which units the audit found.
  """
  return sorted(set(_UNIT_RE.findall(text or "")))


def audit_script(paths):
  """Builds a Python script that audits deliverables in the task container.

  The script prints one line per path: MISSING, EMPTY, or OK with byte size,
  plus placeholder/broken-number findings for text-like files and the units
  found. It uses only the standard library and never modifies files.

  Args:
    paths: Candidate deliverable paths (relative to the task workdir or
      absolute).

  Returns:
    A bash command string running the audit with python3.
  """
  payload = json.dumps(list(paths))
  script = (
      "import json, os, re, sys\n"
      f"paths = json.loads({payload!r})\n"
      "ph = re.compile(r'\\b(TODO|TBD|FIXME|XXX|lorem ipsum|placeholder)\\b', re.I)\n"
      "bad = re.compile(r'(?<![\\w.])(NaN|nan|inf|-inf|Infinity)(?![\\w])')\n"
      "unit = re.compile(r'\\b(kN|MN|kPa|MPa|GPa|mm|cm|kg|kW|MW|kVA|MVA|kV|Hz|L/s|m3/s|m2|m3|mm2)\\b')\n"
      "text_exts = {'.md', '.txt', '.csv', '.json', '.yaml', '.yml', '.html', '.svg'}\n"
      "if not paths:\n"
      "    print('AUDIT: no deliverable paths named in task/plan')\n"
      "for p in paths:\n"
      "    if not os.path.exists(p):\n"
      "        print(f'AUDIT MISSING: {p}')\n"
      "        continue\n"
      "    size = os.path.getsize(p)\n"
      "    if size == 0:\n"
      "        print(f'AUDIT EMPTY: {p}')\n"
      "        continue\n"
      "    print(f'AUDIT OK: {p} ({size} bytes)')\n"
      "    if os.path.splitext(p)[1].lower() in text_exts and size <= 2000000:\n"
      "        try:\n"
      "            t = open(p, encoding='utf-8', errors='replace').read()\n"
      "        except OSError as e:\n"
      "            print(f'AUDIT UNREADABLE: {p}: {e}')\n"
      "            continue\n"
      "        for m in list(ph.finditer(t))[:5]:\n"
      "            print(f'AUDIT PLACEHOLDER: {p}: {m.group(0)!r}')\n"
      "        for m in list(bad.finditer(t))[:5]:\n"
      "            print(f'AUDIT BROKEN-NUMBER: {p}: {m.group(0)!r}')\n"
      "        units = sorted(set(unit.findall(t)))\n"
      "        print(f'AUDIT UNITS: {p}: {\", \".join(units) if units else \"none found\"}')\n"
  )
  return "python3 - <<'PLE_AUDIT_EOF'\n" + script + "PLE_AUDIT_EOF"


def audit_has_failures(audit_output):
  """Returns True when audit output contains a hard failure line."""
  return any(
      marker in (audit_output or "")
      for marker in ("AUDIT MISSING", "AUDIT EMPTY", "AUDIT PLACEHOLDER",
                     "AUDIT BROKEN-NUMBER", "AUDIT UNREADABLE")
  )
