#!/usr/bin/env python3
"""Fail-closed zero-dependency verifier for the certmaxsim v1.0.0 release package.

Default mode verifies:
  1. Exact SHA-256 of lean/ExactMaxSimInt8.lean against repro/receipts/lean_verification_receipt.json.
  2. Static code hygiene (zero sorry/admit/native_decide/custom axiom/unsafe/extern/implemented_by).
  3. Presence of all 20 #print axioms directives.
  4. Exactness invariants in repro/receipts/v48_results_summary.json (0 violations, 0 diffs, 0 tie failures).
  5. Three mandatory failing negative controls (synthetic sorry, SHA mismatch, non-standard axiom).

Passing --lean /path/to/lean additionally elaborates lean/ExactMaxSimInt8.lean live with Lean 4.37.0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
FORBIDDEN_CODE_PATTERNS = [
    ("sorry", re.compile(r"\bsorry\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("native_decide", re.compile(r"\bnative_decide\b")),
    ("custom_axiom", re.compile(r"^\s*axiom\b", re.M)),
    ("unsafe", re.compile(r"^\s*unsafe\b", re.M)),
    ("implemented_by", re.compile(r"\bimplemented_by\b")),
    ("extern", re.compile(r"@\[[^\]]*\bextern\b")),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_lean_comments(src: str) -> str:
    out: list[str] = []
    i = 0
    n = len(src)
    depth = 0
    in_line = False
    while i < n:
        if in_line:
            if src[i] == "\n":
                in_line = False
                out.append("\n")
            i += 1
            continue
        if depth > 0:
            if i + 1 < n and src[i : i + 2] == "/-":
                depth += 1
                i += 2
            elif i + 1 < n and src[i : i + 2] == "-/":
                depth -= 1
                i += 2
            else:
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if i + 1 < n and src[i : i + 2] == "/-":
            depth = 1
            i += 2
        elif i + 1 < n and src[i : i + 2] == "--":
            in_line = True
            i += 2
        else:
            out.append(src[i])
            i += 1
    return "".join(out)


def find_forbidden_tokens(src: str) -> list[str]:
    code = strip_lean_comments(src)
    return [name for name, pat in FORBIDDEN_CODE_PATTERNS if pat.search(code)]


def parse_axiom_output(output: str) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for ln in output.splitlines():
        m = re.match(r"^'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]\s*$", ln.strip())
        if m:
            found[m.group(1)] = {x.strip() for x in m.group(2).split(",") if x.strip()}
        else:
            m0 = re.match(r"^'([^']+)'\s+does not depend on any axioms\s*$", ln.strip())
            if m0:
                found[m0.group(1)] = set()
    return found


def run_negative_controls(expected_sha: str) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if "sorry" not in find_forbidden_tokens("theorem fake : True := by sorry\n"):
        errs.append("negative control 1 failed: injected sorry not caught")
    if hashlib.sha256(b"corrupted").hexdigest() == expected_sha:
        errs.append("negative control 2 failed: corrupted SHA matched")
    parsed = parse_axiom_output("'T' depends on axioms: [propext, Lean.ofReduceBool]")
    if parsed.get("T", set()) <= ALLOWED_AXIOMS:
        errs.append("negative control 3 failed: non-standard axiom accepted")
    return (len(errs) == 0), errs


def main() -> int:
    ap = argparse.ArgumentParser(description="Fail-closed verifier for certmaxsim v1.0.0")
    ap.add_argument("--lean", type=Path, default=None, help="Optional path to lean 4.37.0 binary for live elaboration")
    args = ap.parse_args()

    repro_dir = Path(__file__).resolve().parent
    pkg_dir = repro_dir.parent
    lean_path = pkg_dir / "lean" / "ExactMaxSimInt8.lean"
    lean_rcpt_path = repro_dir / "receipts" / "lean_verification_receipt.json"
    v48_path = repro_dir / "receipts" / "v48_results_summary.json"

    failures: list[str] = []
    for req in (lean_path, lean_rcpt_path, v48_path):
        if not req.is_file():
            failures.append(f"missing required file: {req}")
    if failures:
        print(json.dumps({"verdict": "FAIL", "failures": failures}, indent=2))
        return 1

    lean_rcpt = json.loads(lean_rcpt_path.read_text(encoding="utf-8"))
    v48 = json.loads(v48_path.read_text(encoding="utf-8"))

    actual_sha = sha256_file(lean_path)
    expected_sha = lean_rcpt.get("module_sha256", "")
    if actual_sha != expected_sha:
        failures.append(f"Lean SHA-256 mismatch: actual={actual_sha} expected={expected_sha}")

    src = lean_path.read_text(encoding="utf-8")
    forb = find_forbidden_tokens(src)
    if forb:
        failures.append(f"forbidden Lean tokens: {forb}")

    pa_count = len(re.findall(r"^#print axioms\b", src, re.M))
    if pa_count != 20:
        failures.append(f"expected 20 #print axioms directives, found {pa_count}")

    if lean_rcpt.get("verdict") != "PASS" or lean_rcpt.get("exit_code") != 0:
        failures.append("lean_verification_receipt.json verdict is not PASS / exit_code 0")
    if lean_rcpt.get("nonstandard_axioms"):
        failures.append("lean_verification_receipt.json reports nonstandard axioms")

    if v48.get("bound_violations") != 0 or v48.get("bitwise_topk_diffs") != 0 or v48.get("tieset_failures") != 0:
        failures.append("v48_results_summary.json reports non-zero exactness failures")
    if v48.get("primary_certified_backend") != "cpu_avx2_1t":
        failures.append("unexpected primary_certified_backend")

    neg_ok, neg_errs = run_negative_controls(expected_sha)
    failures.extend(neg_errs)

    live_replay = False
    live_audited = 0
    if args.lean is not None:
        live_replay = True
        proc = subprocess.run([str(args.lean), str(lean_path)], capture_output=True, text=True, timeout=300)
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 0:
            failures.append(f"lean exited {proc.returncode}: {combined[-400:]}")
        ax_map = parse_axiom_output(combined)
        if len(ax_map) != 20:
            failures.append(f"expected 20 live #print axioms lines, found {len(ax_map)}")
        for thm, axs in ax_map.items():
            bad = sorted(axs - ALLOWED_AXIOMS)
            if bad:
                failures.append(f"nonstandard axioms on {thm}: {bad}")
        live_audited = len(ax_map)

    verdict = "FAIL" if failures else ("PASS_STATIC_AND_LIVE_LEAN" if live_replay else "PASS_STATIC_AND_RECORDED")
    print(
        json.dumps(
            {
                "lean_module_sha256": actual_sha,
                "print_axioms_directives": pa_count,
                "v48_query_evaluations": v48.get("total_query_evaluations"),
                "negative_controls_passed": neg_ok,
                "live_lean_replay_performed": live_replay,
                "live_lean_audited_theorems": live_audited,
                "failures": failures,
                "verdict": verdict,
            },
            indent=2,
        )
    )
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
