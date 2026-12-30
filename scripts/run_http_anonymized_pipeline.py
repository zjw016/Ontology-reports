#!/usr/bin/env python3
"""Run the current full OKGM pipeline on the anonymized HTTP pilot reports.

Steps:
  prepare  copy case assets (TTL/rubric/evidence flows) into output/http-lab-sxxx
  fuse     Word → VLM screenshot transcripts + fused report JSON (S001…S015)
  full     A_P (global process chain) + A_S (evidence-flow coverage scoring; formal)
  package  export text-only anonymized reports / evaluations under data/release/http-lab

Usage:
  python scripts/run_http_anonymized_pipeline.py --step all
  python scripts/run_http_anonymized_pipeline.py --step fuse --names S001
  python scripts/run_http_anonymized_pipeline.py --step full --names S001
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SRC_CASE = ROOT / "output" / "HTTP实验"
CASE = ROOT / "output" / "http-lab-sxxx"
DOCX_DIR = ROOT / "data" / "release" / "http-lab" / "reports-docx"
RELEASE_DIR = ROOT / "data" / "release" / "http-lab"


def _load_env() -> None:
    for env_file in (ROOT / ".env", ROOT / "okgm-langgraph" / ".env"):
        if not env_file.is_file():
            continue
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


def prepare_case(*, force: bool = False) -> None:
    CASE.mkdir(parents=True, exist_ok=True)
    (CASE / "fused-reports").mkdir(exist_ok=True)
    (CASE / "evaluations" / "evidence-flows" / "tog").mkdir(parents=True, exist_ok=True)

    for name in ("http-lab.ttl", "content-layer.json", "http-lab.app-layer-events.json"):
        src = SRC_CASE / name
        dst = CASE / name
        if src.is_file() and (force or not dst.exists()):
            shutil.copy2(src, dst)

    src_tog = SRC_CASE / "evaluations" / "evidence-flows" / "tog"
    dst_tog = CASE / "evaluations" / "evidence-flows" / "tog"
    for fp in sorted(src_tog.glob("*.json")):
        if fp.name.startswith("_bak") or fp.name.startswith("_smoke"):
            continue
        shutil.copy2(fp, dst_tog / fp.name)

    rubric = json.loads((SRC_CASE / "fact-rubric.json").read_text(encoding="utf-8"))
    rubric["traffic_ttl"] = str((CASE / "http-lab.ttl").resolve())
    rubric["evidence_flows_path"] = str(
        (dst_tog / "http-tog-validation.json").resolve()
    )
    (CASE / "fact-rubric.json").write_text(
        json.dumps(rubric, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"case ready: {CASE}")


def fuse_docx_reports(*, names: list[str] | None, skip_existing: bool, force: bool) -> int:
    from src.agent.config import LLMConfig
    from src.lab.report_fusion import build_fused_report_from_docx

    cfg = LLMConfig.from_env()
    cfg.require()
    print(f"LLM(vision): {cfg.describe()}", flush=True)
    out_dir = CASE / "fused-reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in DOCX_DIR.glob("S*.docx") if not p.name.startswith("~$"))
    if names:
        want = set(names)
        files = [p for p in files if p.stem in want]
    if not files:
        raise SystemExit(f"no docx under {DOCX_DIR}")

    ok = fail = skipped = 0
    for i, path in enumerate(files, 1):
        sid = path.stem
        dest = out_dir / f"{sid}-fused-report.json"
        if skip_existing and dest.is_file() and not force:
            print(f"[{i}/{len(files)}] skip existing {sid}", flush=True)
            skipped += 1
            continue
        print(f"[{i}/{len(files)}] fuse {path.name} …", flush=True)
        t0 = time.time()
        try:
            fused = build_fused_report_from_docx(path, cfg)
            fused["student_id"] = sid
            fused["student_name"] = sid
            fused["source_file"] = str(path.resolve())
            dest.write_text(json.dumps(fused, ensure_ascii=False, indent=2), encoding="utf-8")
            (out_dir / f"{sid}-transcripts.json").write_text(
                json.dumps(
                    {
                        "source_file": path.name,
                        "figure_transcripts": fused.get("figure_transcripts") or [],
                        "fused_text_length": len(str(fused.get("fused_document_text") or "")),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(
                f"  OK images={fused.get('image_count')} "
                f"transcripts={fused.get('figures_transcribed')} "
                f"text_len={len(str(fused.get('fused_document_text') or ''))} "
                f"{time.time()-t0:.1f}s → {dest.name}",
                flush=True,
            )
            ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL {exc}", flush=True)
            fail += 1
        time.sleep(0.5)
    print(f"fuse done ok={ok} skipped={skipped} fail={fail}")
    return 0 if fail == 0 else 1


def run_full_pipeline(*, names: list[str] | None, skip_existing: bool = False) -> int:
    ev_dir = CASE / "evaluations"
    ev_dir.mkdir(parents=True, exist_ok=True)
    log_path = ev_dir / "rerun_formal.log"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "rerun_full_pipeline.py"),
        "--case",
        str(CASE),
        "--fused-dir",
        str(CASE / "fused-reports"),
        "--evaluations-dir",
        str(ev_dir),
        "--evidence-flows",
        str(CASE / "evaluations" / "evidence-flows" / "tog" / "http-tog-validation.json"),
        "--always-regenerate-chain",
        "--no-sync-root",
        "--log-file",
        str(log_path),
        "--cooldown",
        "1",
    ]
    if skip_existing:
        cmd.append("--skip-existing")
    else:
        cmd.append("--force")
    if names:
        cmd += ["--names", *names]
    print("Running:", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(ROOT))


def package_release() -> int:
    """Emit text-only reports and anonymized evals under data/release/http-lab."""
    from scripts.anonymize_dataset_for_release import (
        _anonymize_obj,
        _to_text_only_report,
        _write_json,
    )

    private_map_path = ROOT / "data" / "private" / "http_name_map.json"
    raw = json.loads(private_map_path.read_text(encoding="utf-8"))
    mapping = {sid: sid for sid in (raw.get("id_to_name") or {}).keys()}

    text_dir = RELEASE_DIR / "reports-text"
    eval_out = RELEASE_DIR / "evaluations"
    for d in (text_dir, eval_out):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    n_reports = 0
    for src in sorted((CASE / "fused-reports").glob("S*-fused-report.json")):
        sid = src.name.replace("-fused-report.json", "")
        data = json.loads(src.read_text(encoding="utf-8"))
        anon = _anonymize_obj(data, mapping, subject_id=sid)
        text = _to_text_only_report(anon, sid)
        _write_json(text_dir / f"{sid}-report-text.json", text)
        n_reports += 1

    n_evals = 0
    for src in sorted((CASE / "evaluations").glob("S*-fused-eval.json")):
        sid = src.name.replace("-fused-eval.json", "")
        data = json.loads(src.read_text(encoding="utf-8"))
        anon = _anonymize_obj(data, mapping, subject_id=sid)
        _write_json(eval_out / f"{sid}-fused-eval.json", anon)
        n_evals += 1

    manifest = {
        "case": "http-lab",
        "n_students": len(mapping),
        "n_text_reports": n_reports,
        "n_fused_evals": n_evals,
        "text_only": True,
        "release_dir": str(RELEASE_DIR.relative_to(ROOT)).replace("\\", "/"),
    }
    _write_json(RELEASE_DIR / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    _load_env()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--step",
        choices=["prepare", "fuse", "full", "package", "all"],
        default="all",
    )
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.step in {"prepare", "all"}:
        prepare_case()
    rc = 0
    if args.step in {"fuse", "all"}:
        rc = fuse_docx_reports(
            names=args.names or None,
            skip_existing=args.skip_existing or args.step == "all",
            force=args.force,
        ) or rc
    if args.step in {"full", "all"}:
        rc = run_full_pipeline(
            names=args.names or None,
            skip_existing=args.skip_existing,
        ) or rc
    if args.step in {"package", "all"}:
        rc = package_release() or rc
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
