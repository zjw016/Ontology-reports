#!/usr/bin/env python3
"""Re-run Ann/SMTP experiments on anonymized Word reports (S001.docx …).

Steps:
  1) Prepare case dir under output/ann-smtp-sxxx
  2) Regenerate Think-on-Graph evidence flows (Neo4j)
  3) Fuse each Sxxx.docx with VLM figure transcripts
  4) Span-score (or full fused eval) against new flows

Usage:
  python scripts/rerun_experiment_anonymized_docx.py --step all
  python scripts/rerun_experiment_anonymized_docx.py --step flows
  python scripts/rerun_experiment_anonymized_docx.py --step fuse --names S001 S002
  python scripts/rerun_experiment_anonymized_docx.py --step score
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CASE = ROOT / "output" / "ann-smtp-sxxx"
DOCX_DIR = ROOT / "data" / "release" / "ann-smtp" / "reports-docx"
SRC_CASE = ROOT / "output" / "ana案件"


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


def prepare_case() -> None:
    CASE.mkdir(parents=True, exist_ok=True)
    (CASE / "fused-reports").mkdir(exist_ok=True)
    (CASE / "evaluations").mkdir(exist_ok=True)
    (CASE / "evaluations" / "evidence-flows" / "tog").mkdir(parents=True, exist_ok=True)
    # rubric
    src_rubric = SRC_CASE / "fact-rubric.json"
    if not src_rubric.is_file():
        raise SystemExit(f"missing rubric: {src_rubric}")
    rubric = json.loads(src_rubric.read_text(encoding="utf-8"))
    # point the rubric at the anonymized case TTL (rebuilt from PCAP)
    ttl_src = ROOT / "data" / "cases" / "ann-smtp" / "ann-smtp.ttl"
    if ttl_src.is_file():
        shutil.copy2(ttl_src, CASE / "BDE983B9E89C.ttl")
        rubric["traffic_ttl"] = str((CASE / "BDE983B9E89C.ttl").resolve())
    (CASE / "fact-rubric.json").write_text(
        json.dumps(rubric, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # optional content layer / ttl pointers stay as in rubric
    print(f"case ready: {CASE}")


def _flow_is_usable(path: Path) -> bool:
    """Keep prior ToG outputs that already have flows (skip empty/error stubs)."""
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return False
    if row.get("error"):
        return False
    return int(row.get("n_flows") or 0) > 0


def regenerate_tog_flows(*, skip_existing: bool = False) -> int:
    from src.agent.config import LLMConfig
    from src.lab.evidence_flow_tog import run_think_on_graph
    from src.lab.neo4j_kb import Neo4jKB

    rubric = json.loads((CASE / "fact-rubric.json").read_text(encoding="utf-8"))
    cfg = LLMConfig.from_env()
    cfg.require()
    out_dir = CASE / "evaluations" / "evidence-flows" / "tog"
    out_dir.mkdir(parents=True, exist_ok=True)

    neo_uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    neo_user = os.environ.get("NEO4J_USER", "neo4j")
    neo_pass = os.environ.get("NEO4J_PASSWORD", "12345678")
    print(f"LLM: {cfg.describe()}")
    print(f"Neo4j: {neo_uri}")
    print(
        f"Regenerating ToG evidence flows … (timeout={os.environ.get('OPENAI_TIMEOUT', '600')}s"
        f", skip_existing={skip_existing})",
        flush=True,
    )

    results: list[dict] = []
    with Neo4jKB(uri=neo_uri, user=neo_user, password=neo_pass) as kb:
        schema = kb.schema_summary()
        print(f"labels={len(schema['labels'])} rels={len(schema['relationships'])}")
        for q in rubric.get("questions") or []:
            idx = int(q["index"])
            text = str(q.get("text") or "")
            official = str(q.get("official_answer") or "")
            out_path_q = out_dir / f"Q{idx}-tog-flow.json"
            print(f"\nQ{idx} {text}", flush=True)
            if skip_existing and out_path_q.is_file() and _flow_is_usable(out_path_q):
                row = json.loads(out_path_q.read_text(encoding="utf-8"))
                results.append(row)
                print(
                    f"  [SKIP] n_flows={row.get('n_flows')} pred={row.get('predicted_answer')!r}",
                    flush=True,
                )
                continue
            t0 = time.time()
            try:
                row = run_think_on_graph(
                    question_text=text,
                    kb=kb,
                    llm_config=cfg,
                    max_depth=4,
                    beam_width=3,
                    official_answer=official,
                )
                row["question_index"] = idx
                row["elapsed_s"] = round(time.time() - t0, 1)
                status = (
                    "OK"
                    if row.get("answer_match")
                    else ("FLOW" if row.get("n_flows") else "FAIL")
                )
                print(
                    f"  [{status}] pred={row.get('predicted_answer')!r}  "
                    f"n_flows={row.get('n_flows')}  {row['elapsed_s']}s",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                row = {
                    "question_index": idx,
                    "question_text": text,
                    "official_answer": official,
                    "error": str(exc),
                    "n_flows": 0,
                    "answer_match": False,
                    "elapsed_s": round(time.time() - t0, 1),
                    "method": "think-on-graph",
                }
                print(f"  FAIL: {exc}", flush=True)
            results.append(row)
            out_path_q.write_text(
                json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    n_ok = sum(1 for r in results if r.get("answer_match"))
    n_flow = sum(1 for r in results if int(r.get("n_flows") or 0) > 0)
    summary = {
        "method": "think-on-graph",
        "case": "ann-smtp-sxxx",
        "n_questions": len(results),
        "answer_match_count": n_ok,
        "flow_found_count": n_flow,
        "results": results,
    }
    out_path = out_dir / "ana-tog-validation.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nanswer_match {n_ok}/{len(results)} | flows {n_flow}/{len(results)}")
    print(f"wrote {out_path}")
    return 0 if n_flow == len(results) else 1


def fuse_docx_reports(*, names: list[str] | None, skip_existing: bool) -> int:
    from src.agent.config import LLMConfig
    from src.lab.report_fusion import build_fused_report_from_docx

    cfg = LLMConfig.from_env()
    cfg.require()
    print(f"LLM(vision): {cfg.describe()}")
    out_dir = CASE / "fused-reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(DOCX_DIR.glob("S*.docx"))
    if names:
        want = set(names)
        files = [p for p in files if p.stem in want]
    if not files:
        raise SystemExit(f"no docx under {DOCX_DIR}")

    ok = fail = 0
    for i, path in enumerate(files, 1):
        sid = path.stem  # S001
        dest = out_dir / f"{sid}-fused-report.json"
        if skip_existing and dest.is_file():
            print(f"[{i}/{len(files)}] skip existing {sid}", flush=True)
            ok += 1
            continue
        print(f"[{i}/{len(files)}] fuse {path.name} …", flush=True)
        t0 = time.time()
        try:
            fused = build_fused_report_from_docx(path, cfg)
            fused["student_id"] = sid
            fused["student_name"] = sid
            fused["source_file"] = path.name
            dest.write_text(json.dumps(fused, ensure_ascii=False, indent=2), encoding="utf-8")
            # also keep a transcripts sidecar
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
                f"{time.time()-t0:.1f}s → {dest.name}",
                flush=True,
            )
            ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL {exc}", flush=True)
            fail += 1
        time.sleep(1.0)
    print(f"fuse done ok={ok} fail={fail}")
    return 0 if fail == 0 else 1


def _ensure_stub_fused_evals(names: list[str] | None) -> None:
    """trial_span_score_students picks students from *-fused-eval.json; create stubs if missing."""
    fused_dir = CASE / "fused-reports"
    eval_dir = CASE / "evaluations"
    eval_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(fused_dir.glob("S*-fused-report.json"))
    if names:
        want = set(names)
        files = [p for p in files if p.stem.replace("-fused-report", "") in want]
    for fp in files:
        sid = fp.stem.replace("-fused-report", "")
        ep = eval_dir / f"{sid}-fused-eval.json"
        if ep.is_file():
            continue
        fused = json.loads(fp.read_text(encoding="utf-8"))
        stub = {
            "schema": "lab-fused-eval-stub/1",
            "student_id": sid,
            "student_name": sid,
            "source_file": fused.get("source_file"),
            "questions": [
                {
                    "index": int(q.get("index") or i),
                    "score_100": 0,
                    "student_answer": (q.get("text_answer") or ""),
                }
                for i, q in enumerate(fused.get("questions") or [], 1)
            ],
            "global_chain": None,
            "note": "stub for span trial; scores filled by trial/full pipeline",
        }
        ep.write_text(json.dumps(stub, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"stub eval: {ep.name}", flush=True)


def run_span_score(*, names: list[str] | None, force: bool) -> int:
    """Run trial_span_score_students against output/ann-smtp-sxxx."""
    import subprocess

    tog = CASE / "evaluations" / "evidence-flows" / "tog" / "ana-tog-validation.json"
    if not tog.is_file():
        raise SystemExit(f"missing ToG summary: {tog}")
    fused_n = len(list((CASE / "fused-reports").glob("S*-fused-report.json")))
    if fused_n == 0:
        raise SystemExit(f"no fused reports under {CASE / 'fused-reports'}")
    _ensure_stub_fused_evals(names)

    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "trial_span_score_students.py"),
        "--case",
        str(CASE),
        "--out-subdir",
        "span-sxxx-release",
        "--no-write-fused",
        "--all",
    ]
    if names:
        # --all with --names: trial uses names filter
        cmd = [c for c in cmd if c != "--all"]
        cmd += ["--names", *names]
    print(f"span-score fused={fused_n} flows={tog}", flush=True)
    print("Running:", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(ROOT))


def run_full_pipeline(*, names: list[str] | None) -> int:
    """Full A_P + A_S path via rerun_full_pipeline."""
    import subprocess

    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "rerun_full_pipeline.py"),
        "--case",
        str(CASE),
        "--fused-dir",
        str(CASE / "fused-reports"),
        "--evaluations-dir",
        str(CASE / "evaluations" / "full-sxxx"),
        "--evidence-flows",
        str(CASE / "evaluations" / "evidence-flows" / "tog" / "ana-tog-validation.json"),
        "--always-regenerate-chain",
        "--force",
        "--no-sync-root",
    ]
    if names:
        cmd += ["--names", *names]
    print("Running:", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(ROOT))


def main() -> int:
    _load_env()
    # Prefer a vision-capable model for fuse if user left a text-only default
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--step",
        choices=["prepare", "flows", "fuse", "score", "full", "all"],
        default="all",
        help="all = flows + fuse + span-score; full = evaluate_fused pipeline",
    )
    ap.add_argument("--names", nargs="*", default=[], help="Subset e.g. S001 S002")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument(
        "--vision-model",
        default="minimax-m3.1-flash",
        help="OPENAI_MODEL for DOCX fuse/VLM (default minimax-m3.1-flash)",
    )
    args = ap.parse_args()

    prepare_case()
    rc = 0
    if args.step in {"flows", "all"}:
        rc = regenerate_tog_flows(skip_existing=args.skip_existing) or rc
    if args.step in {"fuse", "all"}:
        if args.vision_model:
            os.environ["OPENAI_MODEL"] = args.vision_model
        rc = fuse_docx_reports(names=args.names or None, skip_existing=args.skip_existing) or rc
    if args.step in {"score", "all"}:
        rc = run_span_score(names=args.names or None, force=False) or rc
    if args.step == "full":
        rc = run_full_pipeline(names=args.names or None) or rc
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
