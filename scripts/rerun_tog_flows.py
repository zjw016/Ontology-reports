#!/usr/bin/env python
"""Think-on-Graph 证据链重挖（可指定案件目录与输出文件）。

与 ``run_evidence_flow_tog_ana.py`` 的区别：
- 案件目录、输出文件均可通过参数指定，不再硬编码 ``output/ana案件``；
- 默认**不覆盖** ``ana-tog-validation.json``，而是写到带时间戳的新文件，
  避免正在运行的评分批次读到不同的证据链。

用法：
  # 预演：只列出将写入的路径，不调用 LLM
  python scripts/rerun_tog_flows.py --case output/ann-smtp-sxxx --dry-run

  # 正式重跑（写新文件，不覆盖）
  python scripts/rerun_tog_flows.py --case output/ann-smtp-sxxx

  # 明确覆盖旧文件（谨慎：若有评分批次在跑，会导致标准不一致）
  python scripts/rerun_tog_flows.py --case output/ann-smtp-sxxx --overwrite
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description="Think-on-Graph 证据链重挖")
    ap.add_argument("--case", type=Path, required=True, help="案件根目录，如 output/ann-smtp-sxxx")
    ap.add_argument("--ttl", type=Path, default=None, help="案件 TTL（默认在案件目录下自动查找）")
    ap.add_argument("--rubric", type=Path, default=None, help="fact-rubric.json")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="输出目录（默认 <case>/evaluations/evidence-flows/tog）")
    ap.add_argument("--out-name", default=None,
                    help="汇总文件名（默认 ana-tog-validation.<时间戳>.json）")
    ap.add_argument("--overwrite", action="store_true",
                    help="覆盖 ana-tog-validation.json（危险：正在跑的批次会读到新链）")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不调用 LLM")
    ap.add_argument("--only", nargs="*", type=int, default=[], help="只跑指定题号，如 --only 1 3")
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument("--beam-width", type=int, default=3)
    ap.add_argument("--no-reference-procedure", action="store_true",
                    help="跳过链级参考过程生成（仅挖链）")
    args = ap.parse_args()

    case = args.case if args.case.is_absolute() else (ROOT / args.case)
    if not case.is_dir():
        raise SystemExit(f"案件目录不存在: {case}")

    rubric_path = args.rubric or (case / "fact-rubric.json")
    if not rubric_path.exists():
        raise SystemExit(f"缺少 rubric: {rubric_path}")
    rubric = json.loads(rubric_path.read_text(encoding="utf-8"))

    ttl_path = args.ttl
    if ttl_path is None:
        cand = [Path(str(rubric.get("traffic_ttl") or ""))] if rubric.get("traffic_ttl") else []
        cand += sorted(case.glob("*.ttl"))
        ttl_path = next((p for p in cand if p and p.is_file()), None)
    if ttl_path is None or not Path(ttl_path).is_file():
        raise SystemExit(f"找不到案件 TTL: {ttl_path}")

    out_dir = args.out_dir or (case / "evaluations" / "evidence-flows" / "tog")
    out_dir = out_dir if out_dir.is_absolute() else (ROOT / out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.overwrite:
        out_path = out_dir / "ana-tog-validation.json"
    elif args.out_name:
        out_path = out_dir / args.out_name
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"ana-tog-validation.{stamp}.json"

    print(f"case     : {case}")
    print(f"ttl      : {ttl_path}")
    print(f"rubric   : {rubric_path}")
    print(f"out_dir  : {out_dir}")
    print(f"out_file : {out_path}")
    print(f"overwrite: {args.overwrite}")

    questions = rubric.get("questions") or []
    if args.only:
        want = set(args.only)
        questions = [q for q in questions if int(q["index"]) in want]
    print(f"questions: {[int(q['index']) for q in questions]}")

    if args.dry_run:
        print("\n[dry-run] 未调用 LLM。")
        if out_path.exists():
            print(f"[dry-run] 注意：目标文件已存在，正式运行将覆盖 {out_path}")
        return 0

    from src.agent.config import LLMConfig
    from src.lab.evidence_flow_tog import run_think_on_graph
    from src.lab.neo4j_kb import Neo4jKB

    cfg = LLMConfig.from_env()
    cfg.require()
    print(f"LLM      : {cfg.describe()}")

    uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    user = os.environ.get("NEO4J_USER", "neo4j")
    password = os.environ.get("NEO4J_PASSWORD", "12345678")
    print(f"Neo4j    : {uri}")

    if out_path.exists() and args.overwrite:
        bak = out_path.with_suffix(f".bak_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        shutil.copy2(out_path, bak)
        print(f"[backup] {bak}")

    results: list[dict] = []
    with Neo4jKB(uri=uri, user=user, password=password) as kb:
        schema = kb.schema_summary()
        print(f"labels={len(schema['labels'])} rels={len(schema['relationships'])}")
        missing = [lab for lab in ("Email", "DocxArtifact", "SmtpSession") if lab not in schema["labels"]]
        if missing:
            print(f"\n[WARN] 图里缺少标签 {missing} —— 当前 Neo4j 可能不是本案件的实例图。")
            print("       请先导入对应案件的 TTL 再运行。")

        for q in questions:
            idx = int(q["index"])
            text = str(q.get("text") or "")
            official = str(q.get("official_answer") or "")
            print(f"\nQ{idx} {text}", flush=True)
            t0 = time.time()
            try:
                row = run_think_on_graph(
                    question_text=text,
                    kb=kb,
                    llm_config=cfg,
                    max_depth=args.max_depth,
                    beam_width=args.beam_width,
                    official_answer=official,
                    generate_reference_steps=not args.no_reference_procedure,
                )
                row["question_index"] = idx
                row["elapsed_s"] = round(time.time() - t0, 1)
                status = "OK" if row.get("answer_match") else ("FLOW" if row.get("n_flows") else "FAIL")
                print(
                    f"  [{status}] pred={row.get('predicted_answer')!r}  "
                    f"n_flows={row.get('n_flows')}  {row['elapsed_s']}s",
                    flush=True,
                )
                for i, fl in enumerate((row.get("flows") or [])[:2], 1):
                    print(f"  pi{i}: {str(fl.get('chain'))[:200]}", flush=True)
            except Exception as exc:  # noqa: BLE001
                row = {
                    "question_index": idx,
                    "question_text": text,
                    "official_answer": official,
                    "error": str(exc)[:500],
                    "n_flows": 0,
                    "answer_match": False,
                    "elapsed_s": round(time.time() - t0, 1),
                    "method": "think-on-graph",
                }
                print(f"  FAIL: {exc}", flush=True)
            results.append(row)
            (out_dir / f"Q{idx}-tog-flow.{out_path.stem.split('.')[-1]}.json").write_text(
                json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    n_ok = sum(1 for r in results if r.get("answer_match"))
    n_flow = sum(1 for r in results if int(r.get("n_flows") or 0) > 0)
    summary = {
        "method": "think-on-graph",
        "case": case.name,
        "source_tog": str(out_path),
        "n_questions": len(results),
        "answer_match_count": n_ok,
        "flow_found_count": n_flow,
        "results": results,
    }
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + "=" * 72)
    print(f"答案命中 {n_ok}/{len(results)}  |  至少一条证据流 {n_flow}/{len(results)}")
    print(f"写入 {out_path}")
    return 0 if n_flow == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
