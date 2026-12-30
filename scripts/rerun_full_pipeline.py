#!/usr/bin/env python
"""完整配置 74 份重跑（VLM + Agent 2 + 形式化 Agent 3 路径）。

- 入口：evaluate_fused_from_paths
- 默认会写 evaluations/{name}-fused-eval.json
- 已有全局过程链（v2-global-chain 等）→ 复用 Γ，仅重跑 Agent 3 覆盖计分
- 无有效全局链 → 完整抽链 + 计分
- 跑批限流：每名完成后 sleep --cooldown
- 429 后 sleep --retry-after-sec，最多 --max-retries 次
- --force 强删旧结果
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _is_retryable(exc: BaseException) -> bool:
    msg = str(exc)
    low = msg.lower()
    return (
        ("429" in msg)
        or ("rate_limit" in low)
        or ("Token Plan" in msg)
        or ("connection error" in low)
        or ("apiconnectionerror" in low)
        or ("timeout" in low)
        or ("temporarily unavailable" in low)
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="完整配置 74 份重跑（形式化 Agent 3）")
    ap.add_argument("--case", type=Path, default=ROOT / "output" / "ana案件")
    ap.add_argument("--evaluations-dir", type=Path, default=None,
                    help="评估输出目录（默认 case/evaluations）")
    ap.add_argument(
        "--chain-source-dirs",
        type=Path,
        nargs="*",
        default=None,
        help="复用过程链时查找 fused-eval 的目录（默认 v2-global-chain + evaluations 根）",
    )
    ap.add_argument(
        "--always-regenerate-chain",
        action="store_true",
        help="强制全部重新生成过程链（忽略已有 global_chain）",
    )
    ap.add_argument("--fused-dir", type=Path, default=None,
                    help="融合报告目录（默认 case/fused-reports）")
    ap.add_argument("--rubric", type=Path, default=None,
                    help="fact-rubric.json（默认 case/fact-rubric.json）")
    ap.add_argument("--names", nargs="*", default=[],
                    help="仅指定学生（无 = 全部）")
    ap.add_argument("--force", action="store_true", help="强删旧结果后重跑")
    ap.add_argument("--skip-existing", action="store_true", help="跳过已有结果")
    ap.add_argument("--cooldown", type=float, default=3.0, help="每名学生完成后冷却秒数")
    ap.add_argument("--retry-after-sec", type=int, default=60, help="429 后 sleep 秒数")
    ap.add_argument("--max-retries", type=int, default=5, help="单学生最大重试次数")
    ap.add_argument("--log-file", type=Path, default=None)
    ap.add_argument("--use-global-chain", dest="use_global_chain",
                    action="store_true", default=True,
                    help="Agent 1 一次抽全局过程链（v2，默认 True）")
    ap.add_argument("--no-global-chain", dest="use_global_chain",
                    action="store_false",
                    help="回退到逐题抽（v1，对照组用）")
    ap.add_argument(
        "--no-semantic-process-chain",
        dest="use_semantic_process_chain",
        action="store_false",
        default=True,
        help="关闭语义 uses/produces 抽链，回退到 L0–L5 直接抽全局链",
    )
    ap.add_argument(
        "--evidence-flows",
        type=Path,
        default=None,
        help="QAEFM 证据流 JSON（默认自动在 case/evaluations/evidence-flows 查找）",
    )
    ap.add_argument(
        "--no-sync-root",
        action="store_true",
        help="不把结果同步写回 case/evaluations 根（跨模型子目录跑批时必须开）",
    )
    args = ap.parse_args()

    from src.agent.config import LLMConfig
    from src.lab.evaluate_fused_report import (
        evaluate_fused_from_paths,
        extract_reusable_chain_bundle,
        find_chain_source_eval,
    )

    case = args.case.resolve()
    default_eval_dir = case / "evaluations"
    eval_dir = (args.evaluations_dir or default_eval_dir).resolve()
    chain_dirs = args.chain_source_dirs
    if chain_dirs is None:
        # 输出目录优先（较新）；v2-global-chain 作历史兜底
        chain_dirs = [
            eval_dir,
            case / "evaluations" / "v2-global-chain",
        ]
    else:
        chain_dirs = [p.resolve() for p in chain_dirs]
    fused_dir = (args.fused_dir or case / "fused-reports").resolve()
    rubric_path = (args.rubric or case / "fact-rubric.json").resolve()
    if not rubric_path.exists():
        raise SystemExit(f"找不到 rubric: {rubric_path}")

    rubric = json.loads(rubric_path.read_text(encoding="utf-8"))
    ttl_from_rubric = str(rubric.get("traffic_ttl") or "").strip()
    ttl_candidates = [
        Path(ttl_from_rubric) if ttl_from_rubric else None,
        case / "http-lab.ttl",
        case / "BDE983B9E89C.ttl",
        *sorted(case.glob("*.ttl")),
    ]
    ttl_file = next((p for p in ttl_candidates if p and Path(p).is_file()), None)
    if ttl_file is None:
        raise SystemExit(f"找不到案件 TTL（rubric.traffic_ttl 或 case/*.ttl）: {case}")
    ttl_path = str(Path(ttl_file).resolve())

    cfg = LLMConfig.from_env()
    cfg.require()
    print(f"LLM ready: {cfg.model}")
    print(f"TTL: {ttl_path}")
    print(f"Agent 1 模式: {'v2 全局过程链' if args.use_global_chain else 'v1 逐题抽'}")
    print(f"输出目录: {eval_dir}")
    print(f"过程链复用查找: {[str(d) for d in chain_dirs]}")
    if args.always_regenerate_chain:
        print("过程链: 强制全部重新生成")
    else:
        print("过程链: 已有 global_chain 则复用，否则重新生成")
    if args.use_global_chain:
        print(
            "过程链来源: "
            + (
                "语义 operates_on/obtains → uses/produces"
                if args.use_semantic_process_chain
                else "L0–L5 直接抽"
            )
        )

    inputs = sorted(fused_dir.glob("*-fused-report.json"))
    if args.names:
        want = set(args.names)
        inputs = [p for p in inputs if p.stem.replace("-fused-report", "") in want]

    # 先缓存可复用 Γ，再 --force 删输出（避免 eval 根目录被删后丢失链）
    chain_cache: dict[str, tuple[dict[str, Any] | None, Path | None]] = {}
    if not args.always_regenerate_chain and args.use_global_chain:
        for path in inputs:
            stem = path.stem.replace("-fused-report", "")
            src = find_chain_source_eval(stem, *chain_dirs)
            bundle = None
            if src is not None:
                try:
                    src_data = json.loads(src.read_text(encoding="utf-8"))
                    bundle = extract_reusable_chain_bundle(src_data)
                except (OSError, json.JSONDecodeError):
                    bundle = None
                    src = None
            chain_cache[stem] = (bundle, src)
        n_reuse = sum(1 for b, _ in chain_cache.values() if b)
        print(f"过程链缓存: {n_reuse}/{len(inputs)} 可复用, {len(inputs) - n_reuse} 需重抽")

    if args.force and eval_dir.is_dir():
        # 有 --names 时只删目标学生，避免误清整目录
        targets = {
            p.stem.replace("-fused-report", "") + "-fused-eval.json" for p in inputs
        }
        removed = 0
        for p in eval_dir.glob("*-fused-eval.json"):
            if args.names and p.name not in targets:
                continue
            try:
                p.unlink()
                removed += 1
            except OSError as exc:
                print(f"  强删 {p.name} 失败: {exc}")
        scope = f"仅 {len(targets)} 名目标" if args.names else "全部"
        print(f"--force：{scope}，自 {eval_dir} 删除 {removed} 个 JSON")

    print(f"共 {len(inputs)} 份 → {eval_dir}")

    log_path = args.log_file or (eval_dir / "rerun_formal.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("a", encoding="utf-8")
    log_f.write(
        f"\n--- 完整配置重跑 {datetime.now().isoformat(timespec='seconds')} "
        f"ttl={ttl_path} n={len(inputs)} ---\n"
    )
    log_f.flush()

    failed: list[str] = []
    skipped = 0
    reused_chain = 0
    regen_chain = 0
    for i, path in enumerate(inputs, 1):
        stem = path.stem.replace("-fused-report", "")
        out_json = eval_dir / f"{stem}-fused-eval.json"
        if args.skip_existing and out_json.exists():
            try:
                data = json.loads(out_json.read_text(encoding="utf-8"))
                if (data.get("summary") or {}).get("total_score_100") is not None:
                    skipped += 1
                    print(f"[{i}/{len(inputs)}] {stem} SKIP")
                    continue
            except json.JSONDecodeError:
                pass

        chain_bundle = None
        chain_source: Path | None = None
        if not args.always_regenerate_chain and args.use_global_chain:
            chain_bundle, chain_source = chain_cache.get(stem, (None, None))

        mode_tag = "reuse-Γ" if chain_bundle else "full"
        if chain_bundle:
            reused_chain += 1
        else:
            regen_chain += 1
        print(f"[{i}/{len(inputs)}] {stem} [{mode_tag}] ...", flush=True)
        t0 = time.time()
        last_exc: BaseException | None = None
        for attempt in range(1, args.max_retries + 1):
            try:
                result = evaluate_fused_from_paths(
                    fused_path=path,
                    rubric_path=rubric_path,
                    ttl_path=ttl_path,                    llm_config=cfg,
                    use_verifiability=False,
                    use_formal_scoring=True,
                    use_global_chain=args.use_global_chain,
                    use_semantic_process_chain=args.use_semantic_process_chain,
                    process_score_mode="evidence_flow_max_coverage",
                    evidence_flows_path=(
                        str(args.evidence_flows) if args.evidence_flows else None
                    ),
                    reuse_chain_bundle=chain_bundle,
                    reuse_chain_source=chain_source,
                )
                out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                s = result.get("summary") or {}
                elapsed = time.time() - t0
                chain_note = f"chain={'reuse' if chain_bundle else 'regen'}"
                line = (
                    f"  → total {s.get('total_score_100', 0):.1f} | "
                    f"答 {s.get('answers_correct', 0)}/{s.get('questions', 8)} | "
                    f"process {s.get('components', {}).get('process_rate', 0):.2f} | "
                    f"{chain_note} | {elapsed:.0f}s"
                )
                print(line, flush=True)
                log_f.write(f"[{i}/{len(inputs)}] {stem} OK | {line}\n")
                log_f.flush()
                # 同步到 evaluations/ 根（让前端 Django aggregator 立即看到新数据）
                if not args.no_sync_root:
                    try:
                        sync_dst = case / "evaluations" / out_json.name
                        if sync_dst.resolve() != out_json.resolve():
                            sync_dst.write_text(
                                json.dumps(result, ensure_ascii=False, indent=2),
                                encoding="utf-8",
                            )
                    except Exception as exc:
                        print(f"  [sync_root] {stem} skip: {exc}", flush=True)
                break
            except Exception as exc:
                last_exc = exc
                if _is_retryable(exc) and attempt < args.max_retries:
                    wait = args.retry_after_sec
                    print(
                        f"  [retry] attempt {attempt}/{args.max_retries} "
                        f"({type(exc).__name__}: {exc}) → sleep {wait}s",
                        flush=True,
                    )
                    time.sleep(wait)
                    continue
                break
        else:
            last_exc = RuntimeError("max retries exceeded")

        if last_exc is not None:
            print(f"  FAIL: {last_exc}", flush=True)
            failed.append(stem)
            log_f.write(f"[{i}/{len(inputs)}] {stem} FAIL | {last_exc}\n")
            log_f.flush()

        if args.cooldown > 0:
            time.sleep(args.cooldown)

    log_f.write(
        f"--- done: {len(inputs) - skipped - len(failed)} 新算, {skipped} skip, "
        f"{len(failed)} fail, reuse_Γ={reused_chain}, regen_Γ={regen_chain} ---\n"
    )
    log_f.close()
    print(
        f"\n完成: 新算 {len(inputs) - skipped - len(failed)} | 跳过 {skipped} | 失败 {len(failed)} | "
        f"复用链 {reused_chain} | 重抽链 {regen_chain}"
    )
    if failed:
        print("失败:", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
