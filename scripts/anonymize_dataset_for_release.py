#!/usr/bin/env python3
"""Anonymize Ann/SMTP student artifacts for open-source release.

- Maps real names -> S001, S002, ... (map under data/private/, gitignored)
- Default release: text-only report bodies (no images / binaries)
- Optional --in-place: rewrite local output/ana案件 fused-* files to Sxxx names
- Copies case PCAPs / TTL / ontology into data/cases/
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASE = ROOT / "output" / "ana案件"
PRIVATE_DIR = ROOT / "data" / "private"
RELEASE_DIR = ROOT / "data" / "release" / "ann-smtp"
CASES_DIR = ROOT / "data" / "cases"

# Keys kept in text-only fused reports (body text for open release)
_TEXT_REPORT_KEYS = (
    "schema",
    "student_id",
    "student_name",
    "body_text_only",
    "fused_document_text",
    "process_section_text",
    "questions",
    "question_sections",
    "extraction_method",
)


def _collect_names(fused_dir: Path, eval_dir: Path | None = None) -> list[str]:
    names: set[str] = set()
    for p in fused_dir.glob("*-fused-report.json"):
        stem = p.name.replace("-fused-report.json", "")
        if stem.startswith("S") and stem[1:].isdigit():
            continue  # already anonymized
        names.add(stem)
    if eval_dir and eval_dir.is_dir():
        for p in eval_dir.glob("*-fused-eval.json"):
            stem = p.name.replace("-fused-eval.json", "")
            if stem.startswith("S") and stem[1:].isdigit():
                continue
            names.add(stem)
    return sorted(names)


def _load_or_build_map(names: list[str]) -> dict[str, str]:
    map_path = PRIVATE_DIR / "student_name_map.json"
    if map_path.is_file():
        prev = json.loads(map_path.read_text(encoding="utf-8"))
        existing = dict(prev.get("name_to_id") or {})
        # keep stable IDs for known names; append new ones
        mapping = dict(existing)
        next_i = 1
        used = set(mapping.values())
        for n in names:
            if n in mapping:
                continue
            while f"S{next_i:03d}" in used:
                next_i += 1
            sid = f"S{next_i:03d}"
            mapping[n] = sid
            used.add(sid)
            next_i += 1
        return mapping
    return {name: f"S{i:03d}" for i, name in enumerate(names, start=1)}


def _replace_text(text: str, mapping: dict[str, str]) -> str:
    if not text or not mapping:
        return text
    for real, anon in sorted(mapping.items(), key=lambda kv: len(kv[0]), reverse=True):
        if real:
            text = text.replace(real, anon)
    return text


def _anonymize_obj(
    obj: Any,
    mapping: dict[str, str],
    *,
    subject_id: str | None = None,
    scrub_ids: set[str] | None = None,
) -> Any:
    scrub_ids = scrub_ids or set()
    if isinstance(obj, dict):
        local_id = subject_id
        sn = obj.get("student_name")
        if isinstance(sn, str) and sn in mapping:
            local_id = mapping[sn]
        raw_sid = obj.get("student_id")
        local_scrub = set(scrub_ids)
        if isinstance(raw_sid, str) and raw_sid.strip() and raw_sid not in mapping.values():
            if not (raw_sid.startswith("S") and raw_sid[1:].isdigit()):
                local_scrub.add(raw_sid.strip())
        out: dict[str, Any] = {}
        for k, v in obj.items():
            nk = _replace_text(str(k), mapping) if isinstance(k, str) else k
            if k in {"student_name", "name"} and isinstance(v, str):
                out[nk] = mapping.get(v, _replace_text(v, mapping))
            elif k == "student_id":
                out[nk] = local_id or "REDACTED"
            elif k in {"source_file", "source", "path", "report_path"} and isinstance(v, str):
                out[nk] = _replace_text(Path(v).name if ("/" in v or "\\" in v) else v, mapping)
            else:
                out[nk] = _anonymize_obj(
                    v, mapping, subject_id=local_id, scrub_ids=local_scrub
                )
        return out
    if isinstance(obj, list):
        return [
            _anonymize_obj(x, mapping, subject_id=subject_id, scrub_ids=scrub_ids)
            for x in obj
        ]
    if isinstance(obj, str):
        text = _replace_text(obj, mapping)
        for sid in sorted(scrub_ids, key=len, reverse=True):
            if sid and subject_id:
                text = text.replace(sid, subject_id)
        return text
    return obj


def _subject_for_file(src: Path, data: dict[str, Any], mapping: dict[str, str]) -> str | None:
    sn = data.get("student_name")
    if isinstance(sn, str) and sn in mapping:
        return mapping[sn]
    stem = src.name
    for real, anon in mapping.items():
        if stem.startswith(real):
            return anon
    if stem.startswith("S") and "-fused" in stem:
        return stem.split("-fused")[0]
    return None


def _to_text_only_report(data: dict[str, Any], subject_id: str) -> dict[str, Any]:
    """Publishable body-only report: prose + question answers; no images."""
    out: dict[str, Any] = {
        "schema": "lab-fused-report-text/1",
        "student_id": subject_id,
        "student_name": subject_id,
        "modality": "text_only",
        "note": "Body text only; original Word/PDF images are not redistributed.",
    }
    for k in (
        "body_text_only",
        "fused_document_text",
        "process_section_text",
        "questions",
        "question_sections",
        "extraction_method",
    ):
        if k in data:
            out[k] = data[k]
    # Keep textual figure transcripts (OCR/VLM text), drop any binary-ish fields
    figs = data.get("figure_transcripts")
    if isinstance(figs, list):
        slim = []
        for fig in figs:
            if not isinstance(fig, dict):
                continue
            item = {
                kk: fig[kk]
                for kk in (
                    "figure",
                    "scene",
                    "visible_summary",
                    "fields",
                    "emails",
                    "md5",
                    "filenames",
                    "smtp_commands",
                    "raw_lines",
                )
                if kk in fig
            }
            if item:
                slim.append(item)
        if slim:
            out["figure_transcripts_text"] = slim
    return out


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _process_json_file(
    src: Path,
    dst: Path,
    mapping: dict[str, str],
    *,
    text_only_report: bool,
) -> None:
    data = json.loads(src.read_text(encoding="utf-8"))
    subject_id = None
    if isinstance(data, dict):
        subject_id = _subject_for_file(src, data, mapping)
    anon = _anonymize_obj(data, mapping, subject_id=subject_id)
    if text_only_report and isinstance(anon, dict) and src.name.endswith("-fused-report.json"):
        anon = _to_text_only_report(anon, subject_id or anon.get("student_name") or "REDACTED")
    _write_json(dst, anon)


def package_cases() -> list[str]:
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []

    ann_dir = CASES_DIR / "ann-smtp"
    ann_dir.mkdir(parents=True, exist_ok=True)
    pcap_src = ROOT / "web" / "backend" / "media" / "uploads" / "pcap" / "BDE983B9E89C.pcap"
    ttl_candidates = [
        ROOT / "output" / "ana案件" / "BDE983B9E89C.ttl",
        ROOT / "output" / "BDE983B9E89C.ttl",
    ]
    if pcap_src.is_file():
        shutil.copy2(pcap_src, ann_dir / "ann-smtp.pcap")
        copied.append(str(ann_dir / "ann-smtp.pcap"))
    for ttl in ttl_candidates:
        if ttl.is_file():
            shutil.copy2(ttl, ann_dir / "ann-smtp.ttl")
            copied.append(str(ann_dir / "ann-smtp.ttl"))
            break

    nitro_dir = CASES_DIR / "nitroba"
    nitro_dir.mkdir(parents=True, exist_ok=True)
    nitro_pcap = ROOT / "web" / "backend" / "media" / "uploads" / "pcap" / "nitroba.pcap"
    nitro_ttl = ROOT / "output" / "Nitroba 案例" / "nitroba.ttl"
    if nitro_pcap.is_file():
        shutil.copy2(nitro_pcap, nitro_dir / "nitroba.pcap")
        copied.append(str(nitro_dir / "nitroba.pcap"))
    if nitro_ttl.is_file():
        shutil.copy2(nitro_ttl, nitro_dir / "nitroba.ttl")
        copied.append(str(nitro_dir / "nitroba.ttl"))

    http_dir = CASES_DIR / "http-lab"
    http_dir.mkdir(parents=True, exist_ok=True)
    http_pcap = (
        ROOT
        / "web"
        / "backend"
        / "media"
        / "uploads"
        / "pcap"
        / "Wireshark-tutorial-extracting-objects-5-pcaps.pcap"
    )
    http_ttl = ROOT / "output" / "HTTP实验" / "http-lab.ttl"
    if http_pcap.is_file():
        shutil.copy2(http_pcap, http_dir / "http-lab.pcap")
        copied.append(str(http_dir / "http-lab.pcap"))
    if http_ttl.is_file():
        shutil.copy2(http_ttl, http_dir / "http-lab.ttl")
        copied.append(str(http_dir / "http-lab.ttl"))
    ex = ROOT / "examples" / "Wireshark-tutorial-extracting-objects-5-pcaps"
    if ex.is_dir():
        dest = http_dir / "tutorial-pcaps"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(ex, dest)
        copied.append(str(dest))

    onto = ROOT / "ontology" / "forensic-traffic.ttl"
    if onto.is_file():
        dest = CASES_DIR / "ontology" / "forensic-traffic.ttl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onto, dest)
        copied.append(str(dest))

    return copied


def _in_place_rename(case_dir: Path, mapping: dict[str, str]) -> dict[str, int]:
    """Rename/anonymize fused-report and fused-eval files inside the working tree."""
    stats = {"reports": 0, "evals": 0, "transcripts": 0}
    pairs = [
        (case_dir / "fused-reports", "-fused-report.json", "reports"),
        (case_dir / "evaluations", "-fused-eval.json", "evals"),
        (case_dir / "fused-reports", "-transcripts.json", "transcripts"),
    ]
    for folder, suffix, key in pairs:
        if not folder.is_dir():
            continue
        for src in sorted(folder.glob(f"*{suffix}")):
            real = src.name.replace(suffix, "")
            if real not in mapping:
                continue
            anon = mapping[real]
            dst = folder / f"{anon}{suffix}"
            data = json.loads(src.read_text(encoding="utf-8"))
            anon_obj = _anonymize_obj(data, mapping, subject_id=anon)
            _write_json(dst, anon_obj)
            if dst.resolve() != src.resolve():
                src.unlink()
            stats[key] += 1
    # also rewrite aggregate JSONs that embed names
    eval_dir = case_dir / "evaluations"
    if eval_dir.is_dir():
        for pattern in (
            "fused-eval-summary.json",
            "fused-vs-teacher-metrics.json",
            "methods-vs-gold-updated.json",
            "teacher-scores-3-7.json",
            "span-trial-summary.json",
        ):
            p = eval_dir / pattern
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                _write_json(p, _anonymize_obj(data, mapping))
        # span-trial / judgment files with Chinese names
        for src in list(eval_dir.rglob("*.json")) + list(eval_dir.rglob("*.md")):
            name = src.name
            for real, anon in mapping.items():
                if not name.startswith(real):
                    continue
                try:
                    text = src.read_text(encoding="utf-8")
                    text2 = _replace_text(text, mapping)
                    new_name = name.replace(real, anon, 1)
                    dst = src.with_name(new_name)
                    dst.write_text(text2, encoding="utf-8")
                    if dst.resolve() != src.resolve():
                        try:
                            src.unlink()
                        except OSError:
                            pass
                except OSError as exc:
                    print(f"skip locked/unreadable: {src} ({exc})", flush=True)
                break
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case-dir", type=Path, default=DEFAULT_CASE)
    ap.add_argument(
        "--full-json",
        action="store_true",
        help="Release full fused JSON (default: text-only body)",
    )
    ap.add_argument(
        "--in-place",
        action="store_true",
        help="Also rewrite local output tree filenames/contents to S001…",
    )
    ap.add_argument("--skip-cases", action="store_true", help="Do not re-copy PCAPs/TTL")
    args = ap.parse_args()

    case_dir: Path = args.case_dir
    fused_dir = case_dir / "fused-reports"
    eval_dir = case_dir / "evaluations"
    if not fused_dir.is_dir():
        raise SystemExit(f"missing fused-reports: {fused_dir}")

    names = _collect_names(fused_dir, eval_dir)
    # If already anonymized, still allow rebuilding release from Sxxx files
    if not names:
        # rebuild identity map from existing private map only
        map_path = PRIVATE_DIR / "student_name_map.json"
        if not map_path.is_file():
            raise SystemExit("no student names found and no private map")
        mapping = dict(json.loads(map_path.read_text(encoding="utf-8")).get("name_to_id") or {})
        # also accept already-S files as identity
        for p in fused_dir.glob("S*-fused-report.json"):
            sid = p.name.replace("-fused-report.json", "")
            mapping.setdefault(sid, sid)
    else:
        mapping = _load_or_build_map(names)

    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    map_path = PRIVATE_DIR / "student_name_map.json"
    _write_json(
        map_path,
        {
            "case": "ann-smtp",
            "n_students": len(mapping),
            "name_to_id": mapping,
            "id_to_name": {v: k for k, v in mapping.items()},
            "note": "PRIVATE — do not publish or commit",
        },
    )

    text_only = not args.full_json
    for sub in ("reports-text" if text_only else "fused-reports", "evaluations"):
        d = RELEASE_DIR / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    # always clear legacy fused-reports dir when text-only
    if text_only:
        legacy = RELEASE_DIR / "fused-reports"
        if legacy.exists():
            shutil.rmtree(legacy)

    n_reports = 0
    report_out = RELEASE_DIR / ("reports-text" if text_only else "fused-reports")
    for src in sorted(fused_dir.glob("*-fused-report.json")):
        real = src.name.replace("-fused-report.json", "")
        anon = mapping.get(real, real if real.startswith("S") else None)
        if not anon:
            continue
        dst = report_out / f"{anon}-report-text.json" if text_only else report_out / f"{anon}-fused-report.json"
        _process_json_file(src, dst, mapping, text_only_report=text_only)
        n_reports += 1

    n_evals = 0
    if eval_dir.is_dir():
        for src in sorted(eval_dir.glob("*-fused-eval.json")):
            real = src.name.replace("-fused-eval.json", "")
            anon = mapping.get(real, real if real.startswith("S") else None)
            if not anon:
                continue
            dst = RELEASE_DIR / "evaluations" / f"{anon}-fused-eval.json"
            _process_json_file(src, dst, mapping, text_only_report=False)
            n_evals += 1
        for pattern in (
            "fused-eval-summary.json",
            "fused-vs-teacher-metrics.json",
            "methods-vs-gold-updated.json",
            "teacher-scores-3-7.json",
        ):
            src = eval_dir / pattern
            if src.is_file():
                _process_json_file(
                    src, RELEASE_DIR / "evaluations" / pattern, mapping, text_only_report=False
                )

    in_place_stats = {}
    if args.in_place:
        in_place_stats = _in_place_rename(case_dir, mapping)

    copied_cases = [] if args.skip_cases else package_cases()

    readme = RELEASE_DIR / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# Ann/SMTP lab — anonymized student artifacts",
                "",
                "Student identities are opaque IDs `S001` … `Snnn`.",
                "Reports are **text-only** (body / fused prose / question answers / figure OCR text).",
                "Original Word/PDF binaries and screenshot images are not redistributed.",
                "",
                "The reversible name map lives under `data/private/` (gitignored).",
                "",
                f"- Text reports: {n_reports}",
                f"- Evaluations: {n_evals}",
                "",
                "Case PCAP / TTL / ontology: `data/cases/`.",
                "",
                "Recommended OpenCode Go models for vision+text grading pipelines:",
                "- `mimo-v2.6-flash` (cheap multimodal)",
                "- `deepseek-v4.1-flash` (balanced; image+text)",
                "",
            ]
        ),
        encoding="utf-8",
    )

    manifest = {
        "n_students": len({v for v in mapping.values()}),
        "n_text_reports": n_reports,
        "n_fused_evals": n_evals,
        "text_only": text_only,
        "in_place": in_place_stats,
        "private_map": str(map_path.relative_to(ROOT)).replace("\\", "/"),
        "release_dir": str(RELEASE_DIR.relative_to(ROOT)).replace("\\", "/"),
        "cases_copied": [Path(p).relative_to(ROOT).as_posix() for p in copied_cases],
    }
    _write_json(RELEASE_DIR / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"PRIVATE map: {map_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
