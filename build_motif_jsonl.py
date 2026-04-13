# build_motif_jsonl.py
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any, Iterator, List


# IO helpers


def open_text(path: str):
    p = Path(path)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", encoding="utf-8")
    return open(p, "rt", encoding="utf-8")


def iter_fasta(path: str) -> Iterator[tuple[str, str]]:
    with open_text(path) as f:
        header = None
        seq_parts: List[str] = []

        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq_parts)
                header = line[1:]
                seq_parts = []
            else:
                seq_parts.append(line)

        if header is not None:
            yield header, "".join(seq_parts)


# Sequence helpers

_VALID_BASES = set("ACGTUNRYSWKMBDHV")


def normalize_sequence(
    seq: str,
    *,
    map_t_to_u: bool,
    uppercase: bool = True,
    strip_whitespace: bool = True,
) -> str:
    if strip_whitespace:
        seq = "".join(seq.split())

    if uppercase:
        seq = seq.upper()

    if map_t_to_u:
        seq = seq.replace("T", "U")

    return seq


def is_valid_sequence(
    seq: str,
    *,
    allow_ambiguous_iupac: bool,
) -> bool:
    if not seq:
        return False

    if allow_ambiguous_iupac:
        return all(ch in _VALID_BASES for ch in seq)

    return all(ch in {"A", "C", "G", "T", "U", "N"} for ch in seq)


# Metadata / header parsing

def parse_header_metadata(header: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "header": header,
    }

    tokens = header.replace("|", " ").replace(";", " ").split()
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            k = k.strip().lower()
            v = v.strip()
            if k and v:
                out[k] = v
        elif ":" in tok:
            k, v = tok.split(":", 1)
            k = k.strip().lower()
            v = v.strip()
            if k and v:
                out[k] = v

    h = header.lower()
    if "virus" in h and "domain" not in out:
        out["domain"] = "virus"
    elif "ribozyme" in h and "domain" not in out:
        out["domain"] = "ribozyme"

    return out


def extract_record_id(header: str) -> str:
    """
    Use the first whitespace-delimited token as record id by default.
    """
    tok = header.strip().split()
    return tok[0] if tok else header.strip()



# Motif annotation loading

def clip_span(start: int, end: int, length: int) -> tuple[int, int]:
    start = max(0, int(start))
    end = min(length, int(end))
    return start, max(start, end)


def merge_spans(spans: list[tuple[int, int]]) -> list[list[int]]:
    if not spans:
        return []

    spans = sorted((int(s), int(e)) for s, e in spans if int(s) < int(e))
    if not spans:
        return []

    merged: list[list[int]] = [[spans[0][0], spans[0][1]]]
    for s, e in spans[1:]:
        last = merged[-1]
        if s <= last[1]:
            last[1] = max(last[1], e)
        else:
            merged.append([s, e])

    return merged


def load_annotations_jsonl(path: str) -> dict[str, list[dict[str, Any]]]:
    """
    Expected row formats:
      {"id": "...", "motif_spans": [[s,e], ...]}
      {"header": "...", "motif_spans": [[s,e], ...]}
      {"id": "...", "start": s, "end": e, ...}
      {"header": "...", "start": s, "end": e, ...}
    """
    ann: dict[str, list[dict[str, Any]]] = {}

    with open_text(path) as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            obj = json.loads(line)

            key = obj.get("id")
            if key is None:
                key = obj.get("header")
            if key is None:
                raise KeyError(
                    f"Annotation JSONL line {line_num} missing 'id' or 'header'."
                )

            ann.setdefault(str(key), []).append(obj)

    return ann


def load_annotations_tsv(path: str) -> dict[str, list[dict[str, Any]]]:
    """
    Flexible TSV/bed-like loader.

    Expected columns:
      id <tab> start <tab> end [<tab> motif_name]
    or
      header <tab> start <tab> end [<tab> motif_name]
    """
    ann: dict[str, list[dict[str, Any]]] = {}

    with open_text(path) as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split("\t")
            if len(parts) < 3:
                raise ValueError(
                    f"Annotation TSV line {line_num} must have at least 3 tab-separated fields."
                )

            key = parts[0]
            start = int(parts[1])
            end = int(parts[2])

            obj: dict[str, Any] = {
                "id": key,
                "start": start,
                "end": end,
            }
            if len(parts) >= 4:
                obj["motif_name"] = parts[3]

            ann.setdefault(key, []).append(obj)

    return ann


def load_annotations(path: str) -> dict[str, list[dict[str, Any]]]:
    p = Path(path)
    suffixes = p.suffixes

    if suffixes[-2:] == [".jsonl", ".gz"] or suffixes[-1:] == [".jsonl"]:
        return load_annotations_jsonl(path)

    return load_annotations_tsv(path)


def collect_spans_for_record(
    *,
    header: str,
    record_id: str,
    seq_len: int,
    annotation_map: dict[str, list[dict[str, Any]]] | None,
) -> tuple[list[list[int]], list[dict[str, Any]]]:
    if not annotation_map:
        return [], []

    candidates: list[dict[str, Any]] = []
    for key in (record_id, header):
        if key in annotation_map:
            candidates.extend(annotation_map[key])

    raw_spans: list[tuple[int, int]] = []
    motif_meta: list[dict[str, Any]] = []

    for obj in candidates:
        if "motif_spans" in obj and obj["motif_spans"] is not None:
            for span in obj["motif_spans"]:
                if not isinstance(span, (list, tuple)) or len(span) != 2:
                    continue
                s, e = clip_span(int(span[0]), int(span[1]), seq_len)
                if s < e:
                    raw_spans.append((s, e))
        else:
            if "start" not in obj or "end" not in obj:
                continue
            s, e = clip_span(int(obj["start"]), int(obj["end"]), seq_len)
            if s < e:
                raw_spans.append((s, e))
                extra = {
                    k: v
                    for k, v in obj.items()
                    if k not in {"id", "header", "start", "end", "motif_spans"}
                }
                if extra:
                    extra["start"] = s
                    extra["end"] = e
                    motif_meta.append(extra)

    return merge_spans(raw_spans), motif_meta


# Main

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Build joined motif JSONL records for motif-aware training. "
            "Each output row contains sequence and motif_spans together."
        )
    )

    parser.add_argument("--input_fasta", required=True)
    parser.add_argument("--output_jsonl", required=True)

    parser.add_argument(
        "--annotation_file",
        default=None,
        help=(
            "Optional motif annotation file. Supported formats: "
            "JSONL or TSV. JSONL rows may contain id/header plus motif_spans "
            "or start/end. TSV expects: id<TAB>start<TAB>end[<TAB>motif_name]."
        ),
    )

    parser.add_argument("--map_t_to_u", action="store_true")
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--min_length", type=int, default=1)
    parser.add_argument("--allow_ambiguous_iupac", action="store_true")
    parser.add_argument("--skip_invalid_sequences", action="store_true")

    parser.add_argument(
        "--infer_metadata_from_header",
        action="store_true",
        help="Parse simple metadata from FASTA headers into output JSONL.",
    )
    parser.add_argument(
        "--drop_records_without_motifs",
        action="store_true",
        help="Only keep rows that have at least one motif span.",
    )
    parser.add_argument(
        "--include_motif_metadata",
        action="store_true",
        help="Include extra per-motif metadata if present in annotation rows.",
    )
    parser.add_argument(
        "--domain",
        default=None,
        help="Optional constant domain value to attach to every record.",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Optional constant source label to attach to every record.",
    )

    args = parser.parse_args()

    annotation_map = load_annotations(args.annotation_file) if args.annotation_file else None

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    skipped_empty = 0
    skipped_short = 0
    skipped_invalid = 0
    skipped_no_motif = 0

    with out_path.open("w", encoding="utf-8") as out_f:
        for header, seq in iter_fasta(args.input_fasta):
            seq = normalize_sequence(
                seq,
                map_t_to_u=args.map_t_to_u,
                uppercase=True,
                strip_whitespace=True,
            )

            if args.max_length is not None:
                seq = seq[: args.max_length]

            if not seq:
                skipped_empty += 1
                continue

            if len(seq) < args.min_length:
                skipped_short += 1
                continue

            if not is_valid_sequence(seq, allow_ambiguous_iupac=args.allow_ambiguous_iupac):
                if args.skip_invalid_sequences:
                    skipped_invalid += 1
                    continue
                raise ValueError(
                    f"Invalid sequence encountered for header={header!r}. "
                    "Use --allow_ambiguous_iupac or --skip_invalid_sequences."
                )

            record_id = extract_record_id(header)

            motif_spans, motif_meta = collect_spans_for_record(
                header=header,
                record_id=record_id,
                seq_len=len(seq),
                annotation_map=annotation_map,
            )

            if args.drop_records_without_motifs and not motif_spans:
                skipped_no_motif += 1
                continue

            record: dict[str, Any] = {
                "sequence": seq,
                "length": len(seq),
                "motif_spans": motif_spans,
            }

            if args.infer_metadata_from_header:
                record.update(parse_header_metadata(header))
            else:
                record["header"] = header

            record.setdefault("id", record_id)

            if args.domain is not None:
                record["domain"] = args.domain
            if args.source is not None:
                record["source"] = args.source

            if args.include_motif_metadata and motif_meta:
                record["motif_annotations"] = motif_meta

            out_f.write(json.dumps(record) + "\n")
            count += 1

    print("===== MOTIF JSONL BUILD REPORT =====")
    print(f"Input FASTA: {args.input_fasta}")
    print(f"Annotation file: {args.annotation_file}")
    print(f"Output JSONL: {out_path}")
    print(f"Wrote records: {count}")
    print(f"Skipped empty: {skipped_empty}")
    print(f"Skipped too short: {skipped_short}")
    print(f"Skipped invalid: {skipped_invalid}")
    print(f"Skipped no motif: {skipped_no_motif}")


if __name__ == "__main__":
    main()