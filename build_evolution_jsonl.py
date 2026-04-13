# build_evolution_jsonl.py

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any, Iterator

import numpy as np


# IO

def open_text(path: str | Path):
    p = Path(path)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", encoding="utf-8")
    return open(p, "rt", encoding="utf-8")


def iter_fasta(path: str | Path) -> Iterator[tuple[str, str]]:
    with open_text(path) as f:
        header = None
        seq_parts: list[str] = []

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


def extract_record_id(header: str) -> str:
    toks = header.strip().split()
    return toks[0] if toks else header.strip()


def parse_header_metadata(header: str) -> dict[str, Any]:
    out: dict[str, Any] = {"header": header}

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


# SEQUENCE NORMALIZATION

_VALID_BASES = set("ACGTUNRYSWKMBDHV")
_ALLOWED_WITH_GAP = set("ACGTUNRYSWKMBDHV-")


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


def validate_sequence(
    seq: str,
    *,
    allow_ambiguous_iupac: bool,
    allow_gap: bool,
    context: str,
) -> None:
    if allow_gap:
        allowed = _ALLOWED_WITH_GAP if allow_ambiguous_iupac else set("ACGTUN-")
    else:
        allowed = _VALID_BASES if allow_ambiguous_iupac else set("ACGTUN")

    bad = sorted({ch for ch in seq if ch not in allowed})
    if bad:
        raise ValueError(
            f"{context} contains unsupported characters: {bad}. "
            f"allow_ambiguous_iupac={allow_ambiguous_iupac}, allow_gap={allow_gap}"
        )



# MSA LOADING 

def read_fasta_records(path: str | Path) -> list[tuple[str, str]]:
    return list(iter_fasta(path))


def read_aligned_fasta(path: str | Path) -> list[tuple[str, str]]:
    rows = read_fasta_records(path)
    if not rows:
        raise ValueError(f"Aligned FASTA is empty: {path}")

    lengths = {len(seq) for _, seq in rows}
    if len(lengths) != 1:
        raise ValueError(
            f"Aligned FASTA must have uniform row length, got lengths={sorted(lengths)} in {path}"
        )
    return rows


def find_msa_path_for_record(record_id: str, msa_dir: Path) -> Path | None:
    candidates = [
        msa_dir / f"{record_id}.fa",
        msa_dir / f"{record_id}.fa.gz",
        msa_dir / f"{record_id}.fasta",
        msa_dir / f"{record_id}.fasta.gz",
        msa_dir / f"{record_id}.fas",
        msa_dir / f"{record_id}.fas.gz",
        msa_dir / f"{record_id}.faa",
        msa_dir / f"{record_id}.faa.gz",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def load_manifest(path: str | Path) -> dict[str, str]:
    p = Path(path)
    mapping: dict[str, str] = {}

    if p.suffixes[-2:] == [".jsonl", ".gz"] or p.suffix == ".jsonl":
        with open_text(p) as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                rec_id = str(obj.get("id", "")).strip()
                msa_path = str(obj.get("msa_path", "")).strip()
                if not rec_id or not msa_path:
                    raise ValueError(
                        f"Manifest JSONL line {line_num} must contain id and msa_path."
                    )
                mapping[rec_id] = msa_path
        return mapping

    with open_text(p) as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                raise ValueError(
                    f"Manifest TSV line {line_num} must have: id<TAB>msa_path"
                )
            rec_id = parts[0].strip()
            msa_path = parts[1].strip()
            if not rec_id or not msa_path:
                raise ValueError(
                    f"Manifest TSV line {line_num} has empty id or msa_path"
                )
            mapping[rec_id] = msa_path

    return mapping


def choose_query_row(
    msa_rows: list[tuple[str, str]],
    target_header: str,
    target_id: str,
    target_seq: str,
    *,
    map_t_to_u: bool,
    allow_ambiguous_iupac: bool,
) -> tuple[int, str]:
    # 1) exact id match
    for idx, (header, aligned_seq) in enumerate(msa_rows):
        if extract_record_id(header) == target_id:
            ungapped = normalize_sequence(
                aligned_seq.replace("-", ""),
                map_t_to_u=map_t_to_u,
            )
            validate_sequence(
                ungapped,
                allow_ambiguous_iupac=allow_ambiguous_iupac,
                allow_gap=False,
                context=f"Ungapped MSA query row id={target_id}",
            )
            if ungapped == target_seq:
                return idx, aligned_seq

    # 2) exact full-header match
    for idx, (header, aligned_seq) in enumerate(msa_rows):
        if header == target_header:
            ungapped = normalize_sequence(
                aligned_seq.replace("-", ""),
                map_t_to_u=map_t_to_u,
            )
            validate_sequence(
                ungapped,
                allow_ambiguous_iupac=allow_ambiguous_iupac,
                allow_gap=False,
                context=f"Ungapped MSA query row header={target_header!r}",
            )
            if ungapped == target_seq:
                return idx, aligned_seq

    # 3) unique sequence match
    matches: list[tuple[int, str]] = []
    for idx, (_, aligned_seq) in enumerate(msa_rows):
        ungapped = normalize_sequence(
            aligned_seq.replace("-", ""),
            map_t_to_u=map_t_to_u,
        )
        if ungapped == target_seq:
            matches.append((idx, aligned_seq))

    if len(matches) == 1:
        return matches[0]

    raise ValueError(
        f"Could not uniquely match query sequence for id={target_id!r}. "
        f"Tried id/header/ungapped-sequence matching."
    )



# EVOLUTION METRICS

BASES_NO_GAP = ["A", "C", "G", "T", "U", "N"]
BASE_TO_IDX = {b: i for i, b in enumerate(BASES_NO_GAP)}


def _column_base_frequencies(msa_seqs: list[str], aln_col: int) -> np.ndarray:
    counts = np.zeros(len(BASES_NO_GAP), dtype=np.float64)

    for seq in msa_seqs:
        ch = seq[aln_col]
        if ch == "-":
            continue
        idx = BASE_TO_IDX.get(ch, BASE_TO_IDX["N"])
        counts[idx] += 1.0

    total = counts.sum()
    if total > 0.0:
        counts /= total
    return counts


def _entropy(p: np.ndarray) -> float:
    eps = 1e-12
    if p.size == 0:
        return 0.0
    mask = p > 0
    if not mask.any():
        return 0.0
    return float(-(p[mask] * np.log(p[mask] + eps)).sum())


def _conservation_score(p: np.ndarray) -> float:
    max_h = math.log(len(BASES_NO_GAP))
    h = _entropy(p)
    score = 1.0 - (h / max_h if max_h > 0 else 0.0)
    return max(0.0, min(1.0, float(score)))


def _gap_rate(msa_seqs: list[str], aln_col: int) -> float:
    total = len(msa_seqs)
    if total == 0:
        return 0.0
    gaps = sum(1 for seq in msa_seqs if seq[aln_col] == "-")
    return float(gaps) / float(total)


def _consensus_base(p: np.ndarray) -> str:
    if p.size == 0 or p.sum() <= 0:
        return "N"
    return BASES_NO_GAP[int(np.argmax(p))]


def _compute_query_position_maps(query_aligned_seq: str) -> tuple[list[int], dict[int, int]]:
    # query_pos_to_aln_col[qpos] = aln_col
    query_pos_to_aln_col: list[int] = []
    # aln_col_to_query_pos[aln_col] = qpos
    aln_col_to_query_pos: dict[int, int] = {}

    qpos = 0
    for aln_col, ch in enumerate(query_aligned_seq):
        if ch != "-":
            query_pos_to_aln_col.append(aln_col)
            aln_col_to_query_pos[aln_col] = qpos
            qpos += 1

    return query_pos_to_aln_col, aln_col_to_query_pos


def _mi_for_aln_columns(msa_seqs: list[str], col_i: int, col_j: int) -> float:
    joint = np.zeros((len(BASES_NO_GAP), len(BASES_NO_GAP)), dtype=np.float64)

    for seq in msa_seqs:
        a = seq[col_i]
        b = seq[col_j]
        if a == "-" or b == "-":
            continue
        ai = BASE_TO_IDX.get(a, BASE_TO_IDX["N"])
        bi = BASE_TO_IDX.get(b, BASE_TO_IDX["N"])
        joint[ai, bi] += 1.0

    total = joint.sum()
    if total <= 0:
        return 0.0

    joint /= total
    pi = joint.sum(axis=1, keepdims=True)
    pj = joint.sum(axis=0, keepdims=True)

    expected = pi @ pj
    mask = joint > 0
    mi = float((joint[mask] * np.log(joint[mask] / (expected[mask] + 1e-12))).sum())
    return max(0.0, mi)


def _compute_covariation_pairs(
    msa_seqs: list[str],
    query_aligned_seq: str,
    *,
    max_pairs: int,
    min_mi: float,
    min_separation: int,
) -> list[list[int]]:
    query_pos_to_aln_col, _ = _compute_query_position_maps(query_aligned_seq)
    qlen = len(query_pos_to_aln_col)

    candidates: list[tuple[float, int, int]] = []
    for qi in range(qlen):
        for qj in range(qi + 1, qlen):
            if (qj - qi) < min_separation:
                continue

            col_i = query_pos_to_aln_col[qi]
            col_j = query_pos_to_aln_col[qj]

            mi = _mi_for_aln_columns(msa_seqs, col_i, col_j)
            if mi >= min_mi:
                candidates.append((mi, qi, qj))

    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
    return [[qi, qj] for _, qi, qj in candidates[:max_pairs]]


def build_evolution_object(
    msa_rows: list[tuple[str, str]],
    query_aligned_seq: str,
    *,
    conservation_bins: int,
    max_covariation_pairs: int,
    min_covariation_mi: float,
    min_covariation_separation: int,
) -> dict[str, Any]:
    msa_seqs = [seq for _, seq in msa_rows]
    query_pos_to_aln_col, _ = _compute_query_position_maps(query_aligned_seq)
    qlen = len(query_pos_to_aln_col)

    conservation_scores: list[float] = []
    conservation_bin_labels: list[int] = []
    gap_rates: list[float] = []
    gap_rate_valid_mask: list[int] = []
    consensus_chars: list[str] = []

    for qpos in range(qlen):
        aln_col = query_pos_to_aln_col[qpos]
        p = _column_base_frequencies(msa_seqs, aln_col)

        cons = _conservation_score(p)
        conservation_scores.append(cons)

        bin_idx = int(min(conservation_bins - 1, max(0, math.floor(cons * conservation_bins))))
        if bin_idx == conservation_bins:
            bin_idx = conservation_bins - 1
        conservation_bin_labels.append(bin_idx)

        gr = _gap_rate(msa_seqs, aln_col)
        gap_rates.append(gr)

        # supervision valid only where query has a real base
        gap_rate_valid_mask.append(1)

        consensus_chars.append(_consensus_base(p))

    covariation_pairs = _compute_covariation_pairs(
        msa_seqs,
        query_aligned_seq,
        max_pairs=max_covariation_pairs,
        min_mi=min_covariation_mi,
        min_separation=min_covariation_separation,
    )

    return {
        "msa_depth": len(msa_rows),
        "conservation_scores": conservation_scores,
        "conservation_bins": conservation_bin_labels,
        "gap_rates": gap_rates,
        "gap_rate_valid_mask": gap_rate_valid_mask,
        "consensus_sequence": "".join(consensus_chars),
        "covariation_pairs": covariation_pairs,
    }


# MAIN

def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Build evolution-aware JSONL for pretraining. "
            "Matches each FASTA record to a per-record MSA and emits conservation, "
            "gap-rate, consensus, and covariation supervision."
        )
    )

    p.add_argument("--input_fasta", required=True)
    p.add_argument("--output_jsonl", required=True)

    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--msa_dir", default=None)
    src.add_argument("--msa_manifest", default=None)
    src.add_argument("--msa_fasta", default=None)

    p.add_argument("--map_t_to_u", action="store_true")
    p.add_argument("--allow_ambiguous_iupac", action="store_true")
    p.add_argument("--min_length", type=int, default=1)
    p.add_argument("--max_length", type=int, default=None)

    p.add_argument("--conservation_bins", type=int, default=10)
    p.add_argument("--max_covariation_pairs", type=int, default=256)
    p.add_argument("--min_covariation_mi", type=float, default=0.10)
    p.add_argument("--min_covariation_separation", type=int, default=4)

    p.add_argument("--infer_metadata_from_header", action="store_true")
    p.add_argument("--domain", default=None)
    p.add_argument("--source", default=None)

    p.add_argument(
        "--skip_missing_msa",
        action="store_true",
        help="Skip FASTA records whose matching MSA cannot be found."
    )
    p.add_argument(
        "--skip_mismatch",
        action="store_true",
        help="Skip records whose MSA query row does not match the FASTA sequence."
    )

    return p.parse_args()


def main():
    args = parse_args()

    fasta_records = list(iter_fasta(args.input_fasta))
    if not fasta_records:
        raise ValueError(f"Input FASTA is empty: {args.input_fasta}")

    if args.msa_fasta is not None and len(fasta_records) != 1:
        raise ValueError("--msa_fasta may only be used when input FASTA has exactly one record.")

    msa_manifest = load_manifest(args.msa_manifest) if args.msa_manifest else None
    msa_dir = Path(args.msa_dir) if args.msa_dir else None

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wrote = 0
    skipped_short = 0
    skipped_missing_msa = 0
    skipped_mismatch = 0

    with out_path.open("w", encoding="utf-8") as out_f:
        for header, raw_seq in fasta_records:
            record_id = extract_record_id(header)

            seq = normalize_sequence(
                raw_seq,
                map_t_to_u=args.map_t_to_u,
                uppercase=True,
                strip_whitespace=True,
            )
            validate_sequence(
                seq,
                allow_ambiguous_iupac=args.allow_ambiguous_iupac,
                allow_gap=False,
                context=f"FASTA sequence id={record_id}",
            )

            if args.max_length is not None:
                seq = seq[:args.max_length]

            if len(seq) < args.min_length:
                skipped_short += 1
                continue

            # resolve MSA path
            if args.msa_fasta is not None:
                msa_path = Path(args.msa_fasta)
            elif msa_manifest is not None:
                mapped = msa_manifest.get(record_id)
                if mapped is None:
                    if args.skip_missing_msa:
                        skipped_missing_msa += 1
                        continue
                    raise FileNotFoundError(f"No MSA mapping found for id={record_id!r}")
                msa_path = Path(mapped)
            else:
                assert msa_dir is not None
                found = find_msa_path_for_record(record_id, msa_dir)
                if found is None:
                    if args.skip_missing_msa:
                        skipped_missing_msa += 1
                        continue
                    raise FileNotFoundError(
                        f"No MSA FASTA found for id={record_id!r} in directory {msa_dir}"
                    )
                msa_path = found

            msa_rows = read_aligned_fasta(msa_path)

            # normalize/validate aligned rows
            normalized_msa_rows: list[tuple[str, str]] = []
            for msa_header, msa_seq in msa_rows:
                msa_seq = normalize_sequence(
                    msa_seq,
                    map_t_to_u=args.map_t_to_u,
                    uppercase=True,
                    strip_whitespace=True,
                )
                validate_sequence(
                    msa_seq,
                    allow_ambiguous_iupac=args.allow_ambiguous_iupac,
                    allow_gap=True,
                    context=f"MSA row in {msa_path}",
                )
                normalized_msa_rows.append((msa_header, msa_seq))
            msa_rows = normalized_msa_rows

            try:
                _, query_aligned_seq = choose_query_row(
                    msa_rows,
                    target_header=header,
                    target_id=record_id,
                    target_seq=seq,
                    map_t_to_u=args.map_t_to_u,
                    allow_ambiguous_iupac=args.allow_ambiguous_iupac,
                )
            except Exception:
                if args.skip_mismatch:
                    skipped_mismatch += 1
                    continue
                raise

            evolution = build_evolution_object(
                msa_rows,
                query_aligned_seq,
                conservation_bins=args.conservation_bins,
                max_covariation_pairs=args.max_covariation_pairs,
                min_covariation_mi=args.min_covariation_mi,
                min_covariation_separation=args.min_covariation_separation,
            )

            # clip evolution arrays to match clipped sequence, if max_length shortened the query
            final_len = len(seq)
            for key in [
                "conservation_scores",
                "conservation_bins",
                "gap_rates",
                "gap_rate_valid_mask",
            ]:
                evolution[key] = evolution[key][:final_len]
            evolution["consensus_sequence"] = evolution["consensus_sequence"][:final_len]
            evolution["covariation_pairs"] = [
                [i, j]
                for i, j in evolution["covariation_pairs"]
                if i < final_len and j < final_len
            ]

            record: dict[str, Any] = {
                "id": record_id,
                "sequence": seq,
                "length": final_len,
                "evolution": evolution,
            }

            if args.infer_metadata_from_header:
                record.update(parse_header_metadata(header))
            else:
                record["header"] = header

            if args.domain is not None:
                record["domain"] = args.domain
            if args.source is not None:
                record["source"] = args.source

            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            wrote += 1

    print("===== EVOLUTION JSONL BUILD REPORT =====")
    print(f"Input FASTA: {args.input_fasta}")
    print(f"Output JSONL: {out_path}")
    print(f"Wrote records: {wrote}")
    print(f"Skipped too short: {skipped_short}")
    print(f"Skipped missing MSA: {skipped_missing_msa}")
    print(f"Skipped mismatch: {skipped_mismatch}")


if __name__ == "__main__":
    main()