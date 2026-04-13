# build_structure_jsonl.py
from __future__ import annotations

import argparse
import gzip
import json
import subprocess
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



# Metadata helpers

def parse_header_metadata(header: str) -> dict[str, Any]:
    """
    Lightweight metadata extraction from FASTA headers.

    Tries:
    - key=value or key:value tokens
    - infers family/domain from common keywords if present
    """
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

# Sequence normalization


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



# RNAfold call


def fold_sequence_rnafold(
    seq: str,
    temperature: float = 37.0,
) -> tuple[str, float]:
    """
    Calls ViennaRNA RNAfold and returns:
        (dot_bracket_structure, mfe)

    Expects RNAfold to be installed and available on PATH.
    """
    proc = subprocess.run(
        ["RNAfold", "--noPS", "-T", str(temperature)],
        input=(seq + "\n").encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )

    out = proc.stdout.decode("utf-8").strip().splitlines()
    if len(out) < 2:
        raise RuntimeError(f"Unexpected RNAfold output:\n{proc.stdout.decode('utf-8')}")

    line = out[1].strip()
    parts = line.split()
    if not parts:
        raise RuntimeError(f"Could not parse RNAfold output line: {line!r}")

    structure = parts[0]
    if len(structure) != len(seq):
        raise RuntimeError(
            f"RNAfold structure length mismatch: seq={len(seq)} structure={len(structure)}"
        )

    try:
        mfe_str = line[line.rfind("(") + 1 : line.rfind(")")]
        mfe = float(mfe_str)
    except Exception as e:
        raise RuntimeError(f"Could not parse MFE from RNAfold output line: {line!r}") from e

    return structure, mfe

# Structure helpers

def parse_dotbracket_pairs(structure: str) -> list[int]:
    """
    Returns partner indices in nucleotide coordinates:
      partner[i] = j if i paired to j
      partner[i] = -1 if unpaired

    Unmatched brackets are ignored rather than crashing.
    """
    stack: list[int] = []
    partners = [-1] * len(structure)

    for i, ch in enumerate(structure):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            if stack:
                j = stack.pop()
                partners[i] = j
                partners[j] = i

    return partners


def partner_list_to_pairs(partners: list[int]) -> list[list[int]]:
    pairs: list[list[int]] = []
    for i, j in enumerate(partners):
        if j > i:
            pairs.append([i, j])
    return pairs


def classify_loop_types(structure: str, partners: list[int]) -> list[int]:
    """
    Label scheme:
      0 = unpaired_other
      1 = stem_paired
      2 = hairpin_loop
      3 = internal_loop_or_bulge
      4 = multiloop_like
      5 = external_unpaired
    """
    L = len(structure)
    labels = [0] * L

    for i in range(L):
        if partners[i] >= 0:
            labels[i] = 1

    runs: list[tuple[int, int]] = []
    start = None
    for i, ch in enumerate(structure):
        if ch == ".":
            if start is None:
                start = i
        else:
            if start is not None:
                runs.append((start, i))
                start = None
    if start is not None:
        runs.append((start, L))

    for s, e in runs:
        left = s - 1
        right = e

        left_paired = left >= 0 and partners[left] >= 0
        right_paired = right < L and partners[right] >= 0

        if not left_paired or not right_paired:
            loop_label = 5
        else:
            lp = partners[left]
            rp = partners[right]
            if lp == right and rp == left:
                loop_label = 2
            else:
                if lp > right or rp < left:
                    loop_label = 3
                else:
                    loop_label = 4

        for i in range(s, e):
            labels[i] = loop_label

    return labels


def build_pair_distance_bins(
    partners: list[int],
    max_bin: int,
) -> list[int]:
    """
    0 = unpaired
    1..max_bin = clipped |i-j|
    """
    out: list[int] = []
    for i, j in enumerate(partners):
        if j < 0:
            out.append(0)
        else:
            out.append(max(1, min(max_bin, abs(i - j))))
    return out


def build_contact_map(
    partners: list[int],
) -> list[list[int]]:
    L = len(partners)
    mat = [[0 for _ in range(L)] for _ in range(L)]

    for i, j in enumerate(partners):
        if j >= 0:
            mat[i][j] = 1
            mat[j][i] = 1

    return mat


def build_structure_record(
    *,
    header: str,
    sequence: str,
    structure: str,
    mfe: float,
    include_partner_indices: bool,
    include_pair_distance_bins: bool,
    include_loop_type_labels: bool,
    include_contact_map: bool,
    include_pairs: bool,
    max_pair_distance_bin: int,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    partners = parse_dotbracket_pairs(structure)

    structure_obj: dict[str, Any] = {
        "dot_bracket": structure,
        "mfe": float(mfe),
    }

    if include_pairs:
        structure_obj["pairs"] = partner_list_to_pairs(partners)

    if include_partner_indices:
        structure_obj["partner_indices"] = partners

    if include_pair_distance_bins:
        structure_obj["pair_distance_bins"] = build_pair_distance_bins(
            partners,
            max_bin=max_pair_distance_bin,
        )

    if include_loop_type_labels:
        structure_obj["loop_type_labels"] = classify_loop_types(structure, partners)

    if include_contact_map:
        structure_obj["contact_map"] = build_contact_map(partners)

    record: dict[str, Any] = {
        "sequence": sequence,
        "length": len(sequence),
        "structure": structure_obj,
    }

    meta = dict(extra_metadata or {})
    meta.setdefault("header", header)
    record.update(meta)

    return record


# Main

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Build joined structure JSONL records for structure-aware training. "
            "Each output row contains sequence and structure annotations together."
        )
    )

    parser.add_argument("--input_fasta", required=True)
    parser.add_argument("--output_jsonl", required=True)

    parser.add_argument("--temperature", type=float, default=37.0)
    parser.add_argument("--map_t_to_u", action="store_true")
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--min_length", type=int, default=1)
    parser.add_argument("--allow_ambiguous_iupac", action="store_true")

    parser.add_argument("--include_pairs", action="store_true")
    parser.add_argument("--include_partner_indices", action="store_true")
    parser.add_argument("--include_pair_distance_bins", action="store_true")
    parser.add_argument("--include_loop_type_labels", action="store_true")
    parser.add_argument("--include_contact_map", action="store_true")
    parser.add_argument("--max_pair_distance_bin", type=int, default=8)

    parser.add_argument(
        "--infer_metadata_from_header",
        action="store_true",
        help="Parse simple metadata from FASTA headers into output JSONL.",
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
    parser.add_argument(
        "--skip_invalid_sequences",
        action="store_true",
        help="Skip sequences containing unsupported tokens instead of failing.",
    )

    args = parser.parse_args()

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    skipped_empty = 0
    skipped_short = 0
    skipped_invalid = 0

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

            structure, mfe = fold_sequence_rnafold(seq, temperature=args.temperature)

            meta: dict[str, Any] = {}
            if args.infer_metadata_from_header:
                meta.update(parse_header_metadata(header))
            else:
                meta["header"] = header

            if args.domain is not None:
                meta["domain"] = args.domain
            if args.source is not None:
                meta["source"] = args.source

            record = build_structure_record(
                header=header,
                sequence=seq,
                structure=structure,
                mfe=mfe,
                include_partner_indices=args.include_partner_indices,
                include_pair_distance_bins=args.include_pair_distance_bins,
                include_loop_type_labels=args.include_loop_type_labels,
                include_contact_map=args.include_contact_map,
                include_pairs=args.include_pairs,
                max_pair_distance_bin=args.max_pair_distance_bin,
                extra_metadata=meta,
            )

            out_f.write(json.dumps(record) + "\n")
            count += 1

    print("===== STRUCTURE JSONL BUILD REPORT =====")
    print(f"Input FASTA: {args.input_fasta}")
    print(f"Output JSONL: {out_path}")
    print(f"Wrote records: {count}")
    print(f"Skipped empty: {skipped_empty}")
    print(f"Skipped too short: {skipped_short}")
    print(f"Skipped invalid: {skipped_invalid}")


if __name__ == "__main__":
    main()