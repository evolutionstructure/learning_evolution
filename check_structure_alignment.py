# check_structure_alignment.py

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


# FASTA reader


def iter_fasta_records(path: str) -> Iterator[tuple[str | None, str]]:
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

# Structure readers


def iter_structure_records_legacy(path: str) -> Iterator[dict[str, Any]]:
    """
    Supported legacy formats per line:
      1) structure_only
      2) structure<TAB>mfe
    """
    with open_text(path) as f:
        for line_num, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue

            parts = s.split("\t")
            structure = parts[0].strip()

            out: dict[str, Any] = {
                "structure": structure,
            }

            if len(parts) >= 2:
                try:
                    out["mfe"] = float(parts[1])
                except ValueError as e:
                    raise ValueError(
                        f"Invalid MFE at line {line_num} in {path}: {parts[1]!r}"
                    ) from e

            yield out


def _validate_int_list(
    x: Any,
    *,
    allow_negative_one: bool,
    field_name: str,
    path: str,
    line_num: int,
) -> list[int]:
    if not isinstance(x, list):
        raise ValueError(
            f"Field '{field_name}' must be a list in {path} at line {line_num}"
        )

    out: list[int] = []
    for v in x:
        if not isinstance(v, int):
            raise ValueError(
                f"Field '{field_name}' must contain ints in {path} at line {line_num}"
            )
        if allow_negative_one:
            if v < -1:
                raise ValueError(
                    f"Field '{field_name}' contains invalid value {v} "
                    f"in {path} at line {line_num}"
                )
        else:
            if v < 0:
                raise ValueError(
                    f"Field '{field_name}' contains invalid value {v} "
                    f"in {path} at line {line_num}"
                )
        out.append(v)
    return out


def _validate_contact_map(
    x: Any,
    *,
    expected_len: int,
    path: str,
    line_num: int,
) -> list[list[int]]:
    if not isinstance(x, list):
        raise ValueError(
            f"Field 'contact_map' must be a list of lists in {path} at line {line_num}"
        )

    out: list[list[int]] = []
    for row in x:
        if not isinstance(row, list):
            raise ValueError(
                f"Field 'contact_map' must be a list of lists in {path} at line {line_num}"
            )
        row_out: list[int] = []
        for v in row:
            if not isinstance(v, int):
                raise ValueError(
                    f"Field 'contact_map' must contain ints in {path} at line {line_num}"
                )
            row_out.append(v)
        out.append(row_out)

    if len(out) != expected_len:
        raise ValueError(
            f"Field 'contact_map' row count mismatch in {path} at line {line_num}: "
            f"{len(out)} vs expected {expected_len}"
        )

    for row in out:
        if len(row) != expected_len:
            raise ValueError(
                f"Field 'contact_map' must be square in {path} at line {line_num}"
            )

    return out


def iter_structure_records_jsonl(path: str) -> Iterator[dict[str, Any]]:
    with open_text(path) as f:
        for line_num, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue

            try:
                obj = json.loads(s)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid JSON at line {line_num} in {path}"
                ) from e

            if not isinstance(obj, dict):
                raise ValueError(
                    f"Expected JSON object at line {line_num} in {path}, "
                    f"got {type(obj).__name__}"
                )

            if "structure" not in obj:
                raise KeyError(
                    f"Missing required key 'structure' at line {line_num} in {path}"
                )

            structure = str(obj["structure"])
            L = len(structure)

            out: dict[str, Any] = {
                "structure": structure,
            }

            if "mfe" in obj and obj["mfe"] is not None:
                out["mfe"] = float(obj["mfe"])

            if "partner_indices" in obj and obj["partner_indices"] is not None:
                partner_indices = _validate_int_list(
                    obj["partner_indices"],
                    allow_negative_one=True,
                    field_name="partner_indices",
                    path=path,
                    line_num=line_num,
                )
                if len(partner_indices) != L:
                    raise ValueError(
                        f"partner_indices length mismatch at line {line_num} in {path}: "
                        f"{len(partner_indices)} vs structure length {L}"
                    )
                out["partner_indices"] = partner_indices

            if "pair_distance_bins" in obj and obj["pair_distance_bins"] is not None:
                pair_distance_bins = _validate_int_list(
                    obj["pair_distance_bins"],
                    allow_negative_one=False,
                    field_name="pair_distance_bins",
                    path=path,
                    line_num=line_num,
                )
                if len(pair_distance_bins) != L:
                    raise ValueError(
                        f"pair_distance_bins length mismatch at line {line_num} in {path}: "
                        f"{len(pair_distance_bins)} vs structure length {L}"
                    )
                out["pair_distance_bins"] = pair_distance_bins

            if "loop_type_labels" in obj and obj["loop_type_labels"] is not None:
                loop_type_labels = _validate_int_list(
                    obj["loop_type_labels"],
                    allow_negative_one=False,
                    field_name="loop_type_labels",
                    path=path,
                    line_num=line_num,
                )
                if len(loop_type_labels) != L:
                    raise ValueError(
                        f"loop_type_labels length mismatch at line {line_num} in {path}: "
                        f"{len(loop_type_labels)} vs structure length {L}"
                    )
                out["loop_type_labels"] = loop_type_labels

            if "contact_map" in obj and obj["contact_map"] is not None:
                out["contact_map"] = _validate_contact_map(
                    obj["contact_map"],
                    expected_len=L,
                    path=path,
                    line_num=line_num,
                )

            if "header" in obj:
                out["header"] = obj["header"]

            yield out


def iter_structure_records(path: str) -> Iterator[dict[str, Any]]:
    p = Path(path)
    suffixes = p.suffixes

    if suffixes[-2:] == [".jsonl", ".gz"] or suffixes[-1:] == [".jsonl"]:
        yield from iter_structure_records_jsonl(path)
        return

    yield from iter_structure_records_legacy(path)


# Structural consistency checks


def parse_dotbracket_pairs(structure: str) -> list[int]:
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


def build_pair_distance_bins(partners: list[int], max_bin: int | None = None) -> list[int]:
    out: list[int] = []
    for i, j in enumerate(partners):
        if j < 0:
            out.append(0)
        else:
            dist = abs(i - j)
            if max_bin is not None:
                dist = min(max_bin, dist)
            out.append(dist if dist > 0 else 1)
    return out


def _compare_partner_indices(
    structure: str,
    partner_indices: list[int],
) -> tuple[bool, str]:
    expected = parse_dotbracket_pairs(structure)
    if partner_indices != expected:
        return False, "partner_indices do not match dot-bracket pairing"
    return True, ""


def _compare_pair_distance_bins(
    structure: str,
    pair_distance_bins: list[int],
) -> tuple[bool, str]:
    expected_partners = parse_dotbracket_pairs(structure)

    # infer max_bin from data for compatibility
    max_observed = max(pair_distance_bins) if pair_distance_bins else 0
    max_bin = max_observed if max_observed > 0 else None
    expected = build_pair_distance_bins(expected_partners, max_bin=max_bin)

    if pair_distance_bins != expected:
        return False, "pair_distance_bins do not match dot-bracket pairing"
    return True, ""


def _compare_contact_map(
    structure: str,
    contact_map: list[list[int]],
) -> tuple[bool, str]:
    partners = parse_dotbracket_pairs(structure)
    L = len(structure)

    expected = [[0 for _ in range(L)] for _ in range(L)]
    for i, j in enumerate(partners):
        if j >= 0:
            expected[i][j] = 1
            expected[j][i] = 1

    if contact_map != expected:
        return False, "contact_map does not match dot-bracket pairing"
    return True, ""


# Main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--structure_file", required=True)
    parser.add_argument("--max_print", type=int, default=5)

    parser.add_argument(
        "--check_partner_indices",
        action="store_true",
        help="Verify partner_indices agree with dot-bracket structure when present.",
    )
    parser.add_argument(
        "--check_pair_distance_bins",
        action="store_true",
        help="Verify pair_distance_bins agree with dot-bracket structure when present.",
    )
    parser.add_argument(
        "--check_contact_map",
        action="store_true",
        help="Verify contact_map agrees with dot-bracket structure when present.",
    )
    parser.add_argument(
        "--check_header_match",
        action="store_true",
        help="If structure JSONL contains 'header', verify it matches FASTA header.",
    )
    args = parser.parse_args()

    fasta_iter = iter_fasta_records(args.fasta)
    struct_iter = iter_structure_records(args.structure_file)

    n = 0
    length_mismatches = 0
    annotation_mismatches = 0
    header_mismatches = 0

    for (header, seq), struct_record in zip(fasta_iter, struct_iter):
        structure = struct_record["structure"]

        if len(seq) != len(structure):
            length_mismatches += 1
            if length_mismatches <= args.max_print:
                print(
                    f"Length mismatch at index {n}: "
                    f"seq_len={len(seq)} struct_len={len(structure)}"
                )

        if args.check_header_match and "header" in struct_record:
            rec_header = None if struct_record["header"] is None else str(struct_record["header"])
            if rec_header != header:
                header_mismatches += 1
                if header_mismatches <= args.max_print:
                    print(
                        f"Header mismatch at index {n}: "
                        f"fasta_header={header!r} structure_header={rec_header!r}"
                    )

        if args.check_partner_indices and "partner_indices" in struct_record:
            ok, msg = _compare_partner_indices(
                structure,
                struct_record["partner_indices"],
            )
            if not ok:
                annotation_mismatches += 1
                if annotation_mismatches <= args.max_print:
                    print(f"Annotation mismatch at index {n}: {msg}")

        if args.check_pair_distance_bins and "pair_distance_bins" in struct_record:
            ok, msg = _compare_pair_distance_bins(
                structure,
                struct_record["pair_distance_bins"],
            )
            if not ok:
                annotation_mismatches += 1
                if annotation_mismatches <= args.max_print:
                    print(f"Annotation mismatch at index {n}: {msg}")

        if args.check_contact_map and "contact_map" in struct_record:
            ok, msg = _compare_contact_map(
                structure,
                struct_record["contact_map"],
            )
            if not ok:
                annotation_mismatches += 1
                if annotation_mismatches <= args.max_print:
                    print(f"Annotation mismatch at index {n}: {msg}")

        n += 1

    remaining_seq = sum(1 for _ in fasta_iter)
    remaining_struct = sum(1 for _ in struct_iter)

    total_seq = n + remaining_seq
    total_struct = n + remaining_struct

    print("\n===== STRUCTURE ALIGNMENT REPORT =====")
    print(f"Checked pairs: {n}")
    print(f"FASTA total sequences: {total_seq}")
    print(f"Structure total records: {total_struct}")
    print(f"Length mismatches: {length_mismatches}")
    print(f"Annotation mismatches: {annotation_mismatches}")
    print(f"Header mismatches: {header_mismatches}")

    if remaining_seq != 0 or remaining_struct != 0:
        print(" COUNT MISMATCH — sequences and structure records differ!")
        return

    if length_mismatches != 0:
        print(" LENGTH MISMATCH DETECTED — do not start training.")
        return

    if annotation_mismatches != 0:
        print(" STRUCTURE ANNOTATION MISMATCH DETECTED — rebuild labels before training.")
        return

    if header_mismatches != 0:
        print(" HEADER MISMATCH DETECTED — record ordering may be broken.")
        return

    print("✅ Alignment looks correct. Safe to start structure-aware training.")


if __name__ == "__main__":
    main()