# dataset.py

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import torch
from torch.utils.data import IterableDataset, get_worker_info


IGNORE_INDEX = -100


# IO

def open_text(path: str | Path):
    p = Path(path)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", encoding="utf-8")
    return open(p, "rt", encoding="utf-8")


def load_fasta(path: str | Path) -> Iterator[dict[str, Any]]:
    header = None
    seq_parts: list[str] = []

    with open_text(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if header is not None:
                    yield {
                        "header": header,
                        "id": _extract_record_id(header),
                        "sequence": "".join(seq_parts),
                    }
                header = line[1:]
                seq_parts = []
            else:
                seq_parts.append(line)

        if header is not None:
            yield {
                "header": header,
                "id": _extract_record_id(header),
                "sequence": "".join(seq_parts),
            }


def load_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open_text(path) as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at line {line_num} in {path}") from e
            if not isinstance(obj, dict):
                raise ValueError(
                    f"Expected JSON object at line {line_num} in {path}, got {type(obj).__name__}"
                )
            yield obj


def _extract_record_id(header: str) -> str:
    toks = str(header).strip().split()
    return toks[0] if toks else str(header).strip()


# BASIC HELPERS

def _infer_domain(name: str) -> str:
    name = name.lower()
    if "virus" in name:
        return "virus"
    if "ribozyme" in name:
        return "ribozyme"
    if "motif" in name:
        return "motif"
    if "evolution" in name:
        return "evolution"
    if "structure" in name:
        return "structure"
    return "generic"


def _clip_span(start: int, end: int, length: int) -> tuple[int, int]:
    start = max(0, start)
    end = min(length, end)
    return start, max(start, end)


def _token_offset(tokenizer) -> int:
    try:
        return 1 if bool(getattr(tokenizer.config, "add_bos", False)) else 0
    except Exception:
        return 1 if hasattr(tokenizer, "bos_token_id") else 0


def _expected_token_len(raw_len: int, tokenizer) -> int:
    n = raw_len
    if bool(getattr(tokenizer.config, "add_bos", False)):
        n += 1
    if bool(getattr(tokenizer.config, "add_eos", False)):
        n += 1
    return n


def _long_token_aligned_1d(
    raw_values: list[int],
    tokenizer,
    *,
    special_fill: int = IGNORE_INDEX,
    raw_fill_validator: callable | None = None,
) -> list[int]:
    if raw_fill_validator is not None:
        for v in raw_values:
            raw_fill_validator(v)

    offset = _token_offset(tokenizer)
    out = [special_fill] * _expected_token_len(len(raw_values), tokenizer)
    for i, v in enumerate(raw_values):
        out[offset + i] = int(v)
    return out


def _float_token_aligned_1d(
    raw_values: list[float],
    tokenizer,
    *,
    special_fill: float = 0.0,
) -> list[float]:
    offset = _token_offset(tokenizer)
    out = [special_fill] * _expected_token_len(len(raw_values), tokenizer)
    for i, v in enumerate(raw_values):
        out[offset + i] = float(v)
    return out


def _bool_token_aligned_1d(
    raw_values: list[int | bool],
    tokenizer,
    *,
    special_fill: bool = False,
) -> list[bool]:
    offset = _token_offset(tokenizer)
    out = [special_fill] * _expected_token_len(len(raw_values), tokenizer)
    for i, v in enumerate(raw_values):
        out[offset + i] = bool(v)
    return out


def _tokenize_span(start: int, end: int, tokenizer) -> list[int]:
    offset = _token_offset(tokenizer)
    return [start + offset, end + offset]


def _validate_square_matrix(x: Any, expected_len: int, name: str) -> list[list[int]]:
    if not isinstance(x, list):
        raise ValueError(f"{name} must be a list of lists")
    out: list[list[int]] = []
    for row in x:
        if not isinstance(row, list):
            raise ValueError(f"{name} must be a list of lists")
        row_out: list[int] = []
        for v in row:
            if not isinstance(v, int):
                raise ValueError(f"{name} must contain ints")
            row_out.append(v)
        out.append(row_out)

    if len(out) != expected_len:
        raise ValueError(
            f"{name} row count mismatch: expected {expected_len}, got {len(out)}"
        )
    for row in out:
        if len(row) != expected_len:
            raise ValueError(f"{name} must be square with size {expected_len}")
    return out


def _slice_square_matrix(
    mat: list[list[int]],
    start: int,
    end: int,
) -> list[list[int]]:
    return [row[start:end] for row in mat[start:end]]


def _token_align_square_matrix(
    raw_mat: list[list[int]],
    tokenizer,
    *,
    special_fill: int = IGNORE_INDEX,
) -> list[list[int]]:
    raw_len = len(raw_mat)
    tok_len = _expected_token_len(raw_len, tokenizer)
    offset = _token_offset(tokenizer)

    out = [[special_fill for _ in range(tok_len)] for _ in range(tok_len)]
    for i in range(raw_len):
        for j in range(raw_len):
            out[offset + i][offset + j] = int(raw_mat[i][j])
    return out


def _token_align_float_square_matrix(
    raw_mat: list[list[float]],
    tokenizer,
    *,
    special_fill: float = 0.0,
) -> list[list[float]]:
    raw_len = len(raw_mat)
    tok_len = _expected_token_len(raw_len, tokenizer)
    offset = _token_offset(tokenizer)

    out = [[special_fill for _ in range(tok_len)] for _ in range(tok_len)]
    for i in range(raw_len):
        for j in range(raw_len):
            out[offset + i][offset + j] = float(raw_mat[i][j])
    return out


# ANNOTATION VALIDATION 

def _normalize_motif_spans(
    motif_spans: Any,
    *,
    seq_len: int,
) -> list[list[int]]:
    if motif_spans is None:
        return []

    if not isinstance(motif_spans, list):
        raise ValueError("motif_spans must be a list")

    spans: list[list[int]] = []
    for span in motif_spans:
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            raise ValueError("Each motif span must be [start, end]")
        s, e = int(span[0]), int(span[1])
        s, e = _clip_span(s, e, seq_len)
        if s < e:
            spans.append([s, e])

    spans.sort()
    merged: list[list[int]] = []
    for s, e in spans:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    return merged


def _window_motif_spans(
    motif_spans: list[list[int]],
    *,
    start: int,
    end: int,
    tokenizer,
) -> list[list[int]]:
    local: list[list[int]] = []
    for s, e in motif_spans:
        ss = max(s, start)
        ee = min(e, end)
        if ss < ee:
            local.append(_tokenize_span(ss - start, ee - start, tokenizer))
    return local


def _normalize_structure_object(
    structure: Any,
    *,
    seq_len: int,
) -> dict[str, Any]:
    if structure is None:
        return {}
    if not isinstance(structure, dict):
        raise ValueError("structure must be a dict")

    out: dict[str, Any] = {}

    if "labels" in structure and structure["labels"] is not None:
        labels = structure["labels"]
        if not isinstance(labels, list) or len(labels) != seq_len:
            raise ValueError("structure['labels'] must be a list of sequence length")
        out["labels"] = [int(x) for x in labels]

    if "loop_types" in structure and structure["loop_types"] is not None:
        loop = structure["loop_types"]
        if not isinstance(loop, list) or len(loop) != seq_len:
            raise ValueError("structure['loop_types'] must be a list of sequence length")
        out["loop_types"] = [int(x) for x in loop]

    if "pair_distances" in structure and structure["pair_distances"] is not None:
        pd = structure["pair_distances"]
        if not isinstance(pd, list) or len(pd) != seq_len:
            raise ValueError("structure['pair_distances'] must be a list of sequence length")
        out["pair_distances"] = [int(x) for x in pd]

    if "partner_indices" in structure and structure["partner_indices"] is not None:
        pi = structure["partner_indices"]
        if not isinstance(pi, list) or len(pi) != seq_len:
            raise ValueError("structure['partner_indices'] must be a list of sequence length")
        out["partner_indices"] = [int(x) for x in pi]

    if "contact_map" in structure and structure["contact_map"] is not None:
        out["contact_map"] = _validate_square_matrix(
            structure["contact_map"],
            expected_len=seq_len,
            name="structure['contact_map']",
        )

    if "pairs" in structure and structure["pairs"] is not None:
        pairs = structure["pairs"]
        if not isinstance(pairs, list):
            raise ValueError("structure['pairs'] must be a list")
        pairs_out: list[list[int]] = []
        for pair in pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("Each structure pair must be [i, j]")
            i, j = int(pair[0]), int(pair[1])
            if 0 <= i < seq_len and 0 <= j < seq_len and i != j:
                if j < i:
                    i, j = j, i
                pairs_out.append([i, j])
        out["pairs"] = sorted(set((i, j) for i, j in pairs_out))
        out["pairs"] = [[i, j] for i, j in out["pairs"]]

    for k in ("dot_bracket", "mfe"):
        if k in structure:
            out[k] = structure[k]

    return out


def _window_structure_object(
    structure: dict[str, Any],
    *,
    start: int,
    end: int,
    tokenizer,
) -> dict[str, Any]:
    if not structure:
        return {}

    raw_len = end - start
    local: dict[str, Any] = {}

    if "labels" in structure:
        local["labels"] = _long_token_aligned_1d(
            structure["labels"][start:end],
            tokenizer,
            special_fill=IGNORE_INDEX,
        )

    if "loop_types" in structure:
        local["loop_types"] = _long_token_aligned_1d(
            structure["loop_types"][start:end],
            tokenizer,
            special_fill=IGNORE_INDEX,
        )

    if "pair_distances" in structure:
        local["pair_distances"] = _long_token_aligned_1d(
            structure["pair_distances"][start:end],
            tokenizer,
            special_fill=IGNORE_INDEX,
        )

    if "partner_indices" in structure:
        raw_partner = structure["partner_indices"][start:end]
        remapped: list[int] = []
        for raw_j in raw_partner:
            if raw_j < 0:
                remapped.append(-1)
            elif start <= raw_j < end:
                remapped.append((raw_j - start) + _token_offset(tokenizer))
            else:
                remapped.append(-1)
        local["partner_indices"] = _long_token_aligned_1d(
            remapped,
            tokenizer,
            special_fill=IGNORE_INDEX,
        )

    if "contact_map" in structure:
        raw_contact = _slice_square_matrix(structure["contact_map"], start, end)
        local["contact_map"] = _token_align_square_matrix(
            raw_contact,
            tokenizer,
            special_fill=IGNORE_INDEX,
        )

    if "pairs" in structure:
        pairs_local: list[list[int]] = []
        for i, j in structure["pairs"]:
            if start <= i < end and start <= j < end:
                ti = (i - start) + _token_offset(tokenizer)
                tj = (j - start) + _token_offset(tokenizer)
                pairs_local.append([ti, tj])
        local["pairs"] = pairs_local

    if "dot_bracket" in structure and isinstance(structure["dot_bracket"], str):
        local["dot_bracket"] = structure["dot_bracket"][start:end]

    if "mfe" in structure:
        local["mfe"] = structure["mfe"]

    expected_tok_len = _expected_token_len(raw_len, tokenizer)
    for k in ("labels", "loop_types", "pair_distances", "partner_indices"):
        if k in local and len(local[k]) != expected_tok_len:
            raise RuntimeError(
                f"Internal bug: structure field '{k}' token length mismatch "
                f"{len(local[k])} vs {expected_tok_len}"
            )

    return local


def _normalize_evolution_object(
    evolution: Any,
    *,
    seq_len: int,
) -> dict[str, Any]:
    if evolution is None:
        return {}
    if not isinstance(evolution, dict):
        raise ValueError("evolution must be a dict")

    out: dict[str, Any] = {}

    for key in ("conservation_scores", "conservation_bins", "gap_rates"):
        if key in evolution and evolution[key] is not None:
            vals = evolution[key]
            if not isinstance(vals, list) or len(vals) != seq_len:
                raise ValueError(f"evolution['{key}'] must be a list of sequence length")
            if key in ("conservation_scores", "gap_rates"):
                out[key] = [float(x) for x in vals]
            else:
                out[key] = [int(x) for x in vals]

    if "gap_rate_valid_mask" in evolution and evolution["gap_rate_valid_mask"] is not None:
        vals = evolution["gap_rate_valid_mask"]
        if not isinstance(vals, list) or len(vals) != seq_len:
            raise ValueError("evolution['gap_rate_valid_mask'] must be a list of sequence length")
        out["gap_rate_valid_mask"] = [1 if bool(x) else 0 for x in vals]

    if "consensus_sequence" in evolution and evolution["consensus_sequence"] is not None:
        s = str(evolution["consensus_sequence"])
        if len(s) != seq_len:
            raise ValueError("evolution['consensus_sequence'] length must match sequence length")
        out["consensus_sequence"] = s

    if "covariation_pairs" in evolution and evolution["covariation_pairs"] is not None:
        pairs = evolution["covariation_pairs"]
        if not isinstance(pairs, list):
            raise ValueError("evolution['covariation_pairs'] must be a list")
        pairs_out: list[list[int]] = []
        for pair in pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("Each covariation pair must be [i, j]")
            i, j = int(pair[0]), int(pair[1])
            if 0 <= i < seq_len and 0 <= j < seq_len and i != j:
                if j < i:
                    i, j = j, i
                pairs_out.append([i, j])
        pairs_out = sorted(set((i, j) for i, j in pairs_out))
        out["covariation_pairs"] = [[i, j] for i, j in pairs_out]

    if "msa_depth" in evolution:
        out["msa_depth"] = int(evolution["msa_depth"])

    return out


def _window_evolution_object(
    evolution: dict[str, Any],
    *,
    start: int,
    end: int,
) -> dict[str, Any]:
    if not evolution:
        return {}

    local: dict[str, Any] = {}

    for key in ("conservation_scores", "conservation_bins", "gap_rates", "gap_rate_valid_mask"):
        if key in evolution:
            local[key] = evolution[key][start:end]

    if "consensus_sequence" in evolution:
        local["consensus_sequence"] = evolution["consensus_sequence"][start:end]

    if "covariation_pairs" in evolution:
        pairs_local: list[list[int]] = []
        for i, j in evolution["covariation_pairs"]:
            if start <= i < end and start <= j < end:
                pairs_local.append([i - start, j - start])
        local["covariation_pairs"] = pairs_local

    if "msa_depth" in evolution:
        local["msa_depth"] = evolution["msa_depth"]

    return local



# DATASET

class StreamingSequenceDataset(IterableDataset):
    def __init__(
        self,
        files: List[str],
        tokenizer,
        file_format: str = "fasta",
        window_size: Optional[int] = None,
        stride: Optional[int] = None,
        min_length: int = 1,
        max_length: Optional[int] = None,
        domain_weights: Optional[Dict[str, float]] = None,
        family_balancing: bool = True,
        length_penalty: float = 0.5,
        motif_upsample_prob: float = 0.3,
        shuffle_buffer_size: int = 1000,
        seed: int = 42,
    ):
        super().__init__()

        self.files = [Path(f) for f in files]
        self.tokenizer = tokenizer
        self.file_format = file_format.lower()

        self.window_size = window_size
        self.stride = stride or window_size

        self.min_length = min_length
        self.max_length = max_length

        self.domain_weights = domain_weights or {}
        self.family_balancing = family_balancing
        self.length_penalty = length_penalty
        self.motif_upsample_prob = motif_upsample_prob

        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed
        self.rng = random.Random(seed)

        self.file_domains = {
            f: _infer_domain(f.name) for f in self.files
        }

    
    # Core helpers

    def _valid_seq_len(self, seq: str) -> bool:
        if len(seq) < self.min_length:
            return False
        if self.max_length is not None and len(seq) > self.max_length:
            return False
        return True

    def _length_weight(self, seq: str) -> float:
        return 1.0 / (len(seq) ** self.length_penalty)

    def _domain_weight(self, file: Path) -> float:
        domain = self.file_domains[file]
        return self.domain_weights.get(domain, 1.0)

    def _iter_file(self, path: Path) -> Iterator[dict[str, Any]]:
        if self.file_format == "fasta":
            yield from load_fasta(path)
        elif self.file_format == "jsonl":
            yield from load_jsonl(path)
        else:
            raise ValueError(f"Unsupported file_format: {self.file_format}")

    def _worker_sharded_files(self) -> list[Path]:
        info = get_worker_info()
        if info is None:
            return list(self.files)
        return [f for idx, f in enumerate(self.files) if idx % info.num_workers == info.id]

    def _worker_rng(self) -> random.Random:
        info = get_worker_info()
        if info is None:
            return random.Random(self.seed)
        return random.Random(self.seed + info.id * 100003)

    
    # Row normalization 
    

    def _normalize_item(self, item: dict[str, Any], file: Path) -> dict[str, Any] | None:
        seq = item.get("sequence")
        if seq is None:
            return None

        seq = str(seq).strip()
        if not self._valid_seq_len(seq):
            return None

        obj = dict(item)
        obj["sequence"] = seq

        if "id" not in obj:
            if "header" in obj:
                obj["id"] = _extract_record_id(str(obj["header"]))
            else:
                obj["id"] = f"{file.stem}_{abs(hash(seq))}"

        if "motif_spans" in obj and obj["motif_spans"] is not None:
            obj["motif_spans"] = _normalize_motif_spans(
                obj["motif_spans"],
                seq_len=len(seq),
            )

        
        # STRUCTURE
        # Support:
        #   - nested obj["structure"]
        #   - flat obj["structure_pairs"] dataset schema
    
        structure_obj = None

        if "structure" in obj and obj["structure"] is not None:
            structure_obj = obj["structure"]
        elif "structure_pairs" in obj and obj["structure_pairs"] is not None:
            structure_obj = {
                "pairs": obj["structure_pairs"]
            }

        if structure_obj is not None:
            obj["structure"] = _normalize_structure_object(
                structure_obj,
                seq_len=len(seq),
            )

    
        # EVOLUTION
        # Support:
        #   - nested obj["evolution"]
        #   - flat precomputed evolution fields
        #
        # NOTE:
        # raw "msa" is intentionally not converted here.
        # It must be preprocessed into conservation/gap/covariation
        # fields before this pipeline can supervise evolution.
    
        evolution_obj = None

        if "evolution" in obj and obj["evolution"] is not None:
            evolution_obj = obj["evolution"]
        else:
            evo_keys = (
                "conservation_scores",
                "conservation_bins",
                "gap_rates",
                "gap_rate_valid_mask",
                "consensus_sequence",
                "covariation_pairs",
                "msa_depth",
            )
            if any(k in obj for k in evo_keys):
                evolution_obj = {k: obj[k] for k in evo_keys if k in obj}

        if evolution_obj is not None:
            obj["evolution"] = _normalize_evolution_object(
                evolution_obj,
                seq_len=len(seq),
            )

        return obj


    # Windowing

    def _iter_windows(self, item: dict[str, Any]) -> Iterator[dict[str, Any]]:
        seq = item["sequence"]
        L = len(seq)

        if self.window_size is None:
            yield self._build_sample_from_window(item, 0, L)
            return

        if L < self.window_size:
            return

        stride = self.stride if self.stride is not None else self.window_size
        for start in range(0, L - self.window_size + 1, stride):
            end = start + self.window_size
            yield self._build_sample_from_window(item, start, end)

    def _build_sample_from_window(
        self,
        item: dict[str, Any],
        start: int,
        end: int,
    ) -> dict[str, Any]:
        seq = item["sequence"][start:end]
        sample: dict[str, Any] = {
            "sequence": seq,
            "input_ids": self.tokenizer.encode_to_tensor(seq),
        }

        for k in [
            "id",
            "header",
            "family",
            "domain",
            "source",
            "generation",
            "fitness",
            "length",
            "type",
        ]:
            if k in item:
                sample[k] = item[k]

        sample["window_start"] = start
        sample["window_end"] = end
        sample["source_length"] = len(item["sequence"])

        if "motif_spans" in item:
            motif_local = _window_motif_spans(
                item["motif_spans"],
                start=start,
                end=end,
                tokenizer=self.tokenizer,
            )
            if motif_local:
                sample["motif_spans"] = motif_local

        if "structure" in item:
            structure_local = _window_structure_object(
                item["structure"],
                start=start,
                end=end,
                tokenizer=self.tokenizer,
            )
            if structure_local:
                sample["structure"] = structure_local

        if "evolution" in item:
            evo_local = _window_evolution_object(
                item["evolution"],
                start=start,
                end=end,
            )
            if evo_local:
                sample["evolution"] = evo_local
                if "msa_depth" in evo_local:
                    sample["msa_depth"] = evo_local["msa_depth"]

        return sample


    # Sampling

    def _passes_sampling_filters(self, sample: dict[str, Any], rng: random.Random) -> bool:
        seq = sample["sequence"]

        if not self._valid_seq_len(seq):
            return False

        if rng.random() > self._length_weight(seq):
            return False

        if "motif_spans" in sample and sample["motif_spans"]:
            pass
        else:
            if rng.random() < self.motif_upsample_prob:
                return False

        return True

    
    # Iteration

    def _iter_samples_once(self) -> Iterator[dict[str, Any]]:
        files = self._worker_sharded_files()
        if not files:
            return

        rng = self._worker_rng()
        buffer: list[dict[str, Any]] = []

        weighted_files = list(files)
        rng.shuffle(weighted_files)
        weighted_files.sort(
            key=lambda f: rng.random() / max(self._domain_weight(f), 1e-8)
        )

        for file in weighted_files:
            for raw_item in self._iter_file(file):
                item = self._normalize_item(raw_item, file)
                if item is None:
                    continue

                for sample in self._iter_windows(item):
                    if not self._passes_sampling_filters(sample, rng):
                        continue

                    buffer.append(sample)

                    if len(buffer) >= self.shuffle_buffer_size:
                        rng.shuffle(buffer)
                        for x in buffer:
                            yield x
                        buffer.clear()

        if buffer:
            rng.shuffle(buffer)
            for x in buffer:
                yield x

    def __iter__(self):
        while True:
            yielded_any = False
            for sample in self._iter_samples_once():
                yielded_any = True
                yield sample

            if not yielded_any:
                raise RuntimeError(
                    "StreamingSequenceDataset produced no samples. "
                    "Check file paths, sequence lengths, window_size/stride, "
                    "and stochastic filters such as length_penalty or motif_upsample_prob."
                )



# QUICK TEST

if __name__ == "__main__":
    from tokenizer import NucleotideTokenizer, TokenizerConfig

    tokenizer = NucleotideTokenizer(
        TokenizerConfig(
            add_bos=True,
            add_eos=True,
            map_t_to_u=True,
            allow_ambiguous_iupac=True,
        )
    )

    rows = [
        {
            "id": "seq1",
            "family": "demo",
            "generation": 1,
            "sequence": "ACGUAACCGGUUACGU",
            "motif_spans": [[2, 5], [10, 13]],
            "structure": {
                "labels": [0] * 16,
                "loop_types": [1] * 16,
                "pair_distances": [0] * 16,
                "partner_indices": [-1] * 16,
                "pairs": [[1, 14], [2, 13]],
            },
            "evolution": {
                "msa_depth": 42,
                "conservation_scores": [0.5] * 16,
                "conservation_bins": [4] * 16,
                "gap_rates": [0.1] * 16,
                "gap_rate_valid_mask": [1] * 16,
                "consensus_sequence": "ACGUAACCGGUUACGU",
                "covariation_pairs": [[1, 14], [2, 13]],
            },
        }
    ]

    tmp = Path("/tmp/dataset_smoke.jsonl")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    ds = StreamingSequenceDataset(
        files=[str(tmp)],
        tokenizer=tokenizer,
        file_format="jsonl",
        window_size=8,
        stride=4,
        min_length=4,
        shuffle_buffer_size=4,
        seed=42,
    )

    it = iter(ds)
    for _ in range(3):
        sample = next(it)
        print("keys:", sorted(sample.keys()))
        print("sequence:", sample["sequence"])
        print("input_ids shape:", tuple(sample["input_ids"].shape))
        if "motif_spans" in sample:
            print("motif_spans:", sample["motif_spans"])
        if "structure" in sample:
            print("structure keys:", sorted(sample["structure"].keys()))
        if "evolution" in sample:
            print("evolution keys:", sorted(sample["evolution"].keys()))
        print("---")