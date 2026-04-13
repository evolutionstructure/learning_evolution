# mutation_transforms

from __future__ import annotations

from dataclasses import dataclass
import random
import torch


# CONFIG

@dataclass(frozen=True)
class MutationSamplingConfig:
    enabled: bool = True

    p_substitution: float = 0.7
    p_indel: float = 0.2
    p_multi: float = 0.1

    min_mutations: int = 1
    max_mutations: int = 4

    max_indel_len: int = 3

    p_target_motif: float = 0.4
    p_clustered_mutation: float = 0.3

    difficulty_scale: float = 1.0


@dataclass(frozen=True)
class MutationTransformConfig:
    sampling: MutationSamplingConfig = MutationSamplingConfig()


NUCLEOTIDES = ["A", "C", "G", "T", "U"]


def random_base(exclude=None):
    choices = [x for x in NUCLEOTIDES if x != exclude]
    return random.choice(choices)


def apply_substitution(seq, pos):
    if not seq:
        return seq
    pos = max(0, min(pos, len(seq) - 1))
    return seq[:pos] + random_base(seq[pos]) + seq[pos + 1:]


def apply_insertion(seq, pos, max_len):
    pos = max(0, min(pos, len(seq)))
    l = random.randint(1, max_len)
    ins = "".join(random.choice(NUCLEOTIDES) for _ in range(l))
    return seq[:pos] + ins + seq[pos:]


def apply_deletion(seq, pos, max_len):
    if not seq:
        return seq
    pos = max(0, min(pos, len(seq) - 1))
    l = random.randint(1, max_len)
    end = min(len(seq), pos + l)
    return seq[:pos] + seq[end:]


def mutate_sequence(seq: str, cfg: MutationSamplingConfig, sample: dict):
    L = len(seq)

    min_m = int(cfg.min_mutations * cfg.difficulty_scale)
    max_m = int(cfg.max_mutations * cfg.difficulty_scale)

    min_m = max(1, min_m)
    max_m = max(min_m, max_m)

    n_mut = random.randint(min_m, max_m)

    mutation_sites = []
    motif_spans = sample.get("motif_spans", [])

    for _ in range(n_mut):
        if motif_spans and random.random() < cfg.p_target_motif:
            span = random.choice(motif_spans)
            pos = random.randint(span[0], max(span[1] - 1, span[0]))
        elif mutation_sites and random.random() < cfg.p_clustered_mutation:
            base = random.choice(mutation_sites)
            pos = max(0, min(L - 1, base + random.randint(-2, 2)))
        else:
            pos = random.randint(0, L - 1)

        mutation_sites.append(pos)

    mutation_sites = sorted(set(mutation_sites))

    new_seq = seq

    for pos in mutation_sites:
        r = random.random()

        if r < cfg.p_substitution:
            new_seq = apply_substitution(new_seq, pos)

        elif r < cfg.p_substitution + cfg.p_indel:
            if random.random() < 0.5:
                new_seq = apply_insertion(new_seq, pos, cfg.max_indel_len)
            else:
                new_seq = apply_deletion(new_seq, pos, cfg.max_indel_len)

        else:
            for _ in range(random.randint(2, 4)):
                if not new_seq:
                    break
                burst_pos = random.randint(0, max(0, len(new_seq) - 1))
                new_seq = apply_substitution(new_seq, burst_pos)

    return new_seq, mutation_sites


def compute_severity(sample, mutation_sites):
    severity = 0.0
    motif_spans = sample.get("motif_spans", [])

    for m in mutation_sites:
        for s, e in motif_spans:
            if s <= m < e:
                severity += 0.7

    severity += 0.15 * len(mutation_sites)
    return min(severity, 1.0)


class MutationTransform:
    def __init__(self, tokenizer, config: MutationTransformConfig, seed=42):
        self.tokenizer = tokenizer
        self.cfg = config
        self.rng = random.Random(seed)

    def __call__(self, sample: dict):
        seq = sample.get("sequence")
        if not seq:
            return None

        new_seq, mutation_sites = mutate_sequence(
            seq,
            self.cfg.sampling,
            sample,
        )

        severity = compute_severity(sample, mutation_sites)

        wt_ids = self.tokenizer.encode_to_tensor(seq)
        mut_ids = self.tokenizer.encode_to_tensor(new_seq)

        return {
            "input_ids": wt_ids,
            "attention_mask": torch.ones_like(wt_ids, dtype=torch.bool),
            "mut_input_ids": mut_ids,
            "mut_attention_mask": torch.ones_like(mut_ids, dtype=torch.bool),
            "mutation_severity": torch.tensor(severity, dtype=torch.float32),
        }