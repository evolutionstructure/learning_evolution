# composed_transforms.py

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from tokenizer import NucleotideTokenizer
from task_transforms import (
    PretrainingTransform,
    PretrainingTransformConfig,
)
from motif_transforms import (
    MotifTransform,
    MotifTransformConfig,
)
from structure_transforms import (
    StructureTransform,
    StructureTransformConfig,
)
from mutation_transforms import (
    MutationTransform,
    MutationTransformConfig,
)
from contrastive_views_transform import (
    ContrastiveViewsTransform,
    ContrastiveViewConfig,
)


@dataclass(frozen=True)
class ComposedFoundationTransformConfig:
    pretraining: PretrainingTransformConfig = field(default_factory=PretrainingTransformConfig)
    contrastive: ContrastiveViewConfig = field(default_factory=ContrastiveViewConfig)
    use_pretraining: bool = True
    use_contrastive: bool = True


@dataclass(frozen=True)
class ComposedMotifTransformConfig:
    motif: MotifTransformConfig = field(default_factory=MotifTransformConfig)
    contrastive: ContrastiveViewConfig = field(default_factory=ContrastiveViewConfig)
    use_motif: bool = True
    use_contrastive: bool = True


@dataclass(frozen=True)
class ComposedStructureTransformConfig:
    structure: StructureTransformConfig = field(default_factory=StructureTransformConfig)
    contrastive: ContrastiveViewConfig = field(default_factory=ContrastiveViewConfig)
    use_structure: bool = True
    use_contrastive: bool = True


@dataclass(frozen=True)
class ComposedMutationTransformConfig:
    mutation: MutationTransformConfig = field(default_factory=MutationTransformConfig)


def _merge_dicts(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    out.update(extra)
    return out


class ComposedFoundationTransform:
    """
    Foundation stage:
      - pretraining branch
      - contrastive views branch
    """

    def __init__(
        self,
        tokenizer: NucleotideTokenizer,
        config: ComposedFoundationTransformConfig = ComposedFoundationTransformConfig(),
        seed: int | None = None,
    ):
        self.tokenizer = tokenizer
        self.config = config

        self.pretraining_transform = (
            PretrainingTransform(
                tokenizer=tokenizer,
                config=config.pretraining,
                seed=seed if seed is not None else 42,
            )
            if config.use_pretraining
            else None
        )

        self.contrastive_transform = (
            ContrastiveViewsTransform(
                tokenizer=tokenizer,
                config=config.contrastive,
                seed=None if seed is None else seed + 1001,
            )
            if config.use_contrastive
            else None
        )

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        if "input_ids" not in sample:
            raise KeyError("ComposedFoundationTransform requires sample['input_ids'].")

        out: dict[str, Any] = {}

        if self.pretraining_transform is not None:
            out = _merge_dicts(out, self.pretraining_transform(sample))

        if self.contrastive_transform is not None:
            out = _merge_dicts(out, self.contrastive_transform(sample))

        return out


class ComposedMotifTransform:
    """
    Motif stage:
      - motif-aware labels branch
      - contrastive views branch
    """

    def __init__(
        self,
        tokenizer: NucleotideTokenizer,
        config: ComposedMotifTransformConfig = ComposedMotifTransformConfig(),
        seed: int | None = None,
    ):
        self.tokenizer = tokenizer
        self.config = config

        self.motif_transform = (
            MotifTransform(
                tokenizer=tokenizer,
                config=config.motif,
                seed=seed if seed is not None else 42,
            )
            if config.use_motif
            else None
        )

        self.contrastive_transform = (
            ContrastiveViewsTransform(
                tokenizer=tokenizer,
                config=config.contrastive,
                seed=None if seed is None else seed + 1001,
            )
            if config.use_contrastive
            else None
        )

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        if "input_ids" not in sample:
            raise KeyError("ComposedMotifTransform requires sample['input_ids'].")

        out: dict[str, Any] = {}

        if self.motif_transform is not None:
            out = _merge_dicts(out, self.motif_transform(sample))

        if self.contrastive_transform is not None:
            out = _merge_dicts(out, self.contrastive_transform(sample))

        return out


class ComposedStructureTransform:
    """
    Structure stage:
      - structure-aware labels branch
      - contrastive views branch
    """

    def __init__(
        self,
        tokenizer: NucleotideTokenizer,
        config: ComposedStructureTransformConfig = ComposedStructureTransformConfig(),
        seed: int | None = None,
    ):
        self.tokenizer = tokenizer
        self.config = config

        self.structure_transform = (
            StructureTransform(
                tokenizer=tokenizer,
                config=config.structure,
                seed=seed if seed is not None else 42,
            )
            if config.use_structure
            else None
        )

        self.contrastive_transform = (
            ContrastiveViewsTransform(
                tokenizer=tokenizer,
                config=config.contrastive,
                seed=None if seed is None else seed + 1001,
            )
            if config.use_contrastive
            else None
        )

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        if "input_ids" not in sample:
            raise KeyError("ComposedStructureTransform requires sample['input_ids'].")

        out: dict[str, Any] = {}

        if self.structure_transform is not None:
            out = _merge_dicts(out, self.structure_transform(sample))

        if self.contrastive_transform is not None:
            out = _merge_dicts(out, self.contrastive_transform(sample))

        return out


class ComposedMutationTransform:
    """
    Mutation stage:
      - mutation-aware transform only
    """

    def __init__(
        self,
        tokenizer: NucleotideTokenizer,
        config: ComposedMutationTransformConfig = ComposedMutationTransformConfig(),
        seed: int | None = None,
    ):
        self.tokenizer = tokenizer
        self.config = config

        self.mutation_transform = MutationTransform(
            tokenizer=tokenizer,
            config=config.mutation,
            seed=seed if seed is not None else 42,
        )

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        # mutation transform needs raw sequence or input_ids depending on upstream dataset/transform
        if "input_ids" not in sample and "sequence" not in sample:
            raise KeyError(
                "ComposedMutationTransform requires sample['input_ids'] or sample['sequence']."
            )
        return self.mutation_transform(sample)


if __name__ == "__main__":
    from tokenizer import TokenizerConfig

    tokenizer = NucleotideTokenizer(
        TokenizerConfig(
            add_bos=True,
            add_eos=True,
            map_t_to_u=True,
            allow_ambiguous_iupac=True,
        )
    )

    sample = {
        "sequence": "ACGUAACCGGUUACGU",
        "input_ids": tokenizer.encode_to_tensor("ACGUAACCGGUUACGU"),
        "motif_spans": [(4, 8)],
    }

    foundation_transform = ComposedFoundationTransform(tokenizer=tokenizer, seed=42)
    motif_transform = ComposedMotifTransform(tokenizer=tokenizer, seed=42)
    mutation_transform = ComposedMutationTransform(tokenizer=tokenizer, seed=42)

    foundation_out = foundation_transform(sample)
    motif_out = motif_transform(sample)
    mutation_out = mutation_transform(sample)

    print("FOUNDATION OUTPUT KEYS:")
    print(sorted(foundation_out.keys()))

    print("\nMOTIF OUTPUT KEYS:")
    print(sorted(motif_out.keys()))

    print("\nMUTATION OUTPUT KEYS:")
    print(sorted(mutation_out.keys()))