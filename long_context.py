# long_context.py 

import torch


def chunk_sequence(x, mask, chunk_size, overlap):
    """
    Splits sequence into overlapping chunks.
    """
    B, L, D = x.shape
    step = chunk_size - overlap

    chunks = []
    masks = []
    positions = []

    for start in range(0, L, step):
        end = min(start + chunk_size, L)

        chunk = x[:, start:end]
        chunk_mask = mask[:, start:end]

        chunks.append(chunk)
        masks.append(chunk_mask)
        positions.append((start, end))

        if end == L:
            break

    return chunks, masks, positions


def merge_chunks(outputs, positions, L):
    """
    Reconstruct sequence from overlapping chunks.
    Uses averaging in overlap regions.
    """
    B, _, D = outputs[0].shape

    full = torch.zeros(B, L, D, device=outputs[0].device)
    count = torch.zeros(B, L, D, device=outputs[0].device)

    for out, (s, e) in zip(outputs, positions):
        full[:, s:e] += out
        count[:, s:e] += 1

    return full / count.clamp_min(1)