"""Extract frozen embeddings from an open foundation model at label points.

This is the adapter layer. Each model gets a small class with one method,
``embed(chips) -> (N, D) numpy array``. Everything downstream (splits,
probes, metrics) stays the same, which keeps the comparison fair.

The model APIs below follow each project's README at the time of writing.
Check them against the current repository before running, because these
projects change quickly.

    Galileo   : https://github.com/nasaharvest/galileo
    OlmoEarth : https://github.com/allenai/olmoearth_pretrain
    Prithvi   : https://github.com/NASA-IMPACT/Prithvi-EO-2.0 (or TerraTorch)

Input chips are Sentinel-2 time series around each label point, saved by
your own export step as a NumPy array of shape (N, T, H, W, C) together with
a matching table of labels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


class Embedder:
    name = "base"

    def embed(self, chips: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class GalileoEmbedder(Embedder):
    """Galileo encoder loaded through the repository's single file module.

    Clone the repository and download a model folder (for example ``nano``)
    as described in its README, then pass ``--repo`` and ``--weights``.
    """

    name = "galileo"

    def __init__(self, repo: str, weights: str, device: str = "cpu"):
        import sys

        import torch

        sys.path.insert(0, repo)
        from single_file_galileo import Encoder  # type: ignore

        self.torch = torch
        self.device = torch.device(device)
        self.model = Encoder.load_from_folder(Path(weights), device=self.device).eval()

    def embed(self, chips: np.ndarray) -> np.ndarray:
        # Galileo expects its own MaskedOutput structure. The repository
        # provides a helper that builds it from Sentinel-2 bands and
        # normalises with pretraining statistics. Build inputs with that
        # helper, run the encoder, then average the returned tokens.
        raise NotImplementedError(
            "Fill in using the input helper and pooling shown in the Galileo README."
        )


EMBEDDERS = {"galileo": GalileoEmbedder}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=EMBEDDERS, required=True)
    ap.add_argument("--chips", required=True, help=".npy array (N, T, H, W, C)")
    ap.add_argument("--repo", help="path to a cloned model repository")
    ap.add_argument("--weights", help="path to model weights folder or file")
    ap.add_argument("--out", required=True, help="output .npy of embeddings")
    args = ap.parse_args()

    chips = np.load(args.chips)
    embedder = EMBEDDERS[args.model](repo=args.repo, weights=args.weights)
    batch, out = 32, []
    for i in range(0, len(chips), batch):
        out.append(embedder.embed(chips[i : i + batch]))
    np.save(args.out, np.concatenate(out))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
