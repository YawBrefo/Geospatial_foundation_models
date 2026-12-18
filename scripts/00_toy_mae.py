"""A minimal masked autoencoder (MAE) for multispectral patches.

Purpose: understand self supervised pretraining by building it once from
scratch before using large pretrained models. It follows He et al. (2022),
"Masked Autoencoders Are Scalable Vision Learners", reduced to a few hundred
lines and small enough to train on a laptop CPU.

Usage
-----
    # Quick check with random data (runs in about a minute on CPU)
    python scripts/00_toy_mae.py --synthetic --epochs 2

    # Real data: EuroSAT multispectral (13 Sentinel-2 bands) via TorchGeo
    pip install torchgeo
    python scripts/00_toy_mae.py --data-root data/eurosat --epochs 20

After pretraining, the script fits a linear probe on frozen encoder features
(EuroSAT only) so you can compare it with a randomly initialised encoder.
"""
from __future__ import annotations

import argparse
import math

import torch
import torch.nn as nn


# ---- model ----
def patchify(x: torch.Tensor, p: int) -> torch.Tensor:
    ''' 
    This function cuts a batch of images into square patches and flattens 
    each patch into a vector. It is the standard first step in a Vision Transformer (ViT) 
    or a masked autoencoder (MAE), where each patch becomes one token.
    '''
    """(B, C, H, W) -> (B, N, p*p*C)."""
    B, C, H, W = x.shape

    # Split the grid.
    x = x.reshape(B, C, H // p, p, W // p, p)

    # Reorder the axes and flatten the patches.
    return x.permute(0, 2, 4, 3, 5, 1).reshape(B, (H // p) * (W // p), p * p * C)


def sincos_pos_embed(n_tokens: int, dim: int) -> torch.Tensor:
    '''
    This function builds a fixed position label for every patch token.
    '''
    """Fixed 2D sine-cosine position embedding, shape (1, N, dim)."""
    # We assume the tokens are arranged in a square grid, so we can compute the side length of the grid.
    side = int(math.isqrt(n_tokens))

    # Create a meshgrid of coordinates for the grid.
    ys, xs = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")

    # Compute the angular frequencies for the sine and cosine functions.
    omega = 1.0 / (10000 ** (torch.arange(dim // 4) / (dim // 4)))
    parts = []
    for pos in (ys.flatten(), xs.flatten()):
        out = pos[:, None].float() * omega[None]
        parts += [torch.sin(out), torch.cos(out)]
    return torch.cat(parts, dim=1)[None]


class Block(nn.Module):
    # A simple transformer block with multi-head self-attention and a feedforward network.
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim)
        )

    def forward(self, x):
        h = self.n1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class TinyMAE(nn.Module):
    # A minimal masked autoencoder for multispectral patches.
    def __init__(self, img=64, patch=8, chans=13, dim=192, depth=6, heads=3,
                 dec_dim=128, dec_depth=2, mask_ratio=0.75):
        super().__init__()
        # Store the patch size and mask ratio for later use.
        self.patch, self.mask_ratio = patch, mask_ratio

        # Compute the number of patches in the image.
        n = (img // patch) ** 2

        # Define the embedding layer that maps each patch to a vector of size `dim`.
        self.embed = nn.Linear(patch * patch * chans, dim)

        # Define the positional embedding for the patches using sine and cosine functions.
        self.register_buffer("pos", sincos_pos_embed(n, dim))

        # Define the encoder as a list of transformer blocks.
        self.encoder = nn.ModuleList([Block(dim, heads) for _ in range(depth)])

        # Define a layer normalization for the encoder output.
        self.enc_norm = nn.LayerNorm(dim)

        # Define the decoder that maps the encoder output to a lower-dimensional space.
        self.to_dec = nn.Linear(dim, dec_dim)
        
        # Define a learnable mask token that will be used to fill in the masked patches during decoding.
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))

        # Define the positional embedding for the decoder using sine and cosine functions.
        self.register_buffer("dec_pos", sincos_pos_embed(n, dec_dim))

        # Define the decoder as a list of transformer blocks.
        self.decoder = nn.ModuleList([Block(dec_dim, 4) for _ in range(dec_depth)])

        # Define a layer normalization for the decoder output.
        self.dec_norm = nn.LayerNorm(dec_dim)

        # Define the final linear layer that maps the decoder output to the original patch size.
        self.head = nn.Linear(dec_dim, patch * patch * chans)

        # Initialize the mask token with a normal distribution.
        nn.init.normal_(self.mask_token, std=0.02)

    def random_mask(self, x):
        # Randomly mask a fraction of the input tokens and return the kept tokens, 
        # the mask, and the indices to restore the original order.
        B, N, D = x.shape
        # Compute the number of tokens to keep based on the mask ratio.
        keep = int(N * (1 - self.mask_ratio))
        # Generate random noise for each token and sort it to create a random permutation of the tokens.
        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = noise.argsort(dim=1)
        ids_restore = ids_shuffle.argsort(dim=1)
        ids_keep = ids_shuffle[:, :keep]
        x_kept = torch.gather(x, 1, ids_keep[..., None].expand(-1, -1, D))
        # Create a mask tensor where 1 indicates a masked token and 0 indicates a kept token.
        mask = torch.ones(B, N, device=x.device)
        mask[:, :keep] = 0
        mask = torch.gather(mask, 1, ids_restore)  # 1 = masked
        return x_kept, mask, ids_restore

    def encode(self, imgs, mask=True):
        # Encode the input images into latent representations, optionally applying random masking.
        x = self.embed(patchify(imgs, self.patch)) + self.pos
        if mask:
            x, m, ids = self.random_mask(x)
        else:
            m, ids = None, None
        for blk in self.encoder:
            x = blk(x)
        return self.enc_norm(x), m, ids

    def forward(self, imgs):
        # Forward pass through the model: encode the images, decode the latent representations,
        # and compute the reconstruction loss against the original images.
        latent, mask, ids_restore = self.encode(imgs, mask=True)
        x = self.to_dec(latent)
        B, N = ids_restore.shape
        fill = self.mask_token.expand(B, N - x.shape[1], -1)
        x = torch.cat([x, fill], dim=1)
        x = torch.gather(x, 1, ids_restore[..., None].expand(-1, -1, x.shape[2]))
        x = x + self.dec_pos
        for blk in self.decoder:
            x = blk(x)
        pred = self.head(self.dec_norm(x))
        target = patchify(imgs, self.patch)
        # Normalised pixel targets per patch, as in the MAE paper
        mean, var = target.mean(-1, keepdim=True), target.var(-1, keepdim=True)
        target = (target - mean) / (var + 1e-6).sqrt()
        loss = ((pred - target) ** 2).mean(-1)
        return (loss * mask).sum() / mask.sum()

    @torch.no_grad()
    def features(self, imgs):
        """Mean pooled encoder tokens without masking, for probing."""
        latent, _, _ = self.encode(imgs, mask=False)
        return latent.mean(dim=1)


# ---- data ----
def synthetic_loader(n=512, chans=13, img=64, batch=32):
    # Create a synthetic dataset of random images and labels for testing the model.
    x = torch.randn(n, chans, img, img)
    y = torch.randint(0, 10, (n,))
    ds = torch.utils.data.TensorDataset(x, y)
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True), None


def eurosat_loaders(root, batch=64):
    # Load the EuroSAT dataset using TorchGeo and prepare data loaders for training and testing.
    from torchgeo.datasets import EuroSAT  # imported here so --synthetic needs no torchgeo

    def to_tensors(sample):
        img = sample["image"].float() / 10000.0  # reflectance scale
        return img, sample["label"]

    def collate(batch_):
        imgs, labels = zip(*[to_tensors(s) for s in batch_])
        return torch.stack(imgs), torch.tensor(labels)

    tr = EuroSAT(root, split="train", download=True)
    te = EuroSAT(root, split="test", download=True)
    def mk(ds, sh):
        return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=sh, collate_fn=collate)
    return mk(tr, True), mk(te, False)


def linear_probe(model, train_loader, test_loader, device):
    # Train a linear classifier on the frozen encoder features and evaluate its accuracy on the test set.
    from sklearn.linear_model import LogisticRegression

    def collect(loader):
        # Collect features and labels from the data loader using the model's encoder.
        X, Y = [], []
        for imgs, y in loader:
            X.append(model.features(imgs.to(device)).cpu())
            Y.append(y)
        return torch.cat(X).numpy(), torch.cat(Y).numpy()

    model.eval()
    Xtr, ytr = collect(train_loader)
    Xte, yte = collect(test_loader)
    clf = LogisticRegression(max_iter=3000).fit(Xtr, ytr)
    return clf.score(Xte, yte)


# ---- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--data-root", default="data/eurosat")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--mask-ratio", type=float, default=0.75)
    args = ap.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.synthetic:
        train_loader, test_loader = synthetic_loader()
    else:
        train_loader, test_loader = eurosat_loaders(args.data_root)

    model = TinyMAE(mask_ratio=args.mask_ratio).to(device)
    print(f"Encoder parameters: {sum(p.numel() for p in model.encoder.parameters())/1e6:.2f}M")

    if test_loader is not None:
        baseline = linear_probe(TinyMAE().to(device), train_loader, test_loader, device)
        print(f"Linear probe, random encoder: {baseline:.3f}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    for epoch in range(args.epochs):
        model.train()
        total, steps = 0.0, 0
        for imgs, _ in train_loader:
            loss = model(imgs.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, steps = total + loss.item(), steps + 1
        print(f"epoch {epoch + 1:3d}  reconstruction loss {total / steps:.4f}")

    if test_loader is not None:
        acc = linear_probe(model, train_loader, test_loader, device)
        print(f"Linear probe, MAE pretrained encoder: {acc:.3f}")
    torch.save(model.state_dict(), "tiny_mae.pt")


if __name__ == "__main__":
    main()
