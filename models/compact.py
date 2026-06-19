import torch
import torch.nn as nn


class PatchTokenizer(nn.Module):
    def __init__(self, channels=2, n_sub=64, n_ant=256, patch_size=(4, 16)):
        super().__init__()
        patch_h, patch_w = patch_size
        if n_sub % patch_h != 0 or n_ant % patch_w != 0:
            raise ValueError("patch_size must divide CSI dimensions")
        self.channels = channels
        self.n_sub = n_sub
        self.n_ant = n_ant
        self.patch_size = (patch_h, patch_w)
        self.grid_size = (n_sub // patch_h, n_ant // patch_w)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.patch_dim = channels * patch_h * patch_w

    def forward(self, x):
        batch, channels, height, width = x.shape
        expected = (self.channels, self.n_sub, self.n_ant)
        if (channels, height, width) != expected:
            raise ValueError(f"Expected [B,{expected[0]},{expected[1]},{expected[2]}], got {x.shape}")
        patch_h, patch_w = self.patch_size
        grid_h, grid_w = self.grid_size
        return (
            x.reshape(batch, channels, grid_h, patch_h, grid_w, patch_w)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(batch, self.num_patches, self.patch_dim)
        )


class CompactParamEncoder(nn.Module):
    def __init__(
        self,
        channels=2,
        n_sub=64,
        n_ant=256,
        patch_size=(4, 16),
        d_model=128,
        nhead=4,
        encoder_layers=2,
        dim_feedforward=512,
        dropout=0.0,
        path_count=3,
        param_dim=5,
    ):
        super().__init__()
        self.tokenizer = PatchTokenizer(channels, n_sub, n_ant, patch_size)
        self.path_count = path_count
        self.param_dim = param_dim
        self.patch_embedding = nn.Linear(self.tokenizer.patch_dim, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.position = nn.Parameter(torch.zeros(1, self.tokenizer.num_patches + 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=encoder_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, path_count * param_dim),
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.position, std=0.02)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, h_normalized):
        patches = self.tokenizer(h_normalized)
        tokens = self.patch_embedding(patches)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat((cls, tokens), dim=1) + self.position
        encoded = self.encoder(tokens)
        out = self.head(encoded[:, 0])
        return out.view(tokens.shape[0], self.path_count, self.param_dim)


def build_model(args):
    return CompactParamEncoder(
        patch_size=(args.patch_h, args.patch_w),
        d_model=args.d_model,
        nhead=args.nhead,
        encoder_layers=args.encoder_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
    )
