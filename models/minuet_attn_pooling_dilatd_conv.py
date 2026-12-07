import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.utils import reverse_complement


class Minuet(nn.Module):
    def __init__(self, config):
        super().__init__()

        model_kwargs = config.get("train", {}).get("model_kwargs", {})

        filter_size = int(model_kwargs.get("filter_size", 128))
        embed_dim = int(model_kwargs.get("embed_dim", model_kwargs.get("internal_emb_dim", 64)))
        early_hidden_dim = int(model_kwargs.get("early_hidden_dim", 64))
        num_early_layers = int(model_kwargs.get("num_early_layers", model_kwargs.get("num_early_lyr", 2)))
        dropout = float(model_kwargs.get("dropout", 0.5))
        num_tsfm_layers = int(model_kwargs.get("num_tsfm_layers", 2))
        num_heads = int(model_kwargs.get("num_heads", 8))
        ffn_multiplier = float(model_kwargs.get("ffn_multiplier", 4.0))
        tsfm_hidden_dim = int(model_kwargs.get("tsfm_hidden_dim", round(embed_dim * ffn_multiplier)))
        use_dilated_conv = bool(model_kwargs.get("use_dilated_conv", False))
        conv_kernel_size = int(model_kwargs.get("conv_kernel_size", 15))
        dilations = model_kwargs.get("dilations", [1, 2, 4])

        if embed_dim <= 0:
            raise ValueError("train.model_kwargs.embed_dim must be a positive integer.")
        if num_heads <= 0:
            raise ValueError("train.model_kwargs.num_heads must be a positive integer.")
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"train.model_kwargs.embed_dim ({embed_dim}) must be divisible by "
                f"train.model_kwargs.num_heads ({num_heads})."
            )
        if conv_kernel_size <= 0:
            raise ValueError("train.model_kwargs.conv_kernel_size must be a positive integer.")
        if not isinstance(dilations, (list, tuple)) or len(dilations) == 0:
            raise ValueError("train.model_kwargs.dilations must be a non-empty list of positive integers.")
        if any(int(d) <= 0 for d in dilations):
            raise ValueError("train.model_kwargs.dilations must only contain positive integers.")

        self.use_dilated_conv = use_dilated_conv
        self.dilations = [int(d) for d in dilations]

        output_dim = len(config["dataset"]["data_path"])

        if self.use_dilated_conv:
            self.cnn_branches = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv1d(
                            4,
                            filter_size,
                            kernel_size=conv_kernel_size,
                            stride=1,
                            dilation=d,
                            padding=d * (conv_kernel_size - 1) // 2,
                        ),
                        nn.BatchNorm1d(filter_size),
                        nn.ReLU(),
                        nn.Dropout1d(0.3),
                    )
                    for d in self.dilations
                ]
            )
            cnn_out_dim = 2 * filter_size * len(self.dilations)
        else:
            self.cnn_block = nn.Sequential(
                nn.Conv1d(4, filter_size, kernel_size=15, stride=1, padding=1),
                nn.BatchNorm1d(filter_size),
                nn.ReLU(),
                nn.Dropout1d(0.3),
            )
            cnn_out_dim = 2 * filter_size

        self.cnn_projection = nn.Linear(cnn_out_dim, embed_dim)

        self.early_layers = nn.Sequential(
            ResidualBlock(
                feat_in=embed_dim,
                feat_out=embed_dim,
                feat_hidden=early_hidden_dim,
                drop_out=dropout,
                use_norm=True,
            ),
            *(
                ResidualBlock(
                    feat_in=embed_dim,
                    feat_out=embed_dim,
                    feat_hidden=early_hidden_dim,
                    drop_out=dropout,
                    use_norm=True,
                )
                for _ in range(num_early_layers - 1)
            ),
        )

        self.pos_embedding = nn.Parameter(torch.zeros(1, 500, embed_dim), requires_grad=True)
        nn.init.trunc_normal_(self.pos_embedding, std=0.01)

        self.input_dropout = nn.Dropout(dropout)

        self.transformer = nn.Sequential(
            *(
                SwigluAttentionBlock(embed_dim, tsfm_hidden_dim, num_heads, dropout=dropout)
                for _ in range(num_tsfm_layers)
            )
        )

        self.pool_score = nn.Linear(embed_dim, 1, bias=False)

        self.output_layer = nn.Sequential(
            ResidualBlock(
                feat_in=embed_dim,
                feat_out=tsfm_hidden_dim,
                feat_hidden=tsfm_hidden_dim,
                drop_out=dropout,
                use_norm=False,
            ),
            *(
                ResidualBlock(
                    feat_in=tsfm_hidden_dim,
                    feat_out=tsfm_hidden_dim,
                    feat_hidden=tsfm_hidden_dim,
                    drop_out=dropout,
                    use_norm=False,
                )
                for _ in range(num_early_layers - 1)
            ),
            nn.Linear(tsfm_hidden_dim, output_dim, bias=True),
        )

    def forward(self, x_in):
        x = x_in.transpose(1, 2)
        x_rc = reverse_complement(x_in).transpose(1, 2)

        if self.use_dilated_conv:
            x_cnn = torch.cat([branch(x) for branch in self.cnn_branches], dim=1)
            x_cnn_rc = torch.cat([branch(x_rc) for branch in self.cnn_branches], dim=1)
        else:
            x_cnn = self.cnn_block(x)
            x_cnn_rc = self.cnn_block(x_rc)

        x_cnn = torch.cat([x_cnn, x_cnn_rc], dim=1)
        x = x_cnn.transpose(1, 2)
        x = self.cnn_projection(x)

        x = self.early_layers(x)

        seq_len = x.shape[1]
        x = x + self.pos_embedding[:, :seq_len, :]

        x = self.input_dropout(x)
        x = self.transformer(x)

        attn_logits = self.pool_score(x).squeeze(-1)
        attn_weights = torch.softmax(attn_logits, dim=1).unsqueeze(-1)
        pooled = (x * attn_weights).sum(dim=1)
        return self.output_layer(pooled)


class SwiGLUFFN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim) -> None:
        super().__init__()
        self.linear1 = nn.Linear(input_dim, 2 * hidden_dim, bias=True)
        self.linear2 = nn.Linear(hidden_dim, output_dim, bias=True)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        hidden_state = self.linear1(hidden_state)
        x1, x2 = hidden_state.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        return self.linear2(hidden)


class SwigluAttentionBlock(nn.Module):
    def __init__(self, embed_dim, tsfm_hidden_dim, num_heads, dropout=0.0):
        super().__init__()

        self.layer_norm_1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.layer_norm_2 = nn.LayerNorm(embed_dim)
        self.ffn = SwiGLUFFN(embed_dim, tsfm_hidden_dim, embed_dim)
        self.ffn_dropout = nn.Dropout(dropout * 0.5)

    def forward(self, x):
        inp_x = self.layer_norm_1(x)
        attn_output, _ = self.attn(inp_x, inp_x, inp_x, need_weights=False)
        x = x + self.attn_dropout(attn_output)

        ffn_out = self.ffn(self.layer_norm_2(x))
        x = x + self.ffn_dropout(ffn_out)
        return x


class ResidualBlock(nn.Module):
    def __init__(
        self, feat_in=128, feat_out=128, feat_hidden=256, drop_out=0.0, use_norm=True
    ):
        super().__init__()
        if use_norm:
            self.block = nn.Sequential(
                nn.LayerNorm(feat_in),
                nn.LeakyReLU(negative_slope=0.1),
                nn.Dropout(p=drop_out),
                nn.Linear(feat_in, feat_hidden),
                nn.LayerNorm(feat_hidden),
                nn.LeakyReLU(negative_slope=0.1),
                nn.Dropout(p=drop_out),
                nn.Linear(feat_hidden, feat_out),
            )
        else:
            self.block = nn.Sequential(
                nn.LeakyReLU(negative_slope=0.1),
                nn.Dropout(p=drop_out),
                nn.Linear(feat_in, feat_hidden),
                nn.LeakyReLU(negative_slope=0.1),
                nn.Dropout(p=drop_out),
                nn.Linear(feat_hidden, feat_out),
            )

        self.bypass = (
            nn.Linear(feat_in, feat_out) if feat_in != feat_out else nn.Identity()
        )

    def forward(self, input_data):
        return self.block(input_data) + self.bypass(input_data)
