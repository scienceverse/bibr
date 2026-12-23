"""Multitask paper classifier architectures (v1 mean-pool and v2 hierarchical attention-pool).

Vendored into bibr (mirroring ``_section_minilm_arch.py``) so the inference/product repo
can load trained checkpoints without depending on bibr-training. Both architectures build
their encoder from config only (``AutoModel.from_config``) so base weights are never
downloaded before being overwritten by ``load_state_dict``.
"""

from __future__ import annotations

from bibr.utils.ml_extra import ml_import_error

try:
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel
except ImportError as e:  # pragma: no cover
    raise ml_import_error("ML paper classification") from e

# Legacy general-domain default; loaders override from the bundle's inference_config.json.
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


def _hidden_size(encoder: nn.Module) -> int:
    """The classifier heads need the output width of a transformer encoder."""
    width = getattr(getattr(encoder, "config", None), "hidden_size", None)
    if width is None or int(width) < 1:
        raise ValueError("paper classifier encoder needs a positive config.hidden_size")
    return int(width)


class PaperClassifierMultitaskModel(nn.Module):
    """Legacy v1 shared transformer encoder with flat OECD L1, L2, and paper_type heads."""

    def __init__(
        self,
        num_l1: int,
        num_l2: int,
        num_paper_type: int,
        encoder_name: str = ENCODER,
        dropout: float = 0.1,
        encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if num_l1 < 1 or num_l2 < 1 or num_paper_type < 1:
            raise ValueError("head dimensions must each be at least 1")

        if encoder is not None:
            self.encoder = encoder
        else:
            from bibr.utils.hf_cache import disable_hf_cache_symlinks_on_windows

            disable_hf_cache_symlinks_on_windows()
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(encoder_name))

        hidden = _hidden_size(self.encoder)
        self.dropout = nn.Dropout(dropout)
        self.l1_head = nn.Linear(hidden, num_l1)
        self.l2_head = nn.Linear(hidden, num_l2)
        self.paper_type_head = nn.Linear(hidden, num_paper_type)

    def _pooled(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        last: torch.Tensor = outputs.last_hidden_state  # (B, T, H)
        mask = attention_mask.unsqueeze(-1).float()  # (B, T, 1)
        summed = (last * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        return summed / denom  # mean pool, (B, H)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        pooled = self.dropout(self._pooled(input_ids, attention_mask))
        return {
            "l1_logits": self.l1_head(pooled),
            "l2_logits": self.l2_head(pooled),
            "paper_type_logits": self.paper_type_head(pooled),
        }


class TaskAttentionPool(nn.Module):
    """Learned layer-mix over last K encoder layers + masked attention pooling + mean pooling."""

    def __init__(self, hidden_size: int, num_mix_layers: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        self.num_mix_layers = num_mix_layers
        self.layer_weights = nn.Parameter(torch.zeros(num_mix_layers))
        self.attn_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self, hidden_states: tuple[torch.Tensor, ...], attention_mask: torch.Tensor
    ) -> torch.Tensor:
        k = min(self.num_mix_layers, len(hidden_states))
        stacked = torch.stack(hidden_states[-k:], dim=0)
        weights = torch.softmax(self.layer_weights[-k:], dim=0).view(k, 1, 1, 1)
        h = (stacked * weights).sum(dim=0)

        mask_f = attention_mask.unsqueeze(-1).to(h.dtype)
        denom = mask_f.sum(dim=1).clamp(min=1e-6)
        mean_vec = (h * mask_f).sum(dim=1) / denom

        scores = self.attn_proj(h).squeeze(-1)
        pad_penalty = (1.0 - attention_mask.to(scores.dtype)) * (-1e4)
        attn_weights = torch.softmax(scores + pad_penalty, dim=-1).unsqueeze(-1)
        attn_vec = (h * attn_weights).sum(dim=1)

        pooled: torch.Tensor = self.out_proj(torch.cat([attn_vec, mean_vec], dim=-1))
        return pooled


class PaperClassifierV2Model(nn.Module):
    """V2 multilingual encoder + task-specific attention pooling + hierarchical L1->L2 head."""

    def __init__(
        self,
        num_l1: int,
        num_l2: int,
        num_paper_type: int,
        l2_parent_ids: list[int] | None = None,
        encoder_name: str = "jhu-clsp/mmBERT-small",
        dropout: float = 0.0,
        num_mix_layers: int = 4,
        encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if num_l1 < 1 or num_l2 < 1 or num_paper_type < 1:
            raise ValueError("head dimensions must each be at least 1")

        if encoder is not None:
            self.encoder = encoder
        else:
            from bibr.utils.hf_cache import disable_hf_cache_symlinks_on_windows

            disable_hf_cache_symlinks_on_windows()
            cfg = AutoConfig.from_pretrained(encoder_name)
            cfg.output_hidden_states = True
            if hasattr(cfg, "reference_compile"):
                cfg.reference_compile = False
            self.encoder = AutoModel.from_config(cfg)

        hidden = _hidden_size(self.encoder)
        self.num_mix_layers = num_mix_layers
        self.oecd_pool = TaskAttentionPool(hidden, num_mix_layers=num_mix_layers, dropout=dropout)
        self.pt_pool = TaskAttentionPool(hidden, num_mix_layers=num_mix_layers, dropout=dropout)
        self.l1_head = nn.Linear(hidden, num_l1)
        self.l2_head = nn.Sequential(
            nn.Linear(hidden + num_l1, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_l2),
        )
        self.paper_type_head = nn.Linear(hidden, num_paper_type)
        parents = l2_parent_ids if l2_parent_ids is not None else [0] * num_l2
        self.register_buffer(
            "l2_parent_ids", torch.tensor(parents, dtype=torch.long), persistent=True
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        enc_out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden_states = enc_out.hidden_states
        oecd_vec = self.oecd_pool(hidden_states, attention_mask)
        pt_vec = self.pt_pool(hidden_states, attention_mask)
        l1_logits = self.l1_head(oecd_vec)
        l2_logits = self.l2_head(torch.cat([oecd_vec, l1_logits], dim=-1))
        pt_logits = self.paper_type_head(pt_vec)
        return {
            "l1_logits": l1_logits,
            "l2_logits": l2_logits,
            "paper_type_logits": pt_logits,
        }
