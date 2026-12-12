"""FT-Transformer tabular baseline implemented in PyTorch.

Follows Gorishniy et al. (NeurIPS 2021) for mixed categorical and numerical tabular inputs,
supporting both binary classification (SCMS) and 3-class classification (SynDelay).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score
from torch.utils.data import DataLoader, TensorDataset


class _FTTransformerNet(nn.Module):
    """Feature Tokenizer + Transformer encoder for tabular data."""

    def __init__(
        self,
        cat_cardinalities: List[int],
        n_num: int,
        n_classes: int,
        d_token: int = 64,
        n_layers: int = 3,
        n_heads: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.cat_embeddings = nn.ModuleList(
            [nn.Embedding(card, d_token) for card in cat_cardinalities]
        )
        self.n_num = n_num
        if n_num > 0:
            self.num_weight = nn.Parameter(torch.empty(n_num, d_token))
            self.num_bias = nn.Parameter(torch.zeros(n_num, d_token))
            nn.init.xavier_uniform_(self.num_weight)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.head_norm = nn.LayerNorm(d_token)
        out_dim = 1 if n_classes == 2 else n_classes
        self.head = nn.Linear(d_token, out_dim)

    def forward(self, x_cat: torch.Tensor, x_num: torch.Tensor) -> torch.Tensor:
        tokens = []
        batch_size = x_cat.shape[0] if x_cat.numel() > 0 else x_num.shape[0]
        tokens.append(self.cls_token.expand(batch_size, -1, -1))

        if len(self.cat_embeddings) > 0:
            cat_tok = torch.stack(
                [emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeddings)],
                dim=1,
            )
            tokens.append(cat_tok)

        if self.n_num > 0:
            num_tok = x_num.unsqueeze(-1) * self.num_weight.unsqueeze(0) + self.num_bias.unsqueeze(0)
            tokens.append(num_tok)

        seq = torch.cat(tokens, dim=1)
        encoded = self.encoder(seq)
        cls_out = self.head_norm(encoded[:, 0, :])
        return self.head(cls_out)


class FTTransformerClassifier:
    """Scikit-learn-style wrapper around FT-Transformer with early stopping."""

    def __init__(
        self,
        cat_features: List[str],
        num_features: List[str],
        n_classes: int = 2,
        d_token: int = 64,
        n_layers: int = 3,
        n_heads: int = 4,
        dropout: float = 0.15,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        max_epochs: int = 60,
        patience: int = 10,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        self.cat_features = list(cat_features)
        self.num_features = list(num_features)
        self.n_classes = int(n_classes)
        self.d_token = d_token
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.cat_maps_: Dict[str, Dict[str, int]] = {}
        self.num_medians_: Dict[str, float] = {}
        self.num_means_: Dict[str, float] = {}
        self.num_stds_: Dict[str, float] = {}
        self.model_: Optional[_FTTransformerNet] = None

    def _fit_preprocessors(self, df: pd.DataFrame) -> None:
        self.cat_maps_ = {}
        for col in self.cat_features:
            cats = sorted(df[col].fillna("Missing").astype(str).unique().tolist())
            self.cat_maps_[col] = {c: idx + 1 for idx, c in enumerate(cats)}

        self.num_medians_ = {}
        self.num_means_ = {}
        self.num_stds_ = {}
        for col in self.num_features:
            vals = pd.to_numeric(df[col], errors="coerce")
            med = float(vals.median()) if vals.notna().any() else 0.0
            filled = vals.fillna(med)
            mean = float(filled.mean())
            std = float(filled.std())
            if not np.isfinite(std) or std < 1e-8:
                std = 1.0
            self.num_medians_[col] = med
            self.num_means_[col] = mean
            self.num_stds_[col] = std

    def _transform_arrays(self, df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(df)
        if self.cat_features:
            cat_arr = np.zeros((n, len(self.cat_features)), dtype=np.int64)
            for j, col in enumerate(self.cat_features):
                mapping = self.cat_maps_[col]
                vals = df[col].fillna("Missing").astype(str)
                cat_arr[:, j] = vals.map(mapping).fillna(0).astype(np.int64).to_numpy()
            x_cat = torch.from_numpy(cat_arr)
        else:
            x_cat = torch.zeros((n, 0), dtype=torch.long)

        if self.num_features:
            num_arr = np.zeros((n, len(self.num_features)), dtype=np.float32)
            for j, col in enumerate(self.num_features):
                vals = pd.to_numeric(df[col], errors="coerce").fillna(self.num_medians_[col])
                num_arr[:, j] = ((vals - self.num_means_[col]) / self.num_stds_[col]).to_numpy(
                    dtype=np.float32
                )
            x_num = torch.from_numpy(num_arr)
        else:
            x_num = torch.zeros((n, 0), dtype=torch.float32)

        return x_cat, x_num

    def fit(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray,
        val_df: Optional[pd.DataFrame] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "FTTransformerClassifier":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self._fit_preprocessors(train_df)
        x_cat_tr, x_num_tr = self._transform_arrays(train_df)
        y_tr_arr = np.asarray(y_train)

        cardinalities = [len(self.cat_maps_[col]) + 1 for col in self.cat_features]
        self.model_ = _FTTransformerNet(
            cat_cardinalities=cardinalities,
            n_num=len(self.num_features),
            n_classes=self.n_classes,
            d_token=self.d_token,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            dropout=self.dropout,
        ).to(self.device)

        if self.n_classes == 2:
            n_pos = max(float(np.sum(y_tr_arr == 1)), 1.0)
            n_neg = max(float(np.sum(y_tr_arr == 0)), 1.0)
            pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=self.device)
            criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            y_tensor = torch.tensor(y_tr_arr, dtype=torch.float32)
        else:
            counts = np.bincount(y_tr_arr.astype(int), minlength=self.n_classes).astype(float)
            weights = len(y_tr_arr) / (self.n_classes * np.maximum(counts, 1.0))
            class_w = torch.tensor(weights, dtype=torch.float32, device=self.device)
            criterion = nn.CrossEntropyLoss(weight=class_w)
            y_tensor = torch.tensor(y_tr_arr, dtype=torch.long)

        loader = DataLoader(
            TensorDataset(x_cat_tr, x_num_tr, y_tensor),
            batch_size=self.batch_size,
            shuffle=True,
        )
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        best_score = -np.inf
        best_state = None
        stale_epochs = 0

        for _ in range(self.max_epochs):
            self.model_.train()
            for bx_cat, bx_num, by in loader:
                bx_cat = bx_cat.to(self.device)
                bx_num = bx_num.to(self.device)
                by = by.to(self.device)

                optimizer.zero_grad()
                logits = self.model_(bx_cat, bx_num)
                if self.n_classes == 2:
                    loss = criterion(logits.squeeze(-1), by)
                else:
                    loss = criterion(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 1.0)
                optimizer.step()

            if val_df is not None and y_val is not None and len(val_df) > 0:
                val_probs = self.predict_proba(val_df)
                if self.n_classes == 2:
                    score = (
                        float(average_precision_score(y_val, val_probs[:, 1]))
                        if len(np.unique(y_val)) > 1
                        else 0.0
                    )
                else:
                    preds = np.argmax(val_probs, axis=1)
                    score = float(f1_score(y_val, preds, average="macro"))

                if score > best_score:
                    best_score = score
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()
                    }
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= self.patience:
                        break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("FTTransformerClassifier must be fitted before prediction.")
        self.model_.eval()
        x_cat, x_num = self._transform_arrays(df)
        loader = DataLoader(
            TensorDataset(x_cat, x_num), batch_size=self.batch_size * 2, shuffle=False
        )
        outputs = []
        for bx_cat, bx_num in loader:
            logits = self.model_(bx_cat.to(self.device), bx_num.to(self.device))
            if self.n_classes == 2:
                p1 = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
                probs = np.column_stack([1.0 - p1, p1])
            else:
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
            outputs.append(probs)
        return np.vstack(outputs)
