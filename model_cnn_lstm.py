"""
model_cnn_lstm.py
Arsitektur PyTorch 1D-CNN + BiLSTM untuk klasifikasi Bradikardia vs Takikardia
dilengkapi Explainable AI (1D Grad-CAM dan 12-Lead Channel Saliency).
Kompatibel penuh dengan Python 3.14 + PyTorch.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ECGCnnLstm(nn.Module):
    """
    Model Hybrid 1D-CNN + Bidirectional LSTM:
    1. Blok 1D-CNN mengekstrak fitur morfologi lokal (gelombang P, kompleks QRS, gelombang T).
    2. Blok BiLSTM memodelkan ketergantungan temporal & ritme antar-detak (interval RR).
    3. Temporal Mean+Max Pooling + Classifier menghasilkan logit 2 kelas (Bradikardia / Takikardia).
    """

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 2,
        lstm_hidden: int = 64,
        lstm_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=15, stride=1, padding=7),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=False),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=11, stride=1, padding=5),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=False),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        # Layer konvolusi terakhir yang digunakan sebagai target 1D Grad-CAM
        self.conv3 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=False),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(dropout),
        )

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 4, 64),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels=12, seq_len)
        feat = self.conv1(x)
        feat = self.conv2(feat)
        feat = self.conv3(feat)  # (batch, 128, seq_len // 8)

        # Ubah ke (batch, time_steps, features) untuk LSTM
        seq = feat.permute(0, 2, 1)
        lstm_out, _ = self.lstm(seq)  # (batch, time_steps, lstm_hidden * 2)

        # Gabungkan rata-rata dan maksimum temporal agar sensitif terhadap kepadatan detak
        mean_pool = torch.mean(lstm_out, dim=1)
        max_pool, _ = torch.max(lstm_out, dim=1)
        combined = torch.cat([mean_pool, max_pool], dim=1)

        logits = self.classifier(combined)
        return logits


class GradCAM1D:
    """
    Explainable AI: 1D Grad-CAM pada layer Conv1D terakhir + 12-Lead Saliency.
    Menggunakan tensor-level backward hook (output.register_hook) agar bebas
    konflik view+inplace pada PyTorch terbaru.
    """

    def __init__(self, model: ECGCnnLstm) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        # Pasang forward hook pada ReLU setelah Conv1d+BN di conv3
        target_layer = self.model.conv3[2]
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, _module, _inp, output: torch.Tensor) -> None:
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self.gradients = grad.detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()

    def explain(
        self,
        x_single: torch.Tensor,
        target_class: int | None = None,
    ) -> Dict[str, object]:
        """
        Parameters
        ----------
        x_single : torch.Tensor, shape (1, C, L)
        target_class : int atau None (jika None, gunakan kelas prediksi tertinggi)

        Returns
        -------
        dict berisi:
          - pred_class : int
          - probs : np.ndarray (2,)
          - cam_1d : np.ndarray (L,) dalam rentang [0, 1]
          - lead_importance : np.ndarray (C,) ter-normalisasi (jumlah = 100%)
        """
        was_training = self.model.training
        self.model.eval()
        self.activations = None
        self.gradients = None

        x_in = x_single.clone().detach().requires_grad_(True)
        self.model.zero_grad()

        with torch.enable_grad():
            if x_in.is_cuda:
                self.model.lstm.train()
            logits = self.model(x_in)
            probs = F.softmax(logits, dim=1).detach().cpu().numpy()[0]
            pred_class = int(np.argmax(probs))
            cls_idx = pred_class if target_class is None else int(target_class)

            score = logits[0, cls_idx]
            score.backward()

        # 1) Hitung 1D Grad-CAM
        if self.activations is None or self.gradients is None:
            cam_np = np.zeros(x_in.shape[2], dtype=np.float32)
        else:
            weights = torch.mean(self.gradients, dim=2, keepdim=True)  # (1, 128, 1)
            cam = torch.sum(weights * self.activations, dim=1, keepdim=True)  # (1, 1, L')
            cam = F.relu(cam)
            cam = F.interpolate(
                cam, size=x_in.shape[2], mode="linear", align_corners=False
            )
            cam_np = cam.squeeze().detach().cpu().numpy()
            cam_max = float(np.max(cam_np))
            if cam_max > 1e-8:
                cam_np = cam_np / cam_max
            else:
                cam_np = np.zeros_like(cam_np)

        # 2) Hitung Lead Importance dari |grad * input| per channel
        input_grad = x_in.grad.detach().cpu().numpy()[0]  # (C, L)
        input_val = x_in.detach().cpu().numpy()[0]
        saliency = np.mean(np.abs(input_grad * input_val), axis=1)  # (C,)
        total_sal = float(np.sum(saliency))
        if total_sal > 1e-12:
            lead_importance = (saliency / total_sal) * 100.0
        else:
            lead_importance = np.full(x_in.shape[1], 100.0 / x_in.shape[1])

        if was_training:
            self.model.train()
        else:
            self.model.eval()

        return {
            "pred_class": pred_class,
            "probs": probs,
            "cam_1d": cam_np.astype(np.float32),
            "lead_importance": lead_importance.astype(np.float32),
        }


def augment_ecg_batch(x: torch.Tensor) -> torch.Tensor:
    """
    Augmentasi ringan khusus sinyal EKG saat training:
    - Gaussian noise kecil
    - Variasi skala amplitudo (0.9 - 1.1x)
    - Pergeseran waktu acak (circular shift kecil)
    """
    noise = torch.randn_like(x) * 0.03
    scale = 0.9 + 0.2 * torch.rand((x.shape[0], 1, 1), device=x.device)
    shift = int(torch.randint(-25, 26, (1,)).item())
    x_aug = torch.roll(x * scale + noise, shifts=shift, dims=2)
    return x_aug


def save_checkpoint(
    model: ECGCnnLstm,
    path: str,
    metadata: Dict[str, object],
) -> None:
    """Simpan bobot model dan konfigurasi ke file .pt."""
    payload = {
        "state_dict": model.state_dict(),
        "metadata": metadata,
    }
    torch.save(payload, path)


def load_checkpoint(path: str, device: str = "cpu") -> Tuple[ECGCnnLstm, Dict[str, object]]:
    """Muat model dan konfigurasi dari file .pt."""
    payload = torch.load(path, map_location=device, weights_only=False)
    meta = payload["metadata"]
    model = ECGCnnLstm(
        in_channels=int(meta.get("in_channels", 12)),
        num_classes=int(meta.get("num_classes", 2)),
        lstm_hidden=int(meta.get("lstm_hidden", 64)),
        lstm_layers=int(meta.get("lstm_layers", 2)),
        dropout=float(meta.get("dropout", 0.3)),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, meta