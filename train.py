"""
train.py
Script CLI untuk melatih dan mengevaluasi model 1D-CNN + BiLSTM
pada dataset EKG 12-lead (.txt) Bradikardia vs Takikardia.

Contoh penggunaan:
    python train.py --data_dir dataset --epochs 25 --save_path models/cnn_lstm_ecg.pt
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from ecg_utils import CLASS_NAMES, load_dataset_from_folder
from model_cnn_lstm import ECGCnnLstm, augment_ecg_batch, save_checkpoint


def split_train_test(
    X: np.ndarray,
    y: np.ndarray,
    groups: List[str],
    test_size: float = 0.25,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Memisahkan data latih & uji.
    Jika jumlah file per kelas >= 2, gunakan GroupShuffleSplit berdasarkan nama file
    agar tidak ada window dari pasien/rekaman yang sama bocor ke data uji.
    """
    unique_files = sorted(set(groups))
    file_labels = []
    for uf in unique_files:
        idx = groups.index(uf)
        file_labels.append(int(y[idx]))

    # Cek apakah setiap kelas punya minimal 2 file unik
    class_counts = {c: file_labels.count(c) for c in set(file_labels)}
    can_group_split = len(class_counts) >= 2 and min(class_counts.values()) >= 2

    if can_group_split:
        # Pastikan test split memiliki kedua kelas
        for attempt_seed in range(seed, seed + 50):
            gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=attempt_seed)
            train_idx, test_idx = next(gss.split(X, y, groups=groups))
            if len(np.unique(y[train_idx])) == 2 and len(np.unique(y[test_idx])) == 2:
                return (
                    X[train_idx], X[test_idx], y[train_idx], y[test_idx],
                    "File-level GroupSplit (tanpa data leakage antar rekaman)",
                )

    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(sss.split(X, y))
    return (
        X[train_idx], X[test_idx], y[train_idx], y[test_idx],
        "Window-level StratifiedSplit (tambah jumlah file untuk file-level split)",
    )


def train_and_evaluate(
    data_dir: str,
    save_path: str = "models/cnn_lstm_ecg.pt",
    target_fs: float = 250.0,
    window_sec: float = 4.0,
    stride_sec: float = 1.0,
    epochs: int = 25,
    batch_size: int = 8,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[1/4] Memuat dataset dari '{data_dir}'...")
    X, y, groups, loaded_files = load_dataset_from_folder(
        data_dir,
        target_fs=target_fs,
        window_sec=window_sec,
        stride_sec=stride_sec,
    )
    print(f"      File terbaca ({len(loaded_files)}): {loaded_files}")
    print(f"      Total window: {len(X)} | Bentuk tensor: {X.shape}")
    print(f"      Distribusi kelas -> Bradikardia (0): {int(np.sum(y == 0))}, Takikardia (1): {int(np.sum(y == 1))}")

    X_train, X_test, y_train, y_test, split_mode = split_train_test(X, y, groups, seed=seed)
    print(f"[2/4] Mode split: {split_mode}")
    print(f"      Train windows: {len(X_train)} | Test windows: {len(X_test)}")

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=min(batch_size, len(test_ds)), shuffle=False)

    model = ECGCnnLstm(in_channels=X.shape[1], num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    print(f"[3/4] Memulai training pada device: {device.upper()} selama {epochs} epoch...")
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            bx = augment_ecg_batch(bx)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * len(by)
            tr_correct += int((out.argmax(dim=1) == by).sum().item())
            tr_total += len(by)

        model.eval()
        va_loss, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(device), by.to(device)
                out = model(bx)
                loss = criterion(out, by)
                va_loss += loss.item() * len(by)
                va_correct += int((out.argmax(dim=1) == by).sum().item())
                va_total += len(by)

        history["train_loss"].append(tr_loss / tr_total)
        history["train_acc"].append(tr_correct / tr_total)
        history["val_loss"].append(va_loss / va_total)
        history["val_acc"].append(va_correct / va_total)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"      Epoch {epoch:02d}/{epochs} | "
                f"Train Loss: {history['train_loss'][-1]:.4f} Acc: {history['train_acc'][-1]*100:.1f}% | "
                f"Val Loss: {history['val_loss'][-1]:.4f} Acc: {history['val_acc'][-1]*100:.1f}%"
            )

    # Evaluasi akhir pada data testing
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            out = model(bx.to(device))
            all_preds.extend(out.argmax(dim=1).cpu().numpy().tolist())
            all_true.extend(by.numpy().tolist())

    cm = confusion_matrix(all_true, all_preds, labels=[0, 1])
    report = classification_report(
        all_true, all_preds, labels=[0, 1],
        target_names=[CLASS_NAMES[0], CLASS_NAMES[1]],
        zero_division=0,
    )

    print("\n[4/4] Hasil Evaluasi Testing:")
    print("Confusion Matrix:\n", cm)
    print("\nClassification Report:\n", report)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    metadata = {
        "in_channels": int(X.shape[1]),
        "num_classes": 2,
        "target_fs": float(target_fs),
        "window_sec": float(window_sec),
        "stride_sec": float(stride_sec),
        "split_mode": split_mode,
        "loaded_files": loaded_files,
        "history": history,
    }
    save_checkpoint(model, save_path, metadata)
    print(f"Model berhasil disimpan ke: {save_path}")

    return {"history": history, "confusion_matrix": cm, "report": report}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 1D-CNN + BiLSTM untuk EKG Bradikardia vs Takikardia")
    parser.add_argument("--data_dir", type=str, default="dataset", help="Folder berisi file .txt EKG")
    parser.add_argument("--save_path", type=str, default="models/cnn_lstm_ecg.pt", help="Lokasi simpan model .pt")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--window_sec", type=float, default=4.0)
    parser.add_argument("--stride_sec", type=float, default=1.0)
    args = parser.parse_args()

    train_and_evaluate(
        data_dir=args.data_dir,
        save_path=args.save_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        window_sec=args.window_sec,
        stride_sec=args.stride_sec,
    )


if __name__ == "__main__":
    main()