"""
ecg_utils.py
Utilitas pemrosesan data EKG 12-lead berformat .txt (tab-separated)
untuk klasifikasi Bradikardia vs Takikardia.
"""

from __future__ import annotations

import glob
import io
import os
import re
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, resample_poly

LEAD_NAMES: List[str] = [
    "i", "ii", "iii", "avr", "avl", "avf",
    "v1", "v2", "v3", "v4", "v5", "v6",
]

CLASS_NAMES: Dict[int, str] = {
    0: "Bradikardia",
    1: "Takikardia",
}


def _clean_column_name(col: str) -> str:
    """Bersihkan nama kolom seperti 'v6  (mV)' menjadi 'v6'."""
    cleaned = re.sub(r"\(.*?\)", "", str(col))
    return cleaned.strip().lower()


def load_ecg_txt(
    source: Union[str, os.PathLike, io.BytesIO, io.StringIO]
) -> Tuple[np.ndarray, np.ndarray, float, List[str]]:
    """
    Membaca file .txt EKG 12-lead.
    Mendukung format tab-separated dengan header:
    time_s  i  ii  iii  avr  avl  avf  v1  v2  v3  v4  v5  v6  (mV)

    Returns
    -------
    time_s : np.ndarray, shape (N,)
    signals : np.ndarray, shape (12, N)  [float32]
    fs : float (sampling rate dalam Hz, misal 500.0)
    leads : List[str] (nama lead yang ditemukan)
    """
    if isinstance(source, (str, os.PathLike)):
        with open(source, "r", encoding="utf-8", errors="replace") as f:
            raw_text = f.read()
    elif hasattr(source, "getvalue"):
        raw = source.getvalue()
        raw_text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    elif hasattr(source, "read"):
        raw = source.read()
        raw_text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    else:
        raise ValueError("Sumber file EKG tidak dikenali.")

    # Coba baca dengan separator tab terlebih dahulu (sesuai format dataset)
    df = pd.read_csv(io.StringIO(raw_text), sep="\t")
    if df.shape[1] < 2:
        # Fallback jika dipisahkan koma atau spasi
        df = pd.read_csv(io.StringIO(raw_text), sep=r"[,\s]+", engine="python")

    # Bersihkan nama kolom
    df.columns = [_clean_column_name(c) for c in df.columns]
    # Hapus kolom kosong (misalnya akibat unit '(mV)' terpisah saat fallback)
    df = df.dropna(axis=1, how="all")

    # Ekstrak kolom waktu
    time_col = None
    for cand in ("time_s", "time", "t", "sec", "seconds"):
        if cand in df.columns:
            time_col = cand
            break

    if time_col is not None:
        time_s = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=np.float64)
        dt = float(np.median(np.diff(time_s))) if len(time_s) > 1 else 0.002
        fs = round(1.0 / dt, 2) if dt > 0 else 500.0
    else:
        fs = 500.0
        time_s = np.arange(len(df), dtype=np.float64) / fs

    # Ambil 12 lead standar jika tersedia, atau semua kolom numerik selain time_s
    available_leads = [c for c in LEAD_NAMES if c in df.columns]
    if not available_leads:
        available_leads = [c for c in df.columns if c != time_col]

    signal_df = df[available_leads].apply(pd.to_numeric, errors="coerce")
    signal_df = signal_df.interpolate(method="linear", limit_direction="both").fillna(0.0)
    signals = signal_df.to_numpy(dtype=np.float32).T  # shape: (C, N)

    return time_s, signals, float(fs), available_leads


def bandpass_filter(
    signals: np.ndarray,
    fs: float = 500.0,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 3,
) -> np.ndarray:
    """
    Bandpass filter Butterworth 0.5–40 Hz untuk menghilangkan baseline wander
    dan noise frekuensi tinggi / powerline interference.
    """
    nyq = 0.5 * fs
    low = max(lowcut / nyq, 1e-4)
    high = min(highcut / nyq, 0.99)
    b, a = butter(order, [low, high], btype="band")

    if signals.ndim == 1:
        return filtfilt(b, a, signals).astype(np.float32)

    filtered = np.zeros_like(signals, dtype=np.float32)
    for ch in range(signals.shape[0]):
        filtered[ch] = filtfilt(b, a, signals[ch])
    return filtered


def normalize_zscore(signals: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalisasi Z-score per channel (lead)."""
    if signals.ndim == 1:
        return ((signals - np.mean(signals)) / (np.std(signals) + eps)).astype(np.float32)
    mean = np.mean(signals, axis=1, keepdims=True)
    std = np.std(signals, axis=1, keepdims=True)
    return ((signals - mean) / (std + eps)).astype(np.float32)


def downsample_signals(
    signals: np.ndarray, orig_fs: float = 500.0, target_fs: float = 250.0
) -> np.ndarray:
    """Downsample sinyal (misal 500 Hz -> 250 Hz) agar training CNN+LSTM lebih cepat."""
    if abs(orig_fs - target_fs) < 1e-3:
        return signals.astype(np.float32)
    up = int(round(target_fs))
    down = int(round(orig_fs))
    gcd = int(np.gcd(up, down))
    up //= gcd
    down //= gcd
    resampled = resample_poly(signals, up, down, axis=-1)
    return resampled.astype(np.float32)


def detect_r_peaks_and_metrics(
    signals: np.ndarray,
    fs: float = 500.0,
    leads: Optional[List[str]] = None,
) -> Dict[str, object]:
    """
    Deteksi R-peak bergaya Pan-Tompkins pada Lead II (atau lead pertama)
    untuk menghasilkan metrik klinis Explainable AI:
    - Jumlah detak (R-peaks)
    - Rata-rata & median RR interval (detik)
    - Estimasi Heart Rate (BPM)
    - SDNN (ms) sebagai indikator variabilitas detak jantung (HRV)
    """
    if signals.ndim == 2:
        lead_idx = 1 if (leads and "ii" in leads) else 0
        if leads and "ii" in leads:
            lead_idx = leads.index("ii")
        lead_sig = signals[lead_idx]
    else:
        lead_sig = signals

    # Bandpass khusus kompleks QRS (5–15 Hz)
    nyq = 0.5 * fs
    b, a = butter(2, [5.0 / nyq, min(15.0 / nyq, 0.99)], btype="band")
    qrs_filt = filtfilt(b, a, lead_sig)

    diff_sig = np.diff(qrs_filt, prepend=qrs_filt[0])
    sq_sig = diff_sig ** 2
    win = max(1, int(0.12 * fs))
    mwi = np.convolve(sq_sig, np.ones(win) / win, mode="same")

    thr = float(np.mean(mwi) + 0.35 * np.std(mwi))
    min_dist = max(1, int(0.24 * fs))  # maksimal ~250 BPM
    peaks, _ = find_peaks(mwi, distance=min_dist, height=thr, prominence=thr * 0.35)

    # Geser setiap puncak ke ekstremum lokal terdekat pada sinyal bandpass (0.5-40 Hz)
    clean_sig = bandpass_filter(lead_sig, fs=fs)
    refined_peaks = []
    search_rad = max(1, int(0.05 * fs))
    for p in peaks:
        left = max(0, p - search_rad)
        right = min(len(clean_sig), p + search_rad + 1)
        local_idx = left + int(np.argmax(np.abs(clean_sig[left:right])))
        refined_peaks.append(local_idx)
    refined_peaks = np.unique(refined_peaks)

    if len(refined_peaks) >= 2:
        rr_intervals = np.diff(refined_peaks) / fs
        mean_rr = float(np.mean(rr_intervals))
        median_rr = float(np.median(rr_intervals))
        hr_bpm = float(60.0 / median_rr) if median_rr > 0 else 0.0
        sdnn_ms = float(np.std(rr_intervals) * 1000.0)
    else:
        rr_intervals = np.array([], dtype=np.float64)
        mean_rr = 0.0
        median_rr = 0.0
        hr_bpm = 0.0
        sdnn_ms = 0.0

    # Interpretasi klinis singkat (AHA standard: <60 bpm bradikardia, >100 bpm takikardia)
    if hr_bpm == 0.0:
        clinical_note = "Puncak R tidak cukup terdeteksi untuk menghitung BPM."
    elif hr_bpm < 60.0:
        clinical_note = (
            f"Laju jantung terukur {hr_bpm:.1f} BPM (< 60 BPM) dengan interval RR "
            f"panjang ({median_rr:.3f} dtk), konsisten dengan kriteria klinis Bradikardia."
        )
    elif hr_bpm > 100.0:
        clinical_note = (
            f"Laju jantung terukur {hr_bpm:.1f} BPM (> 100 BPM) dengan interval RR "
            f"pendek ({median_rr:.3f} dtk), konsisten dengan kriteria klinis Takikardia."
        )
    else:
        clinical_note = (
            f"Laju jantung terukur {hr_bpm:.1f} BPM (rentang 60–100 BPM, interval RR "
            f"{median_rr:.3f} dtk). Keputusan model juga mempertimbangkan morfologi "
            f"gelombang 12-lead dan pola ritme dibanding sampel latih."
        )

    return {
        "r_peaks": refined_peaks,
        "num_beats": int(len(refined_peaks)),
        "rr_intervals": rr_intervals,
        "mean_rr_s": mean_rr,
        "median_rr_s": median_rr,
        "hr_bpm": hr_bpm,
        "sdnn_ms": sdnn_ms,
        "clinical_note": clinical_note,
    }


def infer_label_from_path(filepath: str) -> Optional[int]:
    """
    Deteksi label otomatis dari nama file atau folder:
    - 'brady' / 'bradikardia' -> 0
    - 'tachy' / 'takikardia'  -> 1
    """
    lower = filepath.lower()
    if "brady" in lower or "bradikardia" in lower:
        return 0
    if "tachy" in lower or "takikardia" in lower:
        return 1
    return None


def create_sliding_windows(
    signals: np.ndarray,
    fs: float = 250.0,
    window_sec: float = 4.0,
    stride_sec: float = 1.0,
) -> np.ndarray:
    """
    Memotong sinyal (C, N) menjadi beberapa segmen sliding window (num_win, C, win_len).
    Membantu memperbanyak sampel latih secara legal ketika jumlah file terbatas.
    """
    win_len = int(round(window_sec * fs))
    stride_len = max(1, int(round(stride_sec * fs)))
    n_samples = signals.shape[1]

    if n_samples <= win_len:
        pad_width = win_len - n_samples
        padded = np.pad(signals, ((0, 0), (0, pad_width)), mode="edge")
        return padded[np.newaxis, :, :].astype(np.float32)

    windows = []
    for start in range(0, n_samples - win_len + 1, stride_len):
        windows.append(signals[:, start : start + win_len])

    return np.stack(windows, axis=0).astype(np.float32)


def preprocess_ecg_for_model(
    signals: np.ndarray,
    orig_fs: float = 500.0,
    target_fs: float = 250.0,
    window_sec: float = 4.0,
    stride_sec: float = 1.0,
) -> np.ndarray:
    """Pipeline lengkap: Bandpass -> Downsample -> Z-score -> Sliding Window."""
    filtered = bandpass_filter(signals, fs=orig_fs, lowcut=0.5, highcut=40.0)
    downsampled = downsample_signals(filtered, orig_fs=orig_fs, target_fs=target_fs)
    normed = normalize_zscore(downsampled)
    windows = create_sliding_windows(
        normed, fs=target_fs, window_sec=window_sec, stride_sec=stride_sec
    )
    return windows


def load_dataset_from_folder(
    data_dir: str,
    target_fs: float = 250.0,
    window_sec: float = 4.0,
    stride_sec: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """
    Memindai folder (termasuk subfolder) untuk file .txt EKG.
    Returns
    -------
    X : np.ndarray, shape (M, C, win_len)
    y : np.ndarray, shape (M,)
    file_groups : List[str] (nama file asal tiap window, untuk mencegah data leakage)
    loaded_files : List[str] (daftar file unik yang berhasil dibaca)
    """
    txt_files = sorted(glob.glob(os.path.join(data_dir, "**", "*.txt"), recursive=True))
    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    groups: List[str] = []
    loaded_files: List[str] = []

    for fpath in txt_files:
        label = infer_label_from_path(fpath)
        if label is None:
            continue
        _, signals, orig_fs, _ = load_ecg_txt(fpath)
        windows = preprocess_ecg_for_model(
            signals,
            orig_fs=orig_fs,
            target_fs=target_fs,
            window_sec=window_sec,
            stride_sec=stride_sec,
        )
        X_list.append(windows)
        y_list.append(np.full(len(windows), label, dtype=np.int64))
        fname = os.path.basename(fpath)
        groups.extend([fname] * len(windows))
        loaded_files.append(fname)

    if not X_list:
        raise FileNotFoundError(
            f"Tidak ditemukan file .txt berlabel 'bradycardia'/'tachycardia' di: {data_dir}"
        )

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    return X, y, groups, loaded_files