"""
download_physionet.py
Script untuk mengunduh sampel dataset EKG 12-lead resmi dari PhysioNet
(Database: "A large scale 12-lead electrocardiogram database for arrhythmia study v1.0.0")
secara selektif menggunakan library `wfdb` TANPA perlu download file ZIP 2.3 GB.

Script ini otomatis:
1. Membaca daftar rekaman langsung dari server PhysioNet (`ecg-arrhythmia/1.0.0`).
2. Mengecek header (.hea) untuk mengambil rekaman berlabel SNOMED-CT resmi:
   - Bradikardia : 426177001 (Sinus Bradycardia) / 426627000 (Bradycardia)
   - Takikardia  : 427084000 (Sinus Tachycardia) / 426761007 (SVT)
3. Mengunduh hanya sejumlah target file per kelas (default: 50 per kelas = 100 file).
4. Menyimpan sinyal 12-lead ke format `.txt` yang 100% kompatibel dengan `ecg_utils.py`, `train.py`, dan `app.py`.

Cara pakai:
    pip install wfdb
    python download_physionet.py --per_class 50 --out_dir dataset
"""

from __future__ import annotations

import argparse
import os
import urllib.request
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import wfdb

BASE_URL = "https://physionet.org/files/ecg-arrhythmia/1.0.0"

# Kode SNOMED-CT resmi dari ConditionNames_SNOMED-CT.csv di PhysioNet ecg-arrhythmia
BRADY_CODES: Set[str] = {"426177001", "426627000"}
TACHY_CODES: Set[str] = {"427084000", "426761007"}

TARGET_LEADS: List[str] = [
    "i", "ii", "iii", "avr", "avl", "avf",
    "v1", "v2", "v3", "v4", "v5", "v6",
]


def fetch_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse_dx_from_comments(comments: List[str]) -> Set[str]:
    """Ambil kode SNOMED-CT dari baris komentar header WFDB (#Dx: ...)."""
    codes: Set[str] = set()
    for line in comments:
        text = line.strip()
        if text.lower().startswith("dx:") or text.lower().startswith("#dx:"):
            raw = text.split(":", 1)[1]
            for part in raw.split(","):
                code = part.strip()
                if code:
                    codes.add(code)
    return codes


def classify_dx(codes: Set[str]) -> Optional[str]:
    """
    Kembalikan 'bradycardia' atau 'tachycardia' hanya jika tidak tumpang tindih
    agar label latih bersih.
    """
    has_brady = bool(codes & BRADY_CODES)
    has_tachy = bool(codes & TACHY_CODES)
    if has_brady and not has_tachy:
        return "bradycardia"
    if has_tachy and not has_brady:
        return "tachycardia"
    return None


def save_record_as_txt(
    record: wfdb.Record,
    out_path: str,
) -> bool:
    """Simpan objek wfdb.Record 12-lead ke file .txt tab-separated."""
    sig = record.p_signal
    if sig is None or sig.ndim != 2 or sig.shape[1] < 12:
        return False

    fs = float(record.fs)
    sig_names = [s.strip().lower() for s in record.sig_name]

    # Urutkan kolom sesuai urutan standar 12-lead dataset pengguna
    col_indices: List[int] = []
    for lead in TARGET_LEADS:
        if lead not in sig_names:
            return False
        col_indices.append(sig_names.index(lead))

    ordered_sig = np.nan_to_num(sig[:, col_indices], nan=0.0)
    n_samples = ordered_sig.shape[0]
    time_s = np.arange(n_samples, dtype=np.float64) / fs

    header = "time_s\ti\tii\tiii\tavr\tavl\tavf\tv1\tv2\tv3\tv4\tv5\tv6  (mV)"
    data = np.column_stack([time_s, ordered_sig])
    np.savetxt(out_path, data, delimiter="\t", fmt="%.4f", header=header, comments="")
    return True


def download_subset(per_class: int = 50, out_dir: str = "dataset") -> None:
    os.makedirs(out_dir, exist_ok=True)
    counts: Dict[str, int] = {"bradycardia": 0, "tachycardia": 0}

    print("[1/3] Mengambil daftar folder rekaman dari PhysioNet (ecg-arrhythmia v1.0.0)...")
    top_records = fetch_text(f"{BASE_URL}/RECORDS").splitlines()
    subfolders = [line.strip().rstrip("/") for line in top_records if line.strip()]
    print(f"      Ditemukan {len(subfolders)} subfolder. Mulai memfilter {per_class} file per kelas...\n")

    for sub in subfolders:
        if counts["bradycardia"] >= per_class and counts["tachycardia"] >= per_class:
            break

        try:
            sub_list = fetch_text(f"{BASE_URL}/{sub}/RECORDS").splitlines()
        except Exception:
            continue

        rec_names = [r.strip() for r in sub_list if r.strip()]
        for rec_name in rec_names:
            if counts["bradycardia"] >= per_class and counts["tachycardia"] >= per_class:
                break

            pn_dir = f"ecg-arrhythmia/1.0.0/{sub}"
            try:
                # Langkah cepat: baca header (.hea) saja dulu (~300 byte) sebelum unduh sinyal
                hdr = wfdb.rdheader(rec_name, pn_dir=pn_dir)
                dx_codes = parse_dx_from_comments(hdr.comments or [])
                label = classify_dx(dx_codes)
                if label is None or counts[label] >= per_class:
                    continue

                out_fname = f"physionet_{rec_name}_{label}.txt"
                out_path = os.path.join(out_dir, out_fname)
                if os.path.exists(out_path):
                    counts[label] += 1
                    continue

                # Unduh sinyal lengkap hanya untuk rekaman yang lolos filter
                rec = wfdb.rdrecord(rec_name, pn_dir=pn_dir)
                if save_record_as_txt(rec, out_path):
                    counts[label] += 1
                    print(
                        f"      [{counts['bradycardia']}/{per_class} Brady | "
                        f"{counts['tachycardia']}/{per_class} Tachy] -> Tersimpan: {out_fname}"
                    )
            except Exception:
                continue

    print("\n[3/3] Selesai!")
    print(f"      Total Bradikardia : {counts['bradycardia']} file")
    print(f"      Total Takikardia  : {counts['tachycardia']} file")
    print(f"      Lokasi folder     : {os.path.abspath(out_dir)}")
    print("      Sekarang kamu bisa langsung jalankan `python train.py --data_dir dataset` atau buka Tab 2 di `app.py`!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unduh subset Bradikardia & Takikardia dari PhysioNet ecg-arrhythmia via wfdb."
    )
    parser.add_argument(
        "--per_class",
        type=int,
        default=50,
        help="Jumlah rekaman per kelas yang diunduh (default: 50 -> total 100 file).",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="dataset",
        help="Folder tujuan penyimpanan file .txt (default: dataset).",
    )
    args = parser.parse_args()
    download_subset(per_class=args.per_class, out_dir=args.out_dir)


if __name__ == "__main__":
    main()