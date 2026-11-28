"""
app.py
Aplikasi Streamlit: Deteksi Bradikardia & Takikardia Berbasis 1D-CNN + BiLSTM
dengan Explainable AI (1D Grad-CAM, 12-Lead Saliency, & Metrik Klinis RR/BPM).

"""

from __future__ import annotations

import os
import tempfile
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

from ecg_utils import (
    CLASS_NAMES,
    bandpass_filter,
    detect_r_peaks_and_metrics,
    load_dataset_from_folder,
    load_ecg_txt,
    preprocess_ecg_for_model,
)
from model_cnn_lstm import (
    ECGCnnLstm,
    GradCAM1D,
    augment_ecg_batch,
    load_checkpoint,
    save_checkpoint,
)
from train import split_train_test

st.set_page_config(
    page_title="Deteksi EKG Bradikardia & Takikardia (CNN + LSTM + XAI)",
    page_icon="🫀",
    layout="wide",
)

MODEL_DEFAULT_PATH = "models/cnn_lstm_ecg.pt"


def plot_ecg_with_rpeaks(
    time_s: np.ndarray,
    raw_sig: np.ndarray,
    filt_sig: np.ndarray,
    r_peaks: np.ndarray,
    lead_name: str,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 3.6), dpi=110)
    ax.plot(time_s, raw_sig, color="#94a3b8", alpha=0.45, linewidth=0.9, label="Sinyal Mentah")
    ax.plot(time_s, filt_sig, color="#0f766e", linewidth=1.2, label="Bandpass 0.5–40 Hz")
    if len(r_peaks) > 0:
        ax.scatter(
            time_s[r_peaks],
            filt_sig[r_peaks],
            color="#dc2626",
            s=36,
            zorder=5,
            label=f"R-peak ({len(r_peaks)} detak)",
        )
    ax.set_title(f"Sinyal EKG Lead {lead_name.upper()}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Amplitudo (mV)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_gradcam_ecg(
    window_sig: np.ndarray,
    cam_1d: np.ndarray,
    fs: float,
    lead_name: str,
    pred_label: str,
    confidence: float,
) -> plt.Figure:
    t = np.arange(len(window_sig)) / fs
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 4.8), dpi=110, sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    ymin, ymax = float(np.min(window_sig)) - 0.5, float(np.max(window_sig)) + 0.5
    ax1.imshow(
        cam_1d[np.newaxis, :],
        aspect="auto",
        cmap="YlOrRd",
        alpha=0.55,
        extent=[t[0], t[-1], ymin, ymax],
        vmin=0.0,
        vmax=1.0,
    )
    ax1.plot(t, window_sig, color="#0f172a", linewidth=1.15, label=f"Lead {lead_name.upper()} (Z-score)")
    ax1.set_ylim(ymin, ymax)
    ax1.set_ylabel("Amplitudo (Z-score)")
    ax1.set_title(
        f"Explainable AI (1D Grad-CAM) — Prediksi: {pred_label} ({confidence*100:.1f}%)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(True, linestyle="--", alpha=0.25)

    ax2.fill_between(t, 0, cam_1d, color="#ea580c", alpha=0.45)
    ax2.plot(t, cam_1d, color="#c2410c", linewidth=1.2)
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("Waktu dalam Window (detik)")
    ax2.set_ylabel("Skor XAI")
    ax2.grid(True, linestyle="--", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_lead_importance(lead_importance: np.ndarray, lead_names: List[str]) -> plt.Figure:
    order = np.argsort(lead_importance)
    sorted_vals = lead_importance[order]
    sorted_names = [lead_names[i].upper() for i in order]

    fig, ax = plt.subplots(figsize=(5.5, 4.2), dpi=110)
    colors = ["#0284c7" if v < np.max(sorted_vals) * 0.7 else "#dc2626" for v in sorted_vals]
    ax.barh(sorted_names, sorted_vals, color=colors)
    ax.set_xlabel("Kontribusi Relatif (%)")
    ax.set_title("Kontribusi 12-Lead (Channel Saliency)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)
    for idx, val in enumerate(sorted_vals):
        ax.text(val + 0.3, idx, f"{val:.1f}%", va="center", fontsize=8.5)
    fig.tight_layout()
    return fig


def main() -> None:
    st.title("🫀 Deteksi Bradikardia & Takikardia — 1D-CNN + BiLSTM + Explainable AI")
    st.caption(
        "Kompatibel dengan dataset EKG 12-lead berformat .txt (tab-separated, 500 Hz) dan Python 3.14 (PyTorch)."
    )

    with st.sidebar:
        st.header("⚙️ Pengaturan Umum")
        data_dir = st.text_input("Folder Dataset Lokal (.txt)", value="dataset")
        model_path = st.text_input("Path Model (.pt)", value=MODEL_DEFAULT_PATH)
        st.divider()
        st.markdown(
            "**Status Model:** "
            + ("✅ Siap untuk Testing" if os.path.exists(model_path) else "⚠️ Belum dilatih")
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        st.markdown(f"**Device PyTorch:** `{device.upper()}`")

    tab1, tab2, tab3 = st.tabs([
        "📈 1. Eksplorasi Data EKG",
        "🧠 2. Training & Evaluasi (CNN+LSTM)",
        "🎯 3. Testing File Random & Explainable AI",
    ])

    # =========================================================================
    # TAB 1: EKSPLORASI SINYAL EKG
    # =========================================================================
    with tab1:
        st.subheader("Pratinjau & Analisis Awal Sinyal EKG (.txt)")
        uploaded_explore = st.file_uploader(
            "Unggah satu file .txt EKG 12-lead untuk diperiksa",
            type=["txt"],
            key="explore_upload",
        )

        if uploaded_explore is not None:
            time_s, signals, fs, leads = load_ecg_txt(uploaded_explore)
            filtered = bandpass_filter(signals, fs=fs)
            metrics = detect_r_peaks_and_metrics(signals, fs=fs, leads=leads)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Sampling Rate", f"{fs:.0f} Hz")
            c2.metric("Durasi Sinyal", f"{time_s[-1] - time_s[0]:.2f} dtk")
            c3.metric("Estimasi Heart Rate", f"{metrics['hr_bpm']:.1f} BPM")
            c4.metric("Median Interval RR", f"{metrics['median_rr_s']:.3f} dtk")

            st.info(metrics["clinical_note"])

            selected_lead = st.selectbox(
                "Pilih Lead untuk ditampilkan",
                options=leads,
                index=leads.index("ii") if "ii" in leads else 0,
            )
            lead_idx = leads.index(selected_lead)
            fig = plot_ecg_with_rpeaks(
                time_s, signals[lead_idx], filtered[lead_idx], metrics["r_peaks"], selected_lead
            )
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.write(
                "Unggah file seperti `ecg_1_bradycardia.txt` atau `ecg_114_tachycardia.txt` "
                "untuk melihat bentuk gelombang, deteksi R-peak, dan estimasi BPM."
            )

    # =========================================================================
    # TAB 2: TRAINING & EVALUASI MODEL CNN + LSTM
    # =========================================================================
    with tab2:
        st.subheader("Pelatihan Model 1D-CNN + BiLSTM")
        source_mode = st.radio(
            "Sumber Dataset Training",
            options=["Upload beberapa file .txt langsung", "Baca dari Folder Lokal (sidebar)"],
            horizontal=True,
        )

        uploaded_train_files = None
        if source_mode == "Upload beberapa file .txt langsung":
            uploaded_train_files = st.file_uploader(
                "Unggah minimal 2 file Bradikardia & 2 file Takikardia (nama file memuat 'bradycardia' atau 'tachycardia')",
                type=["txt"],
                accept_multiple_files=True,
                key="train_upload",
            )

        col_p1, col_p2, col_p3, col_p4 = st.columns(4)
        epochs = col_p1.number_input("Epochs", min_value=5, max_value=200, value=25, step=5)
        batch_size = col_p2.number_input("Batch Size", min_value=2, max_value=64, value=8, step=2)
        lr = col_p3.selectbox("Learning Rate", options=[1e-2, 3e-3, 1e-3, 5e-4, 1e-4], index=2)
        window_sec = col_p4.slider("Panjang Window (detik)", min_value=2.0, max_value=6.0, value=4.0, step=0.5)

        if st.button("🚀 Mulai Training CNN + LSTM", type="primary"):
            try:
                tmp_dir_obj = None
                active_dir = data_dir

                if source_mode == "Upload beberapa file .txt langsung":
                    if not uploaded_train_files or len(uploaded_train_files) < 2:
                        st.error("Silakan unggah minimal 2 file .txt (terdiri dari kelas bradikardia dan takikardia).")
                        st.stop()
                    tmp_dir_obj = tempfile.TemporaryDirectory()
                    active_dir = tmp_dir_obj.name
                    for uf in uploaded_train_files:
                        with open(os.path.join(active_dir, uf.name), "wb") as f_out:
                            f_out.write(uf.getvalue())

                X, y, groups, loaded_files = load_dataset_from_folder(
                    active_dir, target_fs=250.0, window_sec=window_sec, stride_sec=1.0
                )
                if len(np.unique(y)) < 2:
                    st.error("Dataset harus memiliki kedua kelas: Bradikardia DAN Takikardia.")
                    st.stop()

                X_train, X_test, y_train, y_test, split_mode = split_train_test(X, y, groups, seed=42)
                st.write(
                    f"**File dimuat ({len(loaded_files)}):** {', '.join(loaded_files)}  \n"
                    f"**Total Window:** {len(X)} (Train: {len(X_train)}, Test: {len(X_test)}) | **Split:** {split_mode}"
                )

                train_ds = TensorDataset(
                    torch.tensor(X_train, dtype=torch.float32),
                    torch.tensor(y_train, dtype=torch.long),
                )
                test_ds = TensorDataset(
                    torch.tensor(X_test, dtype=torch.float32),
                    torch.tensor(y_test, dtype=torch.long),
                )
                train_loader = DataLoader(train_ds, batch_size=min(int(batch_size), len(train_ds)), shuffle=True)
                test_loader = DataLoader(test_ds, batch_size=min(int(batch_size), len(test_ds)), shuffle=False)

                model = ECGCnnLstm(in_channels=X.shape[1], num_classes=2).to(device)
                criterion = nn.CrossEntropyLoss()
                optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)

                history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
                progress = st.progress(0)
                status_text = st.empty()

                for ep in range(1, int(epochs) + 1):
                    model.train()
                    tr_loss, tr_corr, tr_tot = 0.0, 0, 0
                    for bx, by in train_loader:
                        bx, by = bx.to(device), by.to(device)
                        bx = augment_ecg_batch(bx)
                        optimizer.zero_grad()
                        out = model(bx)
                        loss = criterion(out, by)
                        loss.backward()
                        optimizer.step()
                        tr_loss += loss.item() * len(by)
                        tr_corr += int((out.argmax(dim=1) == by).sum().item())
                        tr_tot += len(by)

                    model.eval()
                    va_loss, va_corr, va_tot = 0.0, 0, 0
                    with torch.no_grad():
                        for bx, by in test_loader:
                            bx, by = bx.to(device), by.to(device)
                            out = model(bx)
                            loss = criterion(out, by)
                            va_loss += loss.item() * len(by)
                            va_corr += int((out.argmax(dim=1) == by).sum().item())
                            va_tot += len(by)

                    history["train_loss"].append(tr_loss / tr_tot)
                    history["train_acc"].append(tr_corr / tr_tot)
                    history["val_loss"].append(va_loss / va_tot)
                    history["val_acc"].append(va_corr / va_tot)

                    progress.progress(ep / int(epochs))
                    status_text.text(
                        f"Epoch {ep}/{epochs} — Train Acc: {history['train_acc'][-1]*100:.1f}% | "
                        f"Val Acc: {history['val_acc'][-1]*100:.1f}%"
                    )

                model.eval()
                all_preds, all_true = [], []
                with torch.no_grad():
                    for bx, by in test_loader:
                        out = model(bx.to(device))
                        all_preds.extend(out.argmax(dim=1).cpu().numpy().tolist())
                        all_true.extend(by.numpy().tolist())

                acc = accuracy_score(all_true, all_preds)
                cm = confusion_matrix(all_true, all_preds, labels=[0, 1])
                rep_dict = classification_report(
                    all_true,
                    all_preds,
                    labels=[0, 1],
                    target_names=[CLASS_NAMES[0], CLASS_NAMES[1]],
                    output_dict=True,
                    zero_division=0,
                )

                os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
                save_checkpoint(
                    model,
                    model_path,
                    metadata={
                        "in_channels": int(X.shape[1]),
                        "num_classes": 2,
                        "target_fs": 250.0,
                        "window_sec": float(window_sec),
                        "stride_sec": 1.0,
                        "split_mode": split_mode,
                        "loaded_files": loaded_files,
                    },
                )
                st.success(
                    f"Training selesai! Akurasi Evaluasi: **{acc*100:.1f}%**. Model tersimpan di `{model_path}`. "
                    "Sekarang kamu bisa langsung pindah ke **Tab 3 (Testing File Random & Explainable AI)** untuk menguji file acak!"
                )

                col_g1, col_g2 = st.columns(2)
                with col_g1:
                    fig_hist, (ax_l, ax_a) = plt.subplots(1, 2, figsize=(8, 3.2), dpi=110)
                    ep_axis = range(1, len(history["train_loss"]) + 1)
                    ax_l.plot(ep_axis, history["train_loss"], label="Train")
                    ax_l.plot(ep_axis, history["val_loss"], label="Val")
                    ax_l.set_title("Loss")
                    ax_l.legend()
                    ax_l.grid(True, alpha=0.3)

                    ax_a.plot(ep_axis, [v * 100 for v in history["train_acc"]], label="Train")
                    ax_a.plot(ep_axis, [v * 100 for v in history["val_acc"]], label="Val")
                    ax_a.set_title("Accuracy (%)")
                    ax_a.legend()
                    ax_a.grid(True, alpha=0.3)
                    fig_hist.tight_layout()
                    st.pyplot(fig_hist)
                    plt.close(fig_hist)

                with col_g2:
                    cm_df = pd.DataFrame(
                        cm,
                        index=["Aktual Bradikardia", "Aktual Takikardia"],
                        columns=["Pred Bradikardia", "Pred Takikardia"],
                    )
                    st.write("**Confusion Matrix (Window Evaluasi)**")
                    st.dataframe(cm_df, use_container_width=True)
                    st.write("**Classification Report**")
                    st.dataframe(pd.DataFrame(rep_dict).T.round(3), use_container_width=True)

                if tmp_dir_obj is not None:
                    tmp_dir_obj.cleanup()
            except Exception as exc:
                st.error(f"Terjadi kesalahan saat training: {exc}")

    # =========================================================================
    # TAB 3: TESTING FILE RANDOM & EXPLAINABLE AI (XAI)
    # =========================================================================
    with tab3:
        st.subheader("🎯 Uji File EKG Random (Bradikardia / Takikardia) + Explainable AI")
        st.write(
            "Unggah satu atau beberapa file `.txt` EKG dengan **nama file bebas/acak** (misal `pasien_01.txt`, `uji_random.txt`). "
            "Model **hanya membaca sinyal 12-lead** tanpa melihat nama file, lalu menebak apakah sinyal tersebut **Bradikardia** atau **Takikardia** beserta penjelasannya."
        )

        if not os.path.exists(model_path):
            st.warning(
                f"Model belum ditemukan di `{model_path}`. Silakan lakukan training terlebih dahulu pada **Tab 2** atau jalankan `python train.py`."
            )
            st.stop()

        test_files = st.file_uploader(
            "Unggah file .txt random yang ingin ditebak oleh model (bisa 1 atau banyak file sekaligus)",
            type=["txt"],
            accept_multiple_files=True,
            key="test_random_upload",
        )

        run_predict = st.button(
            "🎯 Tebak / Prediksi Sekarang",
            type="primary",
            disabled=not bool(test_files),
        )

        if run_predict and test_files:
            model, meta = load_checkpoint(model_path, device=device)
            target_fs = float(meta.get("target_fs", 250.0))
            window_sec = float(meta.get("window_sec", 4.0))

            results_cache: Dict[str, Dict[str, object]] = {}
            for tf in test_files:
                _, signals, orig_fs, leads = load_ecg_txt(tf)
                metrics = detect_r_peaks_and_metrics(signals, fs=orig_fs, leads=leads)
                windows = preprocess_ecg_for_model(
                    signals,
                    orig_fs=orig_fs,
                    target_fs=target_fs,
                    window_sec=window_sec,
                    stride_sec=1.0,
                )

                with torch.no_grad():
                    x_all = torch.tensor(windows, dtype=torch.float32, device=device)
                    logits_all = model(x_all)
                    probs_all = torch.softmax(logits_all, dim=1).cpu().numpy()

                mean_probs = np.mean(probs_all, axis=0)
                final_pred = int(np.argmax(mean_probs))

                results_cache[tf.name] = {
                    "filename": tf.name,
                    "pred_class": final_pred,
                    "pred_label": CLASS_NAMES[final_pred],
                    "prob_brady": float(mean_probs[0]),
                    "prob_tachy": float(mean_probs[1]),
                    "confidence": float(mean_probs[final_pred]),
                    "probs_all": probs_all,
                    "windows": windows,
                    "leads": leads,
                    "target_fs": target_fs,
                    "metrics": metrics,
                }

            st.session_state["test_results"] = results_cache
            st.session_state["test_model_path"] = model_path

        # Tampilkan hasil prediksi yang tersimpan di session_state
        if "test_results" in st.session_state and st.session_state["test_results"]:
            results_cache = st.session_state["test_results"]

            # Tabel ringkasan jika user upload 1 atau banyak file random
            summary_rows = []
            for fname, r in results_cache.items():
                summary_rows.append({
                    "Nama File": fname,
                    "Tebakan Model": r["pred_label"],
                    "Prob. Bradikardia (%)": round(r["prob_brady"] * 100.0, 1),
                    "Prob. Takikardia (%)": round(r["prob_tachy"] * 100.0, 1),
                    "Estimasi HR (BPM)": round(r["metrics"]["hr_bpm"], 1),
                    "Median RR (dtk)": round(r["metrics"]["median_rr_s"], 3),
                })

            st.markdown("### 📋 Ringkasan Hasil Tebakan Model")
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

            # Pilih file untuk dilihat detail & Explainable AI-nya
            file_options = list(results_cache.keys())
            selected_fname = (
                st.selectbox("Pilih file untuk melihat detail Explainable AI (XAI):", options=file_options)
                if len(file_options) > 1
                else file_options[0]
            )
            res = results_cache[selected_fname]
            final_pred = int(res["pred_class"])
            final_label = str(res["pred_label"])
            confidence = float(res["confidence"])
            metrics = res["metrics"]
            windows = res["windows"]
            leads = res["leads"]
            target_fs = float(res["target_fs"])

            st.divider()
            # Banner hasil tebakan utama
            if final_pred == 0:
                st.info(f"### 🩺 Hasil Tebakan untuk `{selected_fname}`: **BRADIKARDIA** (Confidence: {confidence*100:.1f}%)")
            else:
                st.error(f"### ⚡ Hasil Tebakan untuk `{selected_fname}`: **TAKIKARDIA** (Confidence: {confidence*100:.1f}%)")

            # Bar probabilitas kedua kelas
            p_col1, p_col2 = st.columns(2)
            with p_col1:
                st.write(f"**Probabilitas Bradikardia:** {res['prob_brady']*100:.1f}%")
                st.progress(min(max(res["prob_brady"], 0.0), 1.0))
            with p_col2:
                st.write(f"**Probabilitas Takikardia:** {res['prob_tachy']*100:.1f}%")
                st.progress(min(max(res["prob_tachy"], 0.0), 1.0))

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Prediksi Akhir", final_label)
            m2.metric("Jumlah Detak (R-peaks)", f"{metrics['num_beats']} detak")
            m3.metric("Estimasi Heart Rate", f"{metrics['hr_bpm']:.1f} BPM")
            m4.metric("Median Interval RR", f"{metrics['median_rr_s']:.3f} dtk")

            # Kontrol interaktif untuk Explainable AI
            col_sel1, col_sel2 = st.columns(2)
            win_idx = col_sel1.slider(
                "Pilih Window untuk Visualisasi 1D Grad-CAM",
                min_value=0,
                max_value=max(0, len(windows) - 1),
                value=0,
                key="xai_win_slider",
            )
            lead_vis = col_sel2.selectbox(
                "Lead untuk Overlay Grad-CAM",
                options=leads,
                index=leads.index("ii") if "ii" in leads else 0,
                key="xai_lead_select",
            )

            # Hitung 1D Grad-CAM & Lead Saliency untuk window terpilih
            model, _ = load_checkpoint(st.session_state.get("test_model_path", model_path), device=device)
            gradcam = GradCAM1D(model)
            x_single = torch.tensor(windows[win_idx : win_idx + 1], dtype=torch.float32, device=device)
            xai_res = gradcam.explain(x_single, target_class=final_pred)
            gradcam.remove_hooks()

            cam_1d = xai_res["cam_1d"]
            lead_imp = xai_res["lead_importance"]
            lead_idx = leads.index(lead_vis)

            c_left, c_right = st.columns([2, 1])
            with c_left:
                fig_cam = plot_gradcam_ecg(
                    windows[win_idx, lead_idx],
                    cam_1d,
                    fs=target_fs,
                    lead_name=lead_vis,
                    pred_label=final_label,
                    confidence=confidence,
                )
                st.pyplot(fig_cam)
                plt.close(fig_cam)

            with c_right:
                fig_imp = plot_lead_importance(lead_imp, leads)
                st.pyplot(fig_imp)
                plt.close(fig_imp)

            top3_idx = np.argsort(lead_imp)[::-1][:3]
            top3_text = ", ".join([f"{leads[i].upper()} ({lead_imp[i]:.1f}%)" for i in top3_idx])
            peak_cam_sec = float(np.argmax(cam_1d) / target_fs)

            st.markdown("### 💡 Penjelasan Keputusan Model (Explainable AI)")
            st.success(
                f"**Mengapa CNN + LSTM menebak `{selected_fname}` sebagai {final_label} ({confidence*100:.1f}%)?**\n\n"
                f"1. **Fokus Temporal (1D Grad-CAM):** Area merah/oranye pada sinyal menunjukkan segmen yang paling memengaruhi keputusan model, dengan fokus tertinggi sekitar detik ke-**{peak_cam_sec:.2f}** pada window ke-{win_idx + 1}.\n"
                f"2. **Lead Paling Berpengaruh (Channel Saliency):** Tiga lead dengan kontribusi terbesar adalah **{top3_text}**.\n"
                f"3. **Validasi Fisiologis (HR & RR-Interval):** {metrics['clinical_note']} "
                f"(Total terdeteksi **{metrics['num_beats']} detak**, SDNN = **{metrics['sdnn_ms']:.1f} ms**)."
            )


if __name__ == "__main__":
    main()