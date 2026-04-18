# =============================================================================
# GIAI DOAN 2 & 3: TRICH XUAT DAC TRUNG & XAY DUNG CSDL (Build Database)
# =============================================================================
# Giai doan 2: Trich xuat 5 dac trung tu moi file WAV:
#   - MFCC (13 chieu): Vector chinh de tim kiem (embedding)
#   - Pitch / F0: Bo loc kiem tra giong nam
#   - ZCR: Do nham/khan cua giong
#   - Spectral Centroid: Do sang/tram cua am sac
#   - Spectral Bandwidth: Do day/mong cua giong
#
# Giai doan 3: Nap vao ChromaDB
#   - embeddings: MFCC 13 chieu
#   - metadatas: tat ca cac dac trung con lai + thong tin file
# =============================================================================

import os
import sys
import json
import numpy as np
import pandas as pd
import librosa
import chromadb
from tqdm import tqdm

# ──────────────────────────────────────────────
# CAU HINH
# ──────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR     = os.path.join(BASE_DIR, "ViSpeech_500_Male_5s")
MANIFEST_CSV  = os.path.join(BASE_DIR, "manifest.csv")
CHROMA_DIR    = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "male_voices"

TARGET_SR     = 16_000
N_MFCC        = 13

# Nguong Pitch phan biet giong Nam (Hz)
# Giong dan ong thuong: 85 - 180 Hz
PITCH_MIN_MALE = 50.0
PITCH_MAX_MALE = 300.0   # Mo rong de khong bi loc qua kenh

# ──────────────────────────────────────────────
# HAM TRICH XUAT DAC TRUNG
# ──────────────────────────────────────────────

def extract_advanced_features(wav_path: str) -> dict | None:
    """
    Trich xuat dac trung tu 1 file WAV 5 giay / 16kHz / Mono.

    Tra ve dict chua:
        'mfcc'       : list[float], 13 phan tu — DUNG LAM EMBEDDING
        'pitch_mean' : float  — Trung binh F0 (Hz)
        'pitch_std'  : float  — Do lech chuan F0
        'zcr_mean'   : float  — Zero Crossing Rate trung binh
        'centroid_mean': float — Spectral Centroid trung binh (Hz)
        'bandwidth_mean': float — Spectral Bandwidth trung binh (Hz)

    Tra ve None neu co loi.
    """
    try:
        # ── Tai audio ──────────────────────────────────────────
        audio, sr = librosa.load(wav_path, sr=TARGET_SR, mono=True)

        # ── 1. MFCC (13 chieu) ────────────────────────────────
        mfcc_matrix = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
        # mfcc_matrix.shape = (13, T) → ep lai thanh vector 13 phan tu
        mfcc_vector = np.mean(mfcc_matrix, axis=1).tolist()   # [float x13]

        # ── 2. Pitch / F0 ─────────────────────────────────────
        # pyin cho ket qua chinh xac hon so YIN
        f0, voiced_flag, voiced_probs = librosa.pyin(
            audio,
            fmin=librosa.note_to_hz("C2"),    # ~65 Hz
            fmax=librosa.note_to_hz("C5"),    # ~523 Hz
            sr=sr
        )
        # Bo NaN (frame khong co am thanh huu thanh)
        f0_voiced = f0[~np.isnan(f0)]
        if len(f0_voiced) > 0:
            pitch_mean = float(np.mean(f0_voiced))
            pitch_std  = float(np.std(f0_voiced))
        else:
            pitch_mean = 0.0
            pitch_std  = 0.0

        # ── 3. Zero Crossing Rate (ZCR) ───────────────────────
        zcr = librosa.feature.zero_crossing_rate(audio)
        zcr_mean = float(np.mean(zcr))

        # ── 4. Spectral Centroid ──────────────────────────────
        centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        centroid_mean = float(np.mean(centroid))

        # ── 5. Spectral Bandwidth ─────────────────────────────
        bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
        bandwidth_mean = float(np.mean(bandwidth))

        return {
            "mfcc":           mfcc_vector,
            "pitch_mean":     round(pitch_mean, 4),
            "pitch_std":      round(pitch_std, 4),
            "zcr_mean":       round(zcr_mean, 6),
            "centroid_mean":  round(centroid_mean, 4),
            "bandwidth_mean": round(bandwidth_mean, 4),
        }

    except Exception as e:
        print(f"\n    [!] Loi trich xuat dac trung '{os.path.basename(wav_path)}': {e}")
        return None

# ──────────────────────────────────────────────
# HAM KHOI TAO CHROMADB
# ──────────────────────────────────────────────

def init_chromadb():
    """
    Khoi tao ChromaDB client va tao/lam moi collection.
    Su dung cosine distance de do tuong dong giua cac MFCC vector.
    """
    import shutil

    # Xoa DB cu neu da ton tai de xay dung sach
    if os.path.exists(CHROMA_DIR):
        print(f"[!] CSDL ChromaDB cu tai '{CHROMA_DIR}'. Xoa de rebuild...")
        shutil.rmtree(CHROMA_DIR)

    os.makedirs(CHROMA_DIR)

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Tao collection moi (cosine similarity)
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    print(f"[+] Da tao ChromaDB collection '{COLLECTION_NAME}' tai: {CHROMA_DIR}")
    return collection

# ──────────────────────────────────────────────
# HAM CHINH
# ──────────────────────────────────────────────

def build_database():
    """Ham chinh: Chay toan bo quy trinh Giai doan 2 & 3."""
    print("=" * 60)
    print("  GIAI DOAN 2 & 3: TRICH XUAT DAC TRUNG & XAY DUNG CSDL")
    print("=" * 60)

    # ── Kiem tra dau vao ─────────────────────────────────────
    if not os.path.exists(AUDIO_DIR) or not os.listdir(AUDIO_DIR):
        print(f"[!] Thu muc audio '{AUDIO_DIR}' trong hoac khong ton tai!")
        print("    Hay chay Giai doan 1 (build_dataset.py) truoc.")
        sys.exit(1)

    # Doc manifest (neu co) de lay thong tin speaker / dialect
    meta_lookup = {}
    if os.path.exists(MANIFEST_CSV):
        df_manifest = pd.read_csv(MANIFEST_CSV)
        for _, row in df_manifest.iterrows():
            meta_lookup[row["file_name"]] = {
                "speaker": row["speaker"],
                "dialect": row["dialect"],
                "gender":  row["gender"]
            }
        print(f"[+] Da doc manifest: {len(meta_lookup)} ban ghi.")
    else:
        print("[!] Khong tim thay manifest.csv. Metadata speaker/dialect se de trong.")

    # ── Lay danh sach tat ca file WAV ───────────────────────
    wav_files = sorted([
        f for f in os.listdir(AUDIO_DIR) if f.lower().endswith(".wav")
    ])
    print(f"[*] Tim thay {len(wav_files)} file WAV can xu ly...")

    # ── Khoi tao ChromaDB ─────────────────────────────────
    print("\n[*] Khoi tao ChromaDB...")
    collection = init_chromadb()

    # ── Xu ly theo lo (batch insert) ─────────────────────
    BATCH_SIZE = 50   # Nap 50 ban ghi mot lan, tranh qua tai RAM

    batch_ids        = []
    batch_embeddings = []
    batch_metadatas  = []

    ok_count   = 0
    fail_count = 0
    skipped_f0 = 0

    print("\n[*] Bat dau trich xuat dac trung va nap vao ChromaDB...")
    with tqdm(total=len(wav_files), desc="Trich xuat", ncols=80, unit="file") as pbar:
        for i, wav_name in enumerate(wav_files):
            wav_path = os.path.join(AUDIO_DIR, wav_name)

            # Trich xuat dac trung
            features = extract_advanced_features(wav_path)

            if features is None:
                fail_count += 1
                pbar.update(1)
                continue

            # Lay thong tin meta tu manifest
            info = meta_lookup.get(wav_name, {})
            speaker = info.get("speaker", "UNKNOWN")
            dialect = info.get("dialect", "UNKNOWN")

            # Tao ID duy nhat: thu tu + speaker + dialect
            file_id = f"id_{i:04d}_{os.path.splitext(wav_name)[0]}"

            # Chuan bi metadata de luu vao ChromaDB
            # Luu y: ChromaDB chi chap nhan str / int / float / bool trong metadatas
            metadata = {
                "file_name":      wav_name,
                "speaker":        speaker,
                "dialect":        dialect,
                "pitch_mean":     features["pitch_mean"],
                "pitch_std":      features["pitch_std"],
                "zcr_mean":       features["zcr_mean"],
                "centroid_mean":  features["centroid_mean"],
                "bandwidth_mean": features["bandwidth_mean"],
                # Luu MFCC dang JSON string de xem lai khi can debug
                "mfcc_json":      json.dumps([round(v, 4) for v in features["mfcc"]])
            }

            batch_ids.append(file_id)
            batch_embeddings.append(features["mfcc"])   # Chi MFCC 13 chieu
            batch_metadatas.append(metadata)

            # Khi day lo, nap vao ChromaDB
            if len(batch_ids) >= BATCH_SIZE:
                collection.add(
                    ids=batch_ids,
                    embeddings=batch_embeddings,
                    metadatas=batch_metadatas
                )
                ok_count += len(batch_ids)
                batch_ids.clear()
                batch_embeddings.clear()
                batch_metadatas.clear()

            pbar.set_postfix(ok=ok_count, fail=fail_count)
            pbar.update(1)

    # Nap phan con lai (lo cuoi)
    if batch_ids:
        collection.add(
            ids=batch_ids,
            embeddings=batch_embeddings,
            metadatas=batch_metadatas
        )
        ok_count += len(batch_ids)

    # ── Bao cao ket qua ──────────────────────────────────
    print("\n" + "=" * 60)
    print("  KET QUA GIAI DOAN 2 & 3")
    print("=" * 60)
    print(f"  ✓ Da nap thanh cong : {ok_count} ban ghi vao ChromaDB")
    print(f"  ✗ Loi trich xuat    : {fail_count} files")
    print(f"  => CSDL ChromaDB luu tai: {CHROMA_DIR}")
    print(f"  => Collection: '{COLLECTION_NAME}'  |  Kich thuoc embedding: {N_MFCC} chieu")

    # Kiem tra nhanh
    print(f"\n[*] Kiem tra nhanh ChromaDB: tong so ban ghi = {collection.count()}")

    print("\n[*] Giai doan 2 & 3 hoan thanh!\n")
    return collection

if __name__ == "__main__":
    build_database()
