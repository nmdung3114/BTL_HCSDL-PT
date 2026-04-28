# =============================================================================
# GIAI DOAN 2 & 3: TRICH XUAT DAC TRUNG & XAY DUNG CSDL (Build Database)
# =============================================================================
# Giai doan 2: Trich xuat Vector Vat Ly 26 chieu tu moi file WAV:
#   - Spectral Contrast (Mean x7 + Std x7)  = 14 chieu  [Vocal Tract]
#   - Pitch / F0       (Mean + Std)          =  2 chieu  [Voice Pitch]
#   - Spectral Centroid (Mean + Std)         =  2 chieu  [Timbre]
#   - Spectral Bandwidth (Mean + Std)        =  2 chieu  [Timbre]
#   - Spectral Rolloff  (Mean + Std)         =  2 chieu  [Timbre]
#   - Zero Crossing Rate (Mean + Std)        =  2 chieu  [Noise/Texture]
#   - RMS Energy        (Mean + Std)         =  2 chieu  [Energy]
#   Tong cong = 26 chieu
#
# Giai doan 3: Chuan hoa Min-Max + Danh Trong so + Nap ChromaDB
#   Buoc 1: Trich xuat 500 vector tho -> luu RAM
#   Buoc 2: Tinh Min, Max theo tung chieu -> luu scaler_config.json
#   Buoc 3: Chuan hoa (val - Min) / (Max - Min) -> [0, 1]
#   Buoc 4: Nhan trong so (Feature Weighting)
#   Buoc 5: Nap ChromaDB voi embeddings da chuan hoa + metadatas goc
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
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR       = os.path.join(BASE_DIR, "ViSpeech_500_Male_5s")
MANIFEST_CSV    = os.path.join(BASE_DIR, "manifest.csv")
CHROMA_DIR      = os.path.join(BASE_DIR, "chroma_db")
SCALER_PATH     = os.path.join(BASE_DIR, "scaler_config.json")
COLLECTION_NAME = "male_voices"

TARGET_SR = 16_000
EMBED_DIM = 26    # 14 Contrast + 2 Pitch + 6 Timbre + 2 ZCR + 2 RMS

# ──────────────────────────────────────────────
# BANG TRONG SO (Feature Weighting)
# Thu tu: [Contrast x14] [Pitch x2] [Centroid x2] [Bandwidth x2] [Rolloff x2] [ZCR x2] [RMS x2]
# ──────────────────────────────────────────────
WEIGHT_VECTOR = np.array(
    [1.2] * 14 +   # Spectral Contrast (vocal tract - trong so cao nhat)
    [1.0] * 2  +   # Pitch / F0        (can cuoc co dinh)
    [0.8] * 2  +   # Spectral Centroid (am sac)
    [0.8] * 2  +   # Spectral Bandwidth (am sac)
    [0.8] * 2  +   # Spectral Rolloff   (am sac)
    [0.5] * 2  +   # ZCR               (am gio, phu thuoc tu vung)
    [0.1] * 2      # RMS Energy        (am luong mic, triet nhieu)
)

# ──────────────────────────────────────────────
# HAM TRICH XUAT DAC TRUNG (tra ve vector 26D tho)
# ──────────────────────────────────────────────

def extract_raw_features(wav_path: str) -> dict | None:
    """
    Trich xuat Vector Vat Ly 26 chieu (CHUA chuan hoa) tu 1 file WAV 5s/16kHz/Mono.

    Tra ve dict:
        'raw_vector'   : list[float] 26 phan tu (thu tu nhu WEIGHT_VECTOR)
        'pitch_mean'   : float  (Hz) - de luu vao metadata goc
        'pitch_std'    : float
        'zcr_mean'     : float
        'zcr_std'      : float
        'centroid_mean': float  (Hz)
        'centroid_std' : float
        'bandwidth_mean': float (Hz)
        'bandwidth_std' : float
        'rolloff_mean' : float  (Hz)
        'rolloff_std'  : float
        'rms_mean'     : float
        'rms_std'      : float
    Tra ve None neu co loi.
    """
    try:
        audio, sr = librosa.load(wav_path, sr=TARGET_SR, mono=True)

        # 1. Spectral Contrast (7 dai, 14 chieu) — vocal tract shape
        contrast = librosa.feature.spectral_contrast(y=audio, sr=sr, n_bands=6)
        contrast_mean = np.mean(contrast, axis=1)  # [7]
        contrast_std  = np.std(contrast,  axis=1)  # [7]

        # 2. Pitch / F0 (2 chieu) — can cuoc giong noi
        f0, _, _ = librosa.pyin(
            audio,
            fmin=librosa.note_to_hz("C2"),   # ~65 Hz
            fmax=librosa.note_to_hz("C5"),   # ~523 Hz
            sr=sr
        )
        f0_voiced = f0[~np.isnan(f0)]
        pitch_mean = float(np.mean(f0_voiced)) if len(f0_voiced) > 0 else 0.0
        pitch_std  = float(np.std(f0_voiced))  if len(f0_voiced) > 0 else 0.0

        # 3. Spectral Centroid (2 chieu) — do sang/tram am sac
        centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        centroid_mean = float(np.mean(centroid))
        centroid_std  = float(np.std(centroid))

        # 4. Spectral Bandwidth (2 chieu) — do day/mong giong
        bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
        bandwidth_mean = float(np.mean(bandwidth))
        bandwidth_std  = float(np.std(bandwidth))

        # 5. Spectral Rolloff (2 chieu) — phan bo nang luong pho
        rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
        rolloff_mean = float(np.mean(rolloff))
        rolloff_std  = float(np.std(rolloff))

        # 6. Zero Crossing Rate (2 chieu) — am gio, am ma sat
        zcr = librosa.feature.zero_crossing_rate(audio)
        zcr_mean = float(np.mean(zcr))
        zcr_std  = float(np.std(zcr))

        # 7. RMS Energy (2 chieu) — cuong do am thanh
        rms = librosa.feature.rms(y=audio)
        rms_mean = float(np.mean(rms))
        rms_std  = float(np.std(rms))

        # Ghep thanh vector 26 chieu (thu tu khop voi WEIGHT_VECTOR)
        raw_vector = np.concatenate([
            contrast_mean, contrast_std,         # 14 chieu
            [pitch_mean, pitch_std],             #  2 chieu
            [centroid_mean, centroid_std],       #  2 chieu
            [bandwidth_mean, bandwidth_std],     #  2 chieu
            [rolloff_mean, rolloff_std],         #  2 chieu
            [zcr_mean, zcr_std],                 #  2 chieu
            [rms_mean, rms_std],                 #  2 chieu
        ])

        return {
            "raw_vector":     raw_vector.tolist(),
            "pitch_mean":     round(pitch_mean, 4),
            "pitch_std":      round(pitch_std, 4),
            "zcr_mean":       round(zcr_mean, 6),
            "zcr_std":        round(zcr_std, 6),
            "centroid_mean":  round(centroid_mean, 4),
            "centroid_std":   round(centroid_std, 4),
            "bandwidth_mean": round(bandwidth_mean, 4),
            "bandwidth_std":  round(bandwidth_std, 4),
            "rolloff_mean":   round(rolloff_mean, 4),
            "rolloff_std":    round(rolloff_std, 4),
            "rms_mean":       round(rms_mean, 6),
            "rms_std":        round(rms_std, 6),
        }

    except Exception as e:
        print(f"\n    [!] Loi trich xuat '{os.path.basename(wav_path)}': {e}")
        return None


# ──────────────────────────────────────────────
# HAM CHUAN HOA MIN-MAX
# ──────────────────────────────────────────────

def minmax_normalize(raw_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Nhan vao matrix (N x 26) chua cac vector tho.
    Tra ve (normalized_matrix, feat_min, feat_max).
    Xu ly truong hop Max == Min (tranh chia cho 0) bang cach giu nguyen = 0.
    """
    feat_min = raw_matrix.min(axis=0)   # [26]
    feat_max = raw_matrix.max(axis=0)   # [26]
    denom    = feat_max - feat_min
    denom    = np.where(denom == 0, 1.0, denom)   # Tranh chia 0
    normalized = (raw_matrix - feat_min) / denom
    return normalized, feat_min, feat_max


# ──────────────────────────────────────────────
# HAM KHOI TAO CHROMADB
# ──────────────────────────────────────────────

def init_chromadb():
    import shutil
    if os.path.exists(CHROMA_DIR):
        print(f"[!] CSDL ChromaDB cu tai '{CHROMA_DIR}'. Xoa de rebuild...")
        shutil.rmtree(CHROMA_DIR)
    os.makedirs(CHROMA_DIR)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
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
    print("  Su dung: Custom Vector 26D (Vat Ly) + Min-Max + Weighting")
    print("=" * 60)

    # ── Kiem tra dau vao ─────────────────────────────────────
    if not os.path.exists(AUDIO_DIR) or not os.listdir(AUDIO_DIR):
        print(f"[!] Thu muc audio '{AUDIO_DIR}' trong hoac khong ton tai!")
        sys.exit(1)

    # Doc manifest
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

    wav_files = sorted([f for f in os.listdir(AUDIO_DIR) if f.lower().endswith(".wav")])
    print(f"[*] Tim thay {len(wav_files)} file WAV can xu ly...")

    # ── BUOC 1: Trich xuat toan bo vector tho vao RAM ─────────────
    print("\n[*] Buoc 1/4: Trich xuat dac trung tho tu toan bo audio...")
    all_raw_vectors = []   # List[List[float]] 500 x 26
    all_features    = []   # List[dict] — luu metadata goc
    all_wav_names   = []   # List[str]
    fail_count      = 0

    with tqdm(total=len(wav_files), desc="Trich xuat", ncols=80, unit="file") as pbar:
        for wav_name in wav_files:
            wav_path = os.path.join(AUDIO_DIR, wav_name)
            feat = extract_raw_features(wav_path)
            if feat is None:
                fail_count += 1
                pbar.update(1)
                continue
            all_raw_vectors.append(feat["raw_vector"])
            all_features.append(feat)
            all_wav_names.append(wav_name)
            pbar.update(1)

    ok_count = len(all_raw_vectors)
    print(f"    => Trich xuat thanh cong {ok_count} / {len(wav_files)} file. Loi: {fail_count}")

    if ok_count == 0:
        print("[!] Khong co file nao duoc trich xuat. Ket thuc.")
        sys.exit(1)

    # ── BUOC 2: Tinh Min-Max, luu scaler_config.json ───────────────
    print("\n[*] Buoc 2/4: Tinh Min-Max va xuat scaler_config.json...")
    raw_matrix = np.array(all_raw_vectors)         # (N, 26)
    normalized_matrix, feat_min, feat_max = minmax_normalize(raw_matrix)

    scaler = {
        "feat_min": feat_min.tolist(),
        "feat_max": feat_max.tolist(),
        "embed_dim": EMBED_DIM,
        "weight_vector": WEIGHT_VECTOR.tolist()
    }
    with open(SCALER_PATH, "w", encoding="utf-8") as f:
        json.dump(scaler, f, indent=2)
    print(f"    => Da luu scaler_config.json tai: {SCALER_PATH}")

    # In kiem tra nhanh min/max mot so chieu
    print(f"    Pitch range  : [{feat_min[14]:.1f}, {feat_max[14]:.1f}] Hz")
    print(f"    Centroid range: [{feat_min[16]:.1f}, {feat_max[16]:.1f}] Hz")
    print(f"    ZCR range    : [{feat_min[22]:.5f}, {feat_max[22]:.5f}]")

    # ── BUOC 3 & 4: Chuan hoa + Nhan trong so ─────────────────────
    print("\n[*] Buoc 3/4: Chuan hoa Min-Max va danh trong so...")
    weighted_matrix = normalized_matrix * WEIGHT_VECTOR   # (N, 26)

    # ── BUOC 5: Nap ChromaDB ───────────────────────────────────────
    print("\n[*] Buoc 4/4: Nap vao ChromaDB...")
    collection = init_chromadb()

    BATCH_SIZE = 50
    batch_ids, batch_embeddings, batch_metadatas = [], [], []
    inserted = 0

    for i, (wav_name, feat, w_vec) in enumerate(zip(all_wav_names, all_features, weighted_matrix)):
        info    = meta_lookup.get(wav_name, {})
        speaker = info.get("speaker", "UNKNOWN")
        dialect = info.get("dialect", "UNKNOWN")

        file_id  = f"id_{i:04d}_{os.path.splitext(wav_name)[0]}"
        metadata = {
            "file_name":      wav_name,
            "speaker":        speaker,
            "dialect":        dialect,
            # Metadata goc (chua chuan hoa) de hien thi len man hinh
            "pitch_mean":     feat["pitch_mean"],
            "pitch_std":      feat["pitch_std"],
            "zcr_mean":       feat["zcr_mean"],
            "zcr_std":        feat["zcr_std"],
            "centroid_mean":  feat["centroid_mean"],
            "centroid_std":   feat["centroid_std"],
            "bandwidth_mean": feat["bandwidth_mean"],
            "bandwidth_std":  feat["bandwidth_std"],
            "rolloff_mean":   feat["rolloff_mean"],
            "rms_mean":       feat["rms_mean"],
            "rms_std":        feat["rms_std"],
        }

        batch_ids.append(file_id)
        batch_embeddings.append(w_vec.tolist())
        batch_metadatas.append(metadata)

        if len(batch_ids) >= BATCH_SIZE:
            collection.add(ids=batch_ids, embeddings=batch_embeddings, metadatas=batch_metadatas)
            inserted += len(batch_ids)
            batch_ids.clear(); batch_embeddings.clear(); batch_metadatas.clear()

    if batch_ids:
        collection.add(ids=batch_ids, embeddings=batch_embeddings, metadatas=batch_metadatas)
        inserted += len(batch_ids)

    # ── Bao cao ket qua ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("  KET QUA GIAI DOAN 2 & 3")
    print("=" * 60)
    print(f"  [OK] Da nap thanh cong : {inserted} ban ghi vao ChromaDB")
    print(f"  [XX] Loi trich xuat    : {fail_count} files")
    print(f"  => CSDL ChromaDB luu tai: {CHROMA_DIR}")
    print(f"  => Scaler config luu tai: {SCALER_PATH}")
    print(f"  => Collection: '{COLLECTION_NAME}'  |  Kich thuoc embedding: {EMBED_DIM}D")
    print(f"  => Phuong phap: Custom Vector Vat Ly + Min-Max Scaling + Feature Weighting")
    print(f"\n[*] Kiem tra nhanh ChromaDB: tong so ban ghi = {collection.count()}")
    print("\n[*] Giai doan 2 & 3 hoan thanh!\n")
    return collection


if __name__ == "__main__":
    build_database()
