# =============================================================================
# GIAI DOAN 4: DONG CO TIM KIEM THONG MINH (Search Engine)
# =============================================================================
# Ky thuat chinh: Cua so truot chong lap (Overlapping Sliding Window)
#   - Cua so 5s, buoc truot 2s
#   - File < 5s: Zero-pad -> 1 vector
#   - File > 5s: Tao nhieu chunk chong lap -> nhieu vectors
#
# Quy trinh truy van:
#   1. Trich xuat Vector Vat Ly 26D tho tu file query
#   2. Doc scaler_config.json -> chuan hoa Min-Max
#   3. Nhan trong so (Feature Weighting) - phai giong het build_database.py
#   4. Nen vao ChromaDB -> gop nhom -> tra Top 5
# =============================================================================

import os
import sys
import json
import time
import numpy as np
import librosa
import chromadb
from collections import defaultdict

# ──────────────────────────────────────────────
# CAU HINH
# ──────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR      = os.path.join(BASE_DIR, "chroma_db")
SCALER_PATH     = os.path.join(BASE_DIR, "scaler_config.json")
COLLECTION_NAME = "male_voices"

TARGET_SR       = 16_000
WINDOW_DUR      = 5.0
STEP_DUR        = 2.0
WINDOW_SAMPLES  = int(TARGET_SR * WINDOW_DUR)   # 80,000
STEP_SAMPLES    = int(TARGET_SR * STEP_DUR)      # 32,000

TOP_K_QUERY     = 10
TOP_N_RESULTS   = 5
EMBED_DIM       = 26

FEMALE_PITCH_THRESHOLD = 180.0   # Hz

# ──────────────────────────────────────────────
# TAI SCALER CONFIG
# ──────────────────────────────────────────────

def load_scaler() -> dict:
    """
    Doc scaler_config.json (do build_database.py tao ra).
    Tra ve dict chua feat_min, feat_max, weight_vector (numpy arrays).
    Raise FileNotFoundError neu chua build DB.
    """
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(
            f"Khong tim thay scaler_config.json tai '{SCALER_PATH}'.\n"
            "  -> Hay chay build_database.py truoc!"
        )
    with open(SCALER_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return {
        "feat_min":      np.array(cfg["feat_min"]),
        "feat_max":      np.array(cfg["feat_max"]),
        "weight_vector": np.array(cfg["weight_vector"]),
    }


# ──────────────────────────────────────────────
# KET NOI CHROMADB
# ──────────────────────────────────────────────

def get_collection():
    """Ket noi den ChromaDB persistent va tra ve collection."""
    if not os.path.exists(CHROMA_DIR):
        raise FileNotFoundError(
            f"ChromaDB chua duoc tao tai '{CHROMA_DIR}'.\n"
            "  -> Hay chay build_database.py truoc!"
        )
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        return client.get_collection(name=COLLECTION_NAME)
    except Exception:
        raise ValueError(
            f"Collection '{COLLECTION_NAME}' khong ton tai.\n"
            "  -> Hay chay lai build_database.py."
        )


# ──────────────────────────────────────────────
# TRICH XUAT DAC TRUNG VECTOR 26D (CHUA CHUAN HOA)
# (Phai KHOP HOAN TOAN voi build_database.py)
# ──────────────────────────────────────────────

def _extract_raw_26d(chunk: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """
    Trich Vector Vat Ly 26D tho tu 1 doan audio numpy array.
    Thu tu: [Contrast x14] [Pitch x2] [Centroid x2] [Bandwidth x2] [Rolloff x2] [ZCR x2] [RMS x2]
    """
    # 1. Spectral Contrast (14 chieu)
    contrast = librosa.feature.spectral_contrast(y=chunk, sr=sr, n_bands=6)
    contrast_mean = np.mean(contrast, axis=1)
    contrast_std  = np.std(contrast,  axis=1)

    # 2. Pitch / F0 (2 chieu)
    f0, _, _ = librosa.pyin(
        chunk,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C5"),
        sr=sr
    )
    f0_voiced  = f0[~np.isnan(f0)]
    pitch_mean = float(np.mean(f0_voiced)) if len(f0_voiced) > 0 else 0.0
    pitch_std  = float(np.std(f0_voiced))  if len(f0_voiced) > 0 else 0.0

    # 3. Spectral Centroid (2 chieu)
    centroid = librosa.feature.spectral_centroid(y=chunk, sr=sr)
    centroid_mean = float(np.mean(centroid))
    centroid_std  = float(np.std(centroid))

    # 4. Spectral Bandwidth (2 chieu)
    bandwidth = librosa.feature.spectral_bandwidth(y=chunk, sr=sr)
    bandwidth_mean = float(np.mean(bandwidth))
    bandwidth_std  = float(np.std(bandwidth))

    # 5. Spectral Rolloff (2 chieu)
    rolloff = librosa.feature.spectral_rolloff(y=chunk, sr=sr)
    rolloff_mean = float(np.mean(rolloff))
    rolloff_std  = float(np.std(rolloff))

    # 6. ZCR (2 chieu)
    zcr = librosa.feature.zero_crossing_rate(chunk)
    zcr_mean = float(np.mean(zcr))
    zcr_std  = float(np.std(zcr))

    # 7. RMS Energy (2 chieu)
    rms = librosa.feature.rms(y=chunk)
    rms_mean = float(np.mean(rms))
    rms_std  = float(np.std(rms))

    return np.concatenate([
        contrast_mean, contrast_std,
        [pitch_mean, pitch_std],
        [centroid_mean, centroid_std],
        [bandwidth_mean, bandwidth_std],
        [rolloff_mean, rolloff_std],
        [zcr_mean, zcr_std],
        [rms_mean, rms_std],
    ])


def _normalize_and_weight(raw_vec: np.ndarray, scaler: dict) -> list:
    """
    Ap dung Min-Max Scaling va Feature Weighting len vector tho.
    Dam bao dong nhat voi quy trinh build_database.py.
    """
    feat_min = scaler["feat_min"]
    feat_max = scaler["feat_max"]
    weights  = scaler["weight_vector"]

    denom = feat_max - feat_min
    denom = np.where(denom == 0, 1.0, denom)

    normalized = (raw_vec - feat_min) / denom
    # Clip ve [0, 1] de xu ly truong hop query nam ngoai dai training
    normalized = np.clip(normalized, 0.0, 1.0)
    weighted   = normalized * weights
    return weighted.tolist()


def _extract_meta(chunk: np.ndarray, sr: int = TARGET_SR) -> dict:
    """Trich cac dac trung phu (gia tri goc = Hz that) tu 1 doan audio de hien thi UI."""
    zcr      = float(np.mean(librosa.feature.zero_crossing_rate(chunk)))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=chunk, sr=sr)))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=chunk, sr=sr)))

    f0, _, _ = librosa.pyin(
        chunk,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C5"),
        sr=sr
    )
    f0_voiced = f0[~np.isnan(f0)]
    pitch = float(np.mean(f0_voiced)) if len(f0_voiced) > 0 else 0.0

    return {
        "zcr":       round(zcr, 6),
        "centroid":  round(centroid, 2),
        "bandwidth": round(bandwidth, 2),
        "pitch":     round(pitch, 2),
    }


# ──────────────────────────────────────────────
# XU LY FILE TRUY VAN (SLIDING WINDOW)
# ──────────────────────────────────────────────

def process_query(file_path: str, scaler: dict) -> tuple[list, dict]:
    """
    Xu ly file am thanh query (bat ky do dai) bang ky thuat Cua so truot.
    Ap dung: Trich xuat 26D tho -> Chuan hoa Min-Max -> Nhan trong so.

    Tra ve:
        (query_vectors, query_meta)
        - query_vectors: list cac vector 26D da chuan hoa + weighted
        - query_meta   : dict dac trung goc (Hz that) cua query
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File khong ton tai: {file_path}")

    audio, _ = librosa.load(file_path, sr=TARGET_SR, mono=True)
    total_samples = len(audio)
    duration = total_samples / TARGET_SR

    print(f"  [i] File query: '{os.path.basename(file_path)}'")
    print(f"      Do dai: {duration:.2f}s | Tong mau: {total_samples}")

    chunks = []
    if total_samples <= WINDOW_SAMPLES:
        padded = np.pad(audio, (0, WINDOW_SAMPLES - total_samples),
                        mode="constant", constant_values=0.0)
        chunks.append(padded)
        print(f"      -> Zero-pad -> 1 chunk")
    else:
        start = 0
        while start + WINDOW_SAMPLES <= total_samples:
            chunks.append(audio[start: start + WINDOW_SAMPLES])
            start += STEP_SAMPLES
        last_start = total_samples - WINDOW_SAMPLES
        if last_start > (start - STEP_SAMPLES):
            chunks.append(audio[last_start:])
        print(f"      -> Sliding window -> {len(chunks)} chunks")

    # Trich 26D tho -> chuan hoa + weight tung chunk
    query_vectors = []
    for c in chunks:
        raw_vec = _extract_raw_26d(c)
        query_vectors.append(_normalize_and_weight(raw_vec, scaler))

    # Meta goc (Hz that) lay tu chunk dau tien de hien thi UI
    query_meta = _extract_meta(chunks[0])

    return query_vectors, query_meta


# ──────────────────────────────────────────────
# TIM KIEM & GOP NHOM KET QUA
# ──────────────────────────────────────────────

def search(query_vectors: list, collection) -> list:
    """
    Nen TOAN BO query_vectors vao ChromaDB.
    Gop nhom theo ten file, lay diem Cosine Similarity tot nhat.
    Tra ve Top 5, sap xep giam dan.
    """
    results = collection.query(
        query_embeddings=query_vectors,
        n_results=TOP_K_QUERY,
        include=["metadatas", "distances"]
    )

    best_score = defaultdict(lambda: -1.0)
    file_meta  = {}

    for row_dists, row_metas in zip(results["distances"], results["metadatas"]):
        for dist, meta in zip(row_dists, row_metas):
            similarity = round(1.0 - dist, 6)
            fname = meta.get("file_name", "unknown")
            if similarity > best_score[fname]:
                best_score[fname] = similarity
                file_meta[fname]  = meta

    ranked = sorted(best_score.items(), key=lambda x: x[1], reverse=True)
    top_results = []
    for fname, score in ranked[:TOP_N_RESULTS]:
        meta = file_meta[fname]
        top_results.append({
            "rank":           len(top_results) + 1,
            "file_name":      fname,
            "similarity":     score,
            "speaker":        meta.get("speaker",        "N/A"),
            "dialect":        meta.get("dialect",         "N/A"),
            # Metadata goc (gia tri Hz that) de hien thi UI
            "pitch_mean":     meta.get("pitch_mean",     0.0),
            "zcr_mean":       meta.get("zcr_mean",       0.0),
            "centroid_mean":  meta.get("centroid_mean",  0.0),
            "bandwidth_mean": meta.get("bandwidth_mean", 0.0),
            "rolloff_mean":   meta.get("rolloff_mean",   0.0),
        })

    return top_results


# ──────────────────────────────────────────────
# HAM CONG KHAI (DUNG TU app.py)
# ──────────────────────────────────────────────

def run_search(query_file_path: str) -> dict:
    """
    API cong khai duoc goi boi app.py (Flask).
    Tra ve dict JSON-serializable.
    """
    t_start = time.time()

    scaler     = load_scaler()
    collection = get_collection()
    query_vectors, query_meta = process_query(query_file_path, scaler)
    top_results = search(query_vectors, collection)

    elapsed_ms = round((time.time() - t_start) * 1000, 1)

    # Canh bao gioi tinh qua F0
    gender_warning = None
    q_pitch = query_meta["pitch"]
    if q_pitch == 0.0:
        gender_warning = (
            "Khong phat hien am vi huu thanh (F0 = 0 Hz). "
            "File co the la tieng on, am thanh khong ro hoac file trong."
        )
    elif q_pitch > FEMALE_PITCH_THRESHOLD:
        gender_warning = (
            f"Canh bao: File truy van co F0 \u2248 {q_pitch:.0f} Hz "
            f"(> {FEMALE_PITCH_THRESHOLD:.0f} Hz) \u2014 Day co the la GIONG NU. "
            "CSDL chi chua giong NAM, ket qua tuong dong co the khong chinh xac!"
        )

    return {
        "query_meta":     query_meta,
        "results":        top_results,
        "elapsed_ms":     elapsed_ms,
        "num_chunks":     len(query_vectors),
        "gender_warning": gender_warning,
    }


# ──────────────────────────────────────────────
# CHAY THU TU DONG LENH (CLI)
# ──────────────────────────────────────────────

def _print_results(search_output: dict):
    qm = search_output["query_meta"]
    print("\n" + "=" * 65)
    print("  KET QUA TIM KIEM — Top 5 File Giong Nhat")
    print("=" * 65)
    print(f"  Thoi gian  : {search_output['elapsed_ms']} ms")
    print(f"  So chunks  : {search_output['num_chunks']}")
    print(f"\n  Dac trung FILE QUERY (gia tri goc - Hz that):")
    print(f"    Pitch    = {qm['pitch']:.1f} Hz")
    print(f"    ZCR      = {qm['zcr']:.6f}")
    print(f"    Centroid = {qm['centroid']:.1f} Hz")
    print(f"    Bandwidth= {qm['bandwidth']:.1f} Hz")

    if search_output.get("gender_warning"):
        print(f"\n  [!] CANH BAO: {search_output['gender_warning']}")

    print("-" * 65)
    for r in search_output["results"]:
        print(f"\n  #{r['rank']} | {r['file_name']}")
        print(f"      Similarity : {r['similarity']*100:.2f}%")
        print(f"      Speaker    : {r['speaker']}  |  Dialect: {r['dialect']}")
        print(f"      Pitch      : {r['pitch_mean']:.1f} Hz")
        print(f"      ZCR        : {r['zcr_mean']:.6f}  (delta={abs(r['zcr_mean'] - qm['zcr']):.6f})")
        print(f"      Centroid   : {r['centroid_mean']:.1f} Hz  (delta={abs(r['centroid_mean'] - qm['centroid']):.1f})")
        print(f"      Bandwidth  : {r['bandwidth_mean']:.1f} Hz")
        print(f"      Rolloff    : {r['rolloff_mean']:.1f} Hz")

    print("\n" + "=" * 65)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Cach dung:  python search_engine.py <duong_dan_file_am_thanh>")
        print("Vi du:      python search_engine.py ten_file.wav")
        sys.exit(1)

    query_file = os.path.abspath(sys.argv[1])
    W = 70

    print("=" * W)
    print("  YEU CAU 4b — KET QUA TRUNG GIAN QUA TRINH TIM KIEM")
    print("  Custom Vector 26D | Min-Max Scaling | Feature Weighting | ChromaDB")
    print("=" * W)

    t0 = time.time()

    # ═══════════════════════════════════════════════════════════
    # BUOC 0: TAI CAU HINH (scaler_config.json + ChromaDB)
    # ═══════════════════════════════════════════════════════════
    print("\n[BUOC 0] TAI CAU HINH HE THONG")
    print("-" * W)
    scaler     = load_scaler()
    collection = get_collection()
    fmin = scaler["feat_min"]
    fmax = scaler["feat_max"]
    wts  = scaler["weight_vector"]
    print(f"  scaler_config.json : OK  (embed_dim = {EMBED_DIM}D)")
    print(f"  ChromaDB           : {collection.count()} ban ghi | collection = '{COLLECTION_NAME}'")
    print(f"  Dai chuẩn hóa Pitch[14] : [{fmin[14]:.1f} Hz -> {fmax[14]:.1f} Hz]  -> [0.0 -> 1.0]")
    print(f"  Dai chuẩn hóa ZCR  [22] : [{fmin[22]:.5f}  -> {fmax[22]:.5f} ] -> [0.0 -> 1.0]")
    print(f"  Trong so Contrast  [0]  : x{wts[0]}   |  Trong so RMS [24] : x{wts[24]}")

    # ═══════════════════════════════════════════════════════════
    # BUOC 1: DOC FILE & SLIDING WINDOW
    # ═══════════════════════════════════════════════════════════
    print(f"\n[BUOC 1] DOC FILE AM THANH & PHAN CHUNK (Overlapping Sliding Window)")
    print("-" * W)
    # Kiem tra file ton tai
    if not os.path.isfile(query_file):
        print(f"  [LOI] Khong tim thay file: {query_file}")
        sys.exit(1)

    # Load audio — fallback sang scipy neu soundfile loi tren Windows
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            audio, _ = librosa.load(query_file, sr=TARGET_SR, mono=True)
    except Exception:
        from scipy.io import wavfile as _wf
        orig_sr, data = _wf.read(query_file)
        if data.ndim > 1:
            data = data.mean(axis=1)
        audio = data.astype(np.float32) / np.iinfo(data.dtype).max
        if orig_sr != TARGET_SR:
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=TARGET_SR)

    n_samples = len(audio)
    duration  = n_samples / TARGET_SR
    print(f"  File     : {os.path.basename(query_file)}")
    print(f"  Do dai   : {duration:.3f}s  |  {n_samples} mau  |  SR = {TARGET_SR} Hz")
    print(f"  Cua so   : {WINDOW_DUR}s ({WINDOW_SAMPLES} mau)  |  Buoc truot = {STEP_DUR}s ({STEP_SAMPLES} mau)")


    chunks, starts = [], []
    if n_samples <= WINDOW_SAMPLES:
        chunks.append(np.pad(audio, (0, WINDOW_SAMPLES - n_samples), constant_values=0.0))
        starts.append(0)
        print(f"  => File <= {WINDOW_DUR}s: Zero-pad -> 1 chunk duy nhat [0.0s — {WINDOW_DUR}s]")
    else:
        s = 0
        while s + WINDOW_SAMPLES <= n_samples:
            chunks.append(audio[s: s + WINDOW_SAMPLES])
            starts.append(s)
            s += STEP_SAMPLES
        last = n_samples - WINDOW_SAMPLES
        if last > (starts[-1] if starts else -1):
            chunks.append(audio[last:])
            starts.append(last)
        print(f"  => Sinh ra {len(chunks)} chunks:")
        for i, s in enumerate(starts):
            print(f"     Chunk {i}: [{s/TARGET_SR:.2f}s — {(s+WINDOW_SAMPLES)/TARGET_SR:.2f}s]")

    # ═══════════════════════════════════════════════════════════
    # BUOC 2: TRICH XUAT 26D + CHUAN HOA + TRONG SO (mau Chunk 0)
    # ═══════════════════════════════════════════════════════════
    print(f"\n[BUOC 2] TRICH XUAT VECTOR 26D → CHUAN HOA Min-Max → NHAN TRONG SO")
    print(f"         (Hien thi gia tri mau cua Chunk 0)")
    print("-" * W)
    denom = np.where(fmax - fmin == 0, 1.0, fmax - fmin)
    raw0  = _extract_raw_26d(chunks[0])
    norm0 = np.clip((raw0 - fmin) / denom, 0.0, 1.0)
    wt0   = norm0 * wts

    ROWS = [
        ("Contrast_Mean[0]",   0,  "Vocal tract - dai tần 0"),
        ("Contrast_Mean[6]",   6,  "Vocal tract - dai tần 6"),
        ("Contrast_Std[7]",    7,  "Do bien dong dai tần 0"),
        ("Contrast_Std[13]",   13, "Do bien dong dai tần 6"),
        ("Pitch_Mean[14]",     14, "Tan so co ban F0 (Hz)"),
        ("Pitch_Std[15]",      15, "Do bien dong F0"),
        ("Centroid_Mean[16]",  16, "Do sang am sac (Hz)"),
        ("Bandwidth_Mean[18]", 18, "Do day pho am (Hz)"),
        ("Rolloff_Mean[20]",   20, "Phan bo nang luong (Hz)"),
        ("ZCR_Mean[22]",       22, "Am gio / kho am (rate)"),
        ("ZCR_Std[23]",        23, "Bien dong ZCR"),
        ("RMS_Mean[24]",       24, "Cuong do am (RMS)"),
        ("RMS_Std[25]",        25, "Bien dong cuong do"),
    ]
    print(f"  {'Chieu (y nghia)':<28} {'Gia tri tho':>13} {'Min-Max':>8} {'x Trong so':>11}  W")
    print(f"  {'-'*28} {'-'*13} {'-'*8} {'-'*11}  {'-'*4}")
    for lbl, idx, note in ROWS:
        print(f"  {lbl:<22} ({note[:16]:<16}) "
              f"{raw0[idx]:>10.4f}  {norm0[idx]:>6.4f}  {wt0[idx]:>9.4f}  x{wts[idx]}")

    # Tao query_vectors cho tat ca chunks
    query_vectors = []
    for c in chunks:
        query_vectors.append(_normalize_and_weight(_extract_raw_26d(c), scaler))

    # ═══════════════════════════════════════════════════════════
    # BUOC 3: TRUY VAN CHROMADB — KET QUA TUNG CHUNK
    # ═══════════════════════════════════════════════════════════
    print(f"\n[BUOC 3] TRUY VAN CHROMADB (Cosine Distance) — TOP {TOP_K_QUERY} TUNG CHUNK")
    print("-" * W)
    raw_results = collection.query(
        query_embeddings=query_vectors,
        n_results=TOP_K_QUERY,
        include=["metadatas", "distances"]
    )
    for ci, (dists, metas) in enumerate(
            zip(raw_results["distances"], raw_results["metadatas"])):
        t_s = starts[ci] / TARGET_SR
        t_e = (starts[ci] + WINDOW_SAMPLES) / TARGET_SR
        print(f"\n  --- Chunk {ci}  [{t_s:.2f}s — {t_e:.2f}s] ---")
        print(f"  {'#':<3} {'Cosine Dist':>11}  {'Similarity':>10}  {'File':<36}  Spk")
        for ri, (d, m) in enumerate(zip(dists, metas)):
            sim   = 1.0 - d
            fname = m.get("file_name", "?")[:35]
            spk   = m.get("speaker", "?")
            print(f"  {ri+1:<3} {d:>11.6f}  {sim:>10.4f}  {fname:<36}  {spk}")

    # ═══════════════════════════════════════════════════════════
    # BUOC 4: GOP NHOM — LAY DIEM TOT NHAT MOI FILE
    # ═══════════════════════════════════════════════════════════
    print(f"\n[BUOC 4] GOP NHOM KET QUA — DIEM TOT NHAT TOAN BO CHUNKS")
    print("-" * W)
    best_score = defaultdict(lambda: -1.0)
    file_meta  = {}
    appear_cnt = defaultdict(int)
    for dists, metas in zip(raw_results["distances"], raw_results["metadatas"]):
        for d, m in zip(dists, metas):
            sim   = round(1.0 - d, 6)
            fname = m.get("file_name", "?")
            appear_cnt[fname] += 1
            if sim > best_score[fname]:
                best_score[fname] = sim
                file_meta[fname]  = m

    ranked    = sorted(best_score.items(), key=lambda x: x[1], reverse=True)
    top5_set  = {x[0] for x in ranked[:5]}
    print(f"  {'File':<42} {'Best Sim':>9}  {'Xuat hien':>10}  Ghi chu")
    print(f"  {'-'*42} {'-'*9}  {'-'*10}  {'-'*8}")
    for fname, score in ranked[:15]:
        tag = " <- TOP5" if fname in top5_set else ""
        print(f"  {fname[:41]:<42} {score:>9.4f}  "
              f"{appear_cnt[fname]:>4}/{len(chunks)} chunks{tag}")

    # ═══════════════════════════════════════════════════════════
    # BUOC 5: KET QUA CUOI CUNG — TOP 5
    # ═══════════════════════════════════════════════════════════
    qm = _extract_meta(chunks[0])
    print(f"\n[BUOC 5] KET QUA CUOI CUNG — TOP {TOP_N_RESULTS} FILES GIONG NHAT")
    print("=" * W)
    print(f"  Dac trung FILE QUERY (gia tri goc - Hz that):")
    print(f"    Pitch = {qm['pitch']:.1f} Hz  |  Centroid = {qm['centroid']:.0f} Hz"
          f"  |  ZCR = {qm['zcr']:.5f}  |  Bandwidth = {qm['bandwidth']:.0f} Hz")
    print("-" * W)
    for i, (fname, score) in enumerate(ranked[:TOP_N_RESULTS]):
        m  = file_meta[fname]
        pm = m.get("pitch_mean",     0.0)
        cm = m.get("centroid_mean",  0.0)
        zm = m.get("zcr_mean",       0.0)
        bm = m.get("bandwidth_mean", 0.0)
        print(f"\n  #{i+1}  {fname}")
        print(f"      Similarity  : {score*100:.2f}%  "
              f"|  Xuat hien: {appear_cnt[fname]}/{len(chunks)} chunks")
        print(f"      Speaker     : {m.get('speaker','?')}  "
              f"|  Dialect   : {m.get('dialect','?')}")
        print(f"      Pitch       : {pm:.1f} Hz   "
              f"(delta = {abs(pm - qm['pitch']):.1f} Hz)")
        print(f"      Centroid    : {cm:.0f} Hz   "
              f"(delta = {abs(cm - qm['centroid']):.0f} Hz)")
        print(f"      ZCR         : {zm:.5f}   "
              f"(delta = {abs(zm - qm['zcr']):.5f})")
        print(f"      Bandwidth   : {bm:.0f} Hz")

    elapsed = round((time.time() - t0) * 1000, 1)
    print(f"\n{'='*W}")
    print(f"  Tong thoi gian xu ly: {elapsed} ms")
    print(f"{'='*W}\n")
