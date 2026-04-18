# =============================================================================
# GIAI DOAN 4: DONG CO TIM KIEM THONG MINH (Search Engine)
# =============================================================================
# Ky thuat chinh: Cua so truot chong lap (Overlapping Sliding Window)
#   - Cua so 5s, buoc truot 2s
#   - File < 5s: Zero-pad -> 1 vector
#   - File > 5s: Tao nhieu chunk chong lap -> nhieu vectors
#
# Tim kiem ChromaDB -> Gop nhom -> Hien thi Top 5 + metadata doi chieu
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
COLLECTION_NAME = "male_voices"

TARGET_SR       = 16_000
TARGET_DUR      = 5.0
TARGET_SAMPLES  = int(TARGET_SR * TARGET_DUR)   # 80,000

WINDOW_DUR      = 5.0                            # Kich thuoc cua so (s)
STEP_DUR        = 2.0                            # Buoc truot (s)
WINDOW_SAMPLES  = int(TARGET_SR * WINDOW_DUR)   # 80,000
STEP_SAMPLES    = int(TARGET_SR * STEP_DUR)      # 32,000

N_MFCC          = 13
TOP_K_QUERY     = 10   # Lay 10 ung vien truoc khi gop nhom -> Top 5
TOP_N_RESULTS   = 5    # Ket qua cuoi cung tra ve

# ──────────────────────────────────────────────
# KET NOI CHROMADB
# ──────────────────────────────────────────────

def get_collection():
    """Ket noi den ChromaDB persistent va tra ve collection."""
    if not os.path.exists(CHROMA_DIR):
        raise FileNotFoundError(
            f"ChromaDB chua duoc tao tai '{CHROMA_DIR}'.\n"
            "  -> Hay chay Giai doan 2 & 3 (build_database.py) truoc!"
        )
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
        return collection
    except Exception:
        raise ValueError(
            f"Collection '{COLLECTION_NAME}' khong ton tai trong ChromaDB.\n"
            "  -> Hay chay lai build_database.py."
        )

# ──────────────────────────────────────────────
# TRICH XUAT DAC TRUNG (Giong Giai doan 2)
# ──────────────────────────────────────────────

def _extract_mfcc_from_chunk(chunk: np.ndarray, sr: int = TARGET_SR) -> list:
    """Trich MFCC 13 chieu tu 1 doan audio numpy array."""
    mfcc_matrix = librosa.feature.mfcc(y=chunk, sr=sr, n_mfcc=N_MFCC)
    return np.mean(mfcc_matrix, axis=1).tolist()

def _extract_meta_features(chunk: np.ndarray, sr: int = TARGET_SR) -> dict:
    """Trich cac dac trung phu (ZCR, Centroid) tu 1 doan audio."""
    zcr      = float(np.mean(librosa.feature.zero_crossing_rate(chunk)))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=chunk, sr=sr)))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=chunk, sr=sr)))

    f0, voiced_flag, _ = librosa.pyin(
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

def process_query(file_path: str) -> tuple[list, dict]:
    """
    Xu ly file am thanh query (bat ky do dai) bang ky thuat Cua so truot.

    Tra ve:
        (query_vectors, query_meta)
        - query_vectors: list cac MFCC vector de nen vao ChromaDB
        - query_meta   : dict dac trung cua query (lay tu chunk dau tien)
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File khong ton tai: {file_path}")

    # Tai audio (bat ky sample rate, tu dong resample ve 16kHz)
    audio, _ = librosa.load(file_path, sr=TARGET_SR, mono=True)
    total_samples = len(audio)
    duration = total_samples / TARGET_SR

    print(f"  [i] File query: '{os.path.basename(file_path)}'")
    print(f"      Do dai: {duration:.2f}s | Tong mau: {total_samples}")

    chunks = []

    if total_samples <= WINDOW_SAMPLES:
        # Truong hop 1: File ngan hon hoac bang 5s → Zero-pad
        padded = np.pad(audio, (0, WINDOW_SAMPLES - total_samples),
                        mode="constant", constant_values=0.0)
        chunks.append(padded)
        print(f"      → Zero-pad → 1 chunk")
    else:
        # Truong hop 2: File dai hon 5s → Cua so truot
        start = 0
        while start + WINDOW_SAMPLES <= total_samples:
            chunk = audio[start: start + WINDOW_SAMPLES]
            chunks.append(chunk)
            start += STEP_SAMPLES

        # "Vet mang": lay them chunk 5s CUOI CUNG (tranh bo sot phan cuoi)
        last_start = total_samples - WINDOW_SAMPLES
        if last_start > (start - STEP_SAMPLES):
            chunks.append(audio[last_start:])

        print(f"      → Sliding window → {len(chunks)} chunks")

    # Trich MFCC tu tung chunk
    query_vectors = [_extract_mfcc_from_chunk(c) for c in chunks]

    # Trich meta tu chunk dau tien (dai dien cho ca file)
    query_meta = _extract_meta_features(chunks[0])

    return query_vectors, query_meta

# ──────────────────────────────────────────────
# TIM KIEM & GOP NHOM KET QUA
# ──────────────────────────────────────────────

def search(query_vectors: list, collection) -> list:
    """
    Nen TOAN BO query_vectors vao ChromaDB trong 1 lan truy van.
    Gop nhom ket qua theo ten file, lay diem tot nhat (cosine similarity cao nhat).
    Tra ve Top N ket qua, sap xep giam dan theo similarity.
    """
    results = collection.query(
        query_embeddings=query_vectors,
        n_results=TOP_K_QUERY,
        include=["metadatas", "distances"]
    )

    # ChromaDB tra ve list[list[...]] (moi hang = 1 query vector)
    # Gop nhom: key = file_name, value = iem similarity tot nhat
    best_score = defaultdict(lambda: -1.0)
    file_meta  = {}

    for row_dists, row_metas in zip(results["distances"], results["metadatas"]):
        for dist, meta in zip(row_dists, row_metas):
            # Voi khong gian cosine: distance = 1 - similarity
            # => similarity = 1 - distance
            similarity = round(1.0 - dist, 6)
            fname = meta.get("file_name", "unknown")

            if similarity > best_score[fname]:
                best_score[fname] = similarity
                file_meta[fname]  = meta

    # Sap xep giam dan theo similarity
    ranked = sorted(best_score.items(), key=lambda x: x[1], reverse=True)
    top_results = []
    for fname, score in ranked[:TOP_N_RESULTS]:
        meta = file_meta[fname]
        top_results.append({
            "rank":           len(top_results) + 1,
            "file_name":      fname,
            "similarity":     score,
            "speaker":        meta.get("speaker", "N/A"),
            "dialect":        meta.get("dialect",  "N/A"),
            "pitch_mean":     meta.get("pitch_mean",     0.0),
            "zcr_mean":       meta.get("zcr_mean",       0.0),
            "centroid_mean":  meta.get("centroid_mean",  0.0),
            "bandwidth_mean": meta.get("bandwidth_mean", 0.0),
        })

    return top_results

# ──────────────────────────────────────────────
# HAM CONG KHAI (DUNG TU app.py)
# ──────────────────────────────────────────────

def run_search(query_file_path: str) -> dict:
    """
    API cong khai duoc goi boi app.py (Flask).
    Tra ve dict JSON-serializable:
    {
        "query_meta": {...},
        "results": [...Top 5...],
        "elapsed_ms": float
    }
    """
    t_start = time.time()

    collection = get_collection()
    query_vectors, query_meta = process_query(query_file_path)
    top_results = search(query_vectors, collection)

    elapsed_ms = round((time.time() - t_start) * 1000, 1)

    return {
        "query_meta":  query_meta,
        "results":     top_results,
        "elapsed_ms":  elapsed_ms,
        "num_chunks":  len(query_vectors),
    }

# ──────────────────────────────────────────────
# CHAY THU TU DONG LENH (CLI)
# ──────────────────────────────────────────────

def _print_results(search_output: dict):
    """In ket qua ra console theo dinh dang dep."""
    qm = search_output["query_meta"]
    print("\n" + "=" * 62)
    print("  KET QUA TIM KIEM — Top 5 File Giong Nhat")
    print("=" * 62)
    print(f"  File query : {len(search_output['results'])} ket qua")
    print(f"  Thoi gian  : {search_output['elapsed_ms']} ms")
    print(f"  So chunks  : {search_output['num_chunks']}")
    print(f"\n  Dac trung FILE QUERY:")
    print(f"    ZCR      = {qm['zcr']:.6f}   (do nham/khan)")
    print(f"    Centroid = {qm['centroid']:.1f} Hz  (do sang am sac)")
    print(f"    Pitch    = {qm['pitch']:.1f} Hz  (tan so giong chinh)")
    print("-" * 62)

    for r in search_output["results"]:
        print(f"\n  #{r['rank']} | {r['file_name']}")
        print(f"      Similarity : {r['similarity']*100:.2f}%")
        print(f"      Speaker    : {r['speaker']}  |  Dialect: {r['dialect']}")
        print(f"      Pitch      : {r['pitch_mean']:.1f} Hz")
        zcr_diff = abs(r['zcr_mean'] - qm['zcr'])
        cen_diff = abs(r['centroid_mean'] - qm['centroid'])
        print(f"      ZCR        : {r['zcr_mean']:.6f}  (delta={zcr_diff:.6f})")
        print(f"      Centroid   : {r['centroid_mean']:.1f} Hz  (delta={cen_diff:.1f})")
        print(f"      Bandwidth  : {r['bandwidth_mean']:.1f} Hz")

    print("\n" + "=" * 62)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Cach dung:  python search_engine.py <duong_dan_file_am_thanh>")
        print("Vi du:      python search_engine.py test_query.wav")
        sys.exit(1)

    query_file = sys.argv[1]
    print("=" * 62)
    print("  GIAI DOAN 4: TIM KIEM AM THANH (Search Engine)")
    print("=" * 62)

    output = run_search(query_file)
    _print_results(output)
