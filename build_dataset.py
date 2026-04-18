# -*- coding: utf-8 -*-
# =============================================================================
# GIAI DOAN 1: XAY DUNG BO DU LIEU (Build Dataset)
# =============================================================================
# Muc tieu: Loc ra 500 file am thanh giong nam tu ViSpeech,
#           chuan hoa: 16kHz, 5.0 giay, Mono .wav
# =============================================================================

import os
import sys
import io
import pandas as pd
import numpy as np
import librosa
import soundfile as sf
from tqdm import tqdm
import shutil

# Buoc nay can thiet de tranh loi UnicodeEncodeError tren Windows console
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# ──────────────────────────────────────────────
# CAU HINH DUONG DAN & THAM SO
# ──────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
TRAINSET_DIR  = os.path.join(BASE_DIR, "dataset", "trainset")
METADATA_CSV  = os.path.join(BASE_DIR, "dataset", "metadata", "trainset.csv")
OUTPUT_DIR    = os.path.join(BASE_DIR, "ViSpeech_500_Male_5s")

TARGET_SR     = 16_000          # Tan so lay mau muc tieu (Hz)
TARGET_DUR    = 5.0             # Do dai muc tieu (giay)
TARGET_SAMPLES = int(TARGET_SR * TARGET_DUR)   # = 80,000 mau
NUM_FILES     = 500             # So file can lay

MALE_GENDERS  = {"Male", "male", "Nam", "nam"}   # Cac gia tri gioi tinh nam

def setup_output_dir():
    """Tao thu muc dau ra, xoa neu da ton tai de chay lai sach."""
    if os.path.exists(OUTPUT_DIR):
        print(f"[!] Thu muc '{OUTPUT_DIR}' da ton tai. Xoa de tao lai...")
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR)
    print(f"[+] Da tao thu muc dau ra: {OUTPUT_DIR}")

def load_metadata():
    """Doc file CSV va loc ra cac hang du lieu giong Nam."""
    print(f"\n[*] Doc metadata tu: {METADATA_CSV}")
    df = pd.read_csv(METADATA_CSV)

    print(f"    Tong so ban ghi: {len(df)}")
    print(f"    Cac cot: {list(df.columns)}")

    # Loc theo cot 'gender' (co the la 'Male' hoac 'Nam')
    mask_male = df["gender"].isin(MALE_GENDERS)
    df_male = df[mask_male].copy()

    print(f"    So ban ghi giong Nam: {len(df_male)}")

    if len(df_male) == 0:
        print("[!] Khong tim thay du lieu giong Nam! Kiem tra lai cot 'gender' trong CSV.")
        print(f"    Cac gia tri 'gender' hien co: {df['gender'].unique()}")
        sys.exit(1)

    return df_male

def pad_or_trim(audio: np.ndarray, target_samples: int) -> np.ndarray:
    """
    Nen cat hoac bu lang (Zero-padding) mang audio ve dung 'target_samples' mau.
    """
    if len(audio) >= target_samples:
        # Cat bo phan thua
        return audio[:target_samples]
    else:
        # Bu them khoang lang (silence) o cuoi
        pad_length = target_samples - len(audio)
        return np.pad(audio, (0, pad_length), mode="constant", constant_values=0.0)

def process_one_file(mp3_path: str, out_wav_path: str) -> bool:
    """
    Xu ly 1 file MP3 -> WAV:
      1. Tai audio bang librosa (tu dong downsample ve 16kHz, chuyen Mono)
      2. Nen cat / bu lang ve dung 5.0 giay
      3. Luu ra file .wav bang soundfile

    Tra ve True neu thanh cong, False neu co loi.
    """
    try:
        # Buoc 1: Tai & downsample
        audio, _ = librosa.load(mp3_path, sr=TARGET_SR, mono=True)

        # Buoc 2: Chuan hoa do dai
        audio = pad_or_trim(audio, TARGET_SAMPLES)

        # Dam bao kieu du lieu float32 chuan
        audio = audio.astype(np.float32)

        # Buoc 3: Luu file WAV (PCM 16-bit, 1 kenh, 16kHz)
        sf.write(out_wav_path, audio, TARGET_SR, subtype="PCM_16")
        return True

    except Exception as e:
        print(f"\n    [!] Loi xu ly '{os.path.basename(mp3_path)}': {e}")
        return False

def build_dataset():
    """Ham chinh: Chay toan bo quy trinh Giai doan 1."""
    print("=" * 60)
    print("  GIAI DOAN 1: XAY DUNG BO DU LIEU (Build Dataset)")
    print("=" * 60)

    # 1. Tao thu muc dau ra
    setup_output_dir()

    # 2. Doc & loc metadata
    df_male = load_metadata()

    # 3. Lay toi da NUM_FILES hang de xu ly
    #    Uu tien lay du 500, neu khong du thi lay het
    df_selected = df_male.head(NUM_FILES).reset_index(drop=True)
    print(f"\n[*] Se xu ly {len(df_selected)} file...")

    # 4. Xu ly tung file
    ok_count   = 0
    fail_count = 0
    skipped    = 0

    saved_files = []   # Danh sach file da luu thanh cong

    with tqdm(total=len(df_selected), desc="Xu ly audio", ncols=80, unit="file") as pbar:
        for idx, row in df_selected.iterrows():
            audio_name = row["audio_name"]   # VD: "ViSpeech_00001.mp3"
            speaker    = row["speaker"]       # VD: "SPK0001"
            dialect    = row["dialect"]       # VD: "Central"

            mp3_path = os.path.join(TRAINSET_DIR, audio_name)

            if not os.path.exists(mp3_path):
                pbar.set_postfix(status="MISSING")
                pbar.update(1)
                skipped += 1
                continue

            # Ten file dau ra: giu nguyen so thu tu goc de de truy vet
            base_name   = os.path.splitext(audio_name)[0]  # "ViSpeech_00001"
            out_name    = f"{base_name}_{dialect}_{speaker}.wav"
            out_wav_path = os.path.join(OUTPUT_DIR, out_name)

            success = process_one_file(mp3_path, out_wav_path)
            if success:
                ok_count += 1
                saved_files.append({
                    "file_name": out_name,
                    "speaker":   speaker,
                    "dialect":   dialect,
                    "gender":    row["gender"]
                })
                pbar.set_postfix(ok=ok_count, fail=fail_count)
            else:
                fail_count += 1

            pbar.update(1)

    # 5. In bao cao ket qua
    print("\n" + "=" * 60)
    print("  KET QUA GIAI DOAN 1")
    print("=" * 60)
    print(f"  [OK] Thanh cong : {ok_count} files")
    print(f"  [XX] That bai   : {fail_count} files")
    print(f"  [ -] Khong tim thay (missing): {skipped} files")
    print(f"  =>  Tong cong da luu: {ok_count} files WAV vao '{OUTPUT_DIR}'")

    # 6. Luu file manifest (danh sach cac file da xu ly, dung cho Giai doan 2)
    manifest_path = os.path.join(BASE_DIR, "manifest.csv")
    df_manifest = pd.DataFrame(saved_files)
    df_manifest.to_csv(manifest_path, index=False, encoding="utf-8")
    print(f"\n[+] Da luu manifest tai: {manifest_path}")
    print(f"    (File nay ghi lai thong tin 500 file WAV de dung o Giai doan 2)")

    if ok_count == 0:
        print("\n[!] CANH BAO: Khong co file nao duoc xu ly thanh cong!")
        print("    Kiem tra lai duong dan TRAINSET_DIR va METADATA_CSV.")
    elif ok_count < NUM_FILES:
        print(f"\n[!] CANH BAO: Chi co {ok_count}/{NUM_FILES} file. "
              "Co the do file MP3 goc bi thieu trong thu muc trainset.")

    print("\n[*] Giai doan 1 hoan thanh!\n")
    return ok_count

if __name__ == "__main__":
    build_dataset()
