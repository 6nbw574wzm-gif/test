
import time
from pathlib import Path

import numpy as np
import torch

from omnicardio.cardiocodec.inference import load_frozen_codec
from omnicardio.cardiolm.inference import (
    load_frozen_lm,
    prepare_condition_layout,
)
from omnicardio.cardiolm.model import CardioLM
from omnicardio.cardiolm.tasks import Task
from omnicardio.cardiocodec.model import CardioCodec
from omnicardio.contracts import Modality


ROOT = Path(__file__).resolve().parent

CODEC_PATH = ROOT / "cardiocodec" / "medium.pt"
LM_PATH = ROOT / "finetuned" / "medium_ppg_to_ecg.pt"
INPUT_PATH = ROOT / "ppg_500.npy"
OUTPUT_DIR = ROOT / "benchmark_output"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    print("=" * 60)
    print("OmniCardio PPG -> ECG Benchmark")
    print("=" * 60)

    print("Device:", DEVICE)

    # 1. 检查输入
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Missing input file: {INPUT_PATH}\n"
            "Please provide a normalized 500-sample PPG signal."
        )

    ppg = np.load(INPUT_PATH, allow_pickle=False)
    ppg = np.asarray(ppg, dtype=np.float32).squeeze()

    if ppg.shape != (500,):
        raise ValueError(
            f"Expected PPG shape (500,), got {ppg.shape}"
        )

    if not np.isfinite(ppg).all():
        raise ValueError("PPG contains NaN or Inf.")

    print("\n[Input]")
    print("Shape:", ppg.shape)
    print("Min:", float(ppg.min()))
    print("Max:", float(ppg.max()))

    # 2. 加载 Codec
    print("\n[1/4] Loading CardioCodec...")

    codec = load_frozen_codec(
        CODEC_PATH,
        device=DEVICE,
    )

    # 3. 加载 Medium-F PPG -> ECG
    print("[2/4] Loading CardioLM...")

    model = load_frozen_lm(
        LM_PATH,
        device=DEVICE,
    )

    model.config.assert_codec_compatible(codec.config)

    print("Codebooks:", model.config.num_codebooks)
    print("Codebook size:", model.config.codebook_size)
    print("Compression factor:", codec.config.compression_factor)

    # 4. 准备 PPG
    ppg_tensor = torch.from_numpy(ppg).unsqueeze(0).to(DEVICE)

    ppg_modality = torch.tensor(
        [int(Modality.PPG)],
        dtype=torch.long,
        device=DEVICE,
    )

    # 保存 PPG 编码 Token，供后续 Core ML 对照
    with torch.inference_mode():
        ppg_codes = codec.encode(
            ppg_tensor,
            ppg_modality,
        )["codes"]

    print("\n[PPG Encoder]")
    print("PPG codes:", tuple(ppg_codes.shape))

    conditions = [[
        {
            "modality": int(Modality.PPG),
            "waveform": ppg_tensor[0],
            "start_sample": 0,
        }
    ]]

    token_length = 500 // codec.config.compression_factor

    condition_layout = prepare_condition_layout(
        conditions=conditions,
        codec=codec,
        reference_token_lengths=[token_length],
        device=DEVICE,
        num_codebooks=model.config.num_codebooks,
    )

    # 5. 三层 RVQ 自回归生成
    print("\n[3/4] Generating ECG tokens...")

    target_modalities = torch.tensor(
        [int(Modality.ECG)],
        dtype=torch.long,
        device=DEVICE,
    )

    task_ids = torch.tensor(
        [int(Task.TRANSLATE)],
        dtype=torch.long,
        device=DEVICE,
    )

    target_start_sample = torch.zeros(
        1,
        dtype=torch.long,
        device=DEVICE,
    )

    start_time = time.perf_counter()

    with torch.inference_mode():
        generated_codes = model.generate(
            condition_layout=condition_layout,
            target_modalities=target_modalities,
            task_ids=task_ids,
            target_start_sample=target_start_sample,
            prediction_length=token_length,
            compression_factor=codec.config.compression_factor,
            sample=False,
        )

        # 6. Codec 解码 ECG
        ecg = codec.decode_codes(
            generated_codes,
            target_modalities,
        )

    elapsed = time.perf_counter() - start_time

    generated_codes = generated_codes.detach().cpu().numpy()
    ecg = ecg.detach().cpu().numpy()

    if not np.isfinite(ecg).all():
        raise FloatingPointError("ECG output contains NaN or Inf.")

    # 7. 保存基准数据
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_DIR / "ppg_to_ecg_baseline.npz",
        ppg=ppg,
        ppg_codes=ppg_codes.detach().cpu().numpy(),
        generated_codes=generated_codes,
        ecg=ecg,
    )

    np.save(OUTPUT_DIR / "generated_ecg.npy", ecg)

    print("\n[4/4] Complete")
    print("Generated token shape:", generated_codes.shape)
    print("Generated ECG shape:", ecg.shape)
    print("ECG min:", float(ecg.min()))
    print("ECG max:", float(ecg.max()))
    print("Generation time:", round(elapsed, 3), "seconds")

    print("\nSaved:")
    print(OUTPUT_DIR / "ppg_to_ecg_baseline.npz")
    print(OUTPUT_DIR / "generated_ecg.npy")

    print("\nBenchmark finished.")


if __name__ == "__main__":
    main()
