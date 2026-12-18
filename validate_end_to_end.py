import torch
import numpy as np
import coremltools as ct

from omnicardio.cardiocodec.config import CodecConfig
from omnicardio.cardiocodec.model import CardioCodec
from omnicardio.cardiolm.inference import (
    load_frozen_lm,
    encode_waveform_segments,
    build_condition_layout,
)

torch.manual_seed(42)
np.random.seed(42)

DEVICE = "cpu"
CF = 5
PREDICTION_LENGTH = 100
MAX_LENGTH = 208

print("========== 1. LOAD MODELS ==========")

ckpt = torch.load(
    "cardiocodec/medium.pt",
    map_location=DEVICE,
    weights_only=False,
)

codec_config = CodecConfig(**ckpt["codec_config"])
codec = CardioCodec(codec_config)
codec.load_state_dict(ckpt["model_state_dict"])
codec.eval()

model = load_frozen_lm(
    "finetuned/medium_ppg_to_ecg.pt",
    device=DEVICE,
)
model.eval()

lm_coreml = ct.models.MLModel(
    "CardioLM_Transformer.mlpackage",
    compute_units=ct.ComputeUnit.CPU_ONLY,
)

decoder_coreml = ct.models.MLModel(
    "ECGDecoder.mlpackage",
    compute_units=ct.ComputeUnit.CPU_ONLY,
)

assert model.config.num_codebooks == 1

print("All models loaded.")

print("\n========== 2. PPG ENCODING ==========")

waveform = torch.randn(1, 1, 500)

segments = [{
    "waveform": waveform[0],
    "modality": 0,
    "start_sample": 0,
}]

encoded = encode_waveform_segments(
    segments=segments,
    codec=codec,
    device=DEVICE,
    num_codebooks=1,
)

ppg_codes = encoded[0]

print("PPG:", tuple(waveform.shape))
print("PPG codes:", tuple(ppg_codes.shape))

conditions = [[{
    "modality": 0,
    "codes": ppg_codes,
    "start_sample": 0,
}]]

condition_layout = build_condition_layout(
    conditions=conditions,
    reference_token_lengths=[100],
    compression_factor=CF,
    num_codebooks=1,
    num_modalities=model.config.num_modalities,
    device=DEVICE,
)

print("Condition length:", condition_layout["max_length"])

target_modalities = torch.tensor([2], dtype=torch.long)
task_ids = torch.tensor([0], dtype=torch.long)
target_start_sample = torch.tensor([500], dtype=torch.long)

print("\n========== 3. OFFICIAL GENERATION ==========")

with torch.no_grad():
    official_codes = model.generate(
        condition_layout=condition_layout,
        target_modalities=target_modalities,
        task_ids=task_ids,
        target_start_sample=target_start_sample,
        prediction_length=PREDICTION_LENGTH,
        compression_factor=CF,
        sample=False,
    )

print("Official codes:", tuple(official_codes.shape))

print("\n========== 4. CORE ML AUTOREGRESSIVE GENERATION ==========")

generated = torch.zeros(
    1, PREDICTION_LENGTH, 1,
    dtype=torch.long,
)

for step in range(PREDICTION_LENGTH):
    batch = {
        "target_codes": generated[:, :step + 1, :],
        "target_modality": target_modalities,
        "target_start_sample": target_start_sample,
        "task_id": task_ids,
        "loss_mask": torch.ones(
            1, step + 1,
            dtype=torch.bool,
        ),
    }

    global_inputs = model.build_teacher_forcing_inputs(
        batch=batch,
        condition_layout=condition_layout,
        compression_factor=CF,
    )

    actual_length = global_inputs["tokens"].shape[1]

    if actual_length > MAX_LENGTH:
        raise RuntimeError(f"Sequence too long: {actual_length}")

    tokens = torch.zeros(1, MAX_LENGTH, 512)
    tokens[:, :actual_length] = global_inputs["tokens"].cpu()

    positions = torch.zeros(1, MAX_LENGTH)
    positions[:, :actual_length] = (
        global_inputs["position_ids"].cpu()
    )

    modalities = torch.zeros(
        1, MAX_LENGTH, dtype=torch.int32
    )
    modalities[:, :actual_length] = (
        global_inputs["modality_ids"].cpu().to(torch.int32)
    )

    allowed = torch.zeros(
        1, 1, MAX_LENGTH, MAX_LENGTH
    )
    allowed[:, :, :actual_length, :actual_length] = (
        global_inputs["allowed"].cpu().float()
    )

    result = lm_coreml.predict({
        "tokens": tokens.numpy().astype(np.float32),
        "allowed": allowed.numpy().astype(np.float32),
        "position_ids": positions.numpy().astype(np.float32),
        "modality_ids": modalities.numpy().astype(np.int32),
    })

    logits = result["logits"][0, actual_length - 1, :]
    next_code = int(np.argmax(logits))

    generated[0, step, 0] = next_code

    if (step + 1) % 10 == 0:
        print(f"Generated {step + 1}/{PREDICTION_LENGTH}")

token_match = torch.equal(official_codes.cpu(), generated)

print("Token exact match:", token_match)
print("Different tokens:", int(
    (official_codes.cpu() != generated).sum().item()
))

print("\n========== 5. OFFICIAL ECG DECODING ==========")

with torch.no_grad():
    official_ecg = codec.decode_codes(
        official_codes.long(),
        torch.tensor([2], dtype=torch.long),
    )

print("Official ECG shape:", tuple(official_ecg.shape))

print("\n========== 6. CORE ML ECG DECODING ==========")

decoder_input = generated.cpu().numpy().astype(np.int32)

decoder_result = decoder_coreml.predict({
    "codes": decoder_input,
})

coreml_ecg = np.asarray(
    decoder_result["ecg"],
    dtype=np.float32,
)

print("Core ML ECG shape:", coreml_ecg.shape)

print("\n========== 7. WAVEFORM COMPARISON ==========")

official_np = (
    official_ecg.detach().cpu().numpy().astype(np.float32)
)

official_flat = official_np.reshape(-1)
coreml_flat = coreml_ecg.reshape(-1)

print("Official samples:", official_flat.shape)
print("Core ML samples:", coreml_flat.shape)

if official_flat.shape != coreml_flat.shape:
    raise RuntimeError(
        "Waveform shape mismatch: "
        f"{official_flat.shape} vs {coreml_flat.shape}"
    )

diff = np.abs(official_flat - coreml_flat)

print("Max absolute error:", float(diff.max()))
print("Mean absolute error:", float(diff.mean()))
print("RMSE:", float(np.sqrt(np.mean(diff ** 2))))

print("Official range:", float(official_flat.min()),
      float(official_flat.max()))

print("Core ML range:", float(coreml_flat.min()),
      float(coreml_flat.max()))

print("\n========== FINAL RESULT ==========")

print("Token parity:", token_match)
print("Waveform finite:", bool(np.isfinite(coreml_flat).all()))

if token_match and np.isfinite(coreml_flat).all():
    print("SUCCESS: End-to-end inference completed.")
else:
    print("FAILED: Check token generation or waveform output.")

print("\nNOTE: Compare waveform errors to assess decoder parity.")
