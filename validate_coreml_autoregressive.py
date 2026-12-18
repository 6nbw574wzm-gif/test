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
COMPRESSION_FACTOR = 5
PREDICTION_LENGTH = 8
MAX_LENGTH = 208

print("========== LOADING CODEC ==========")

ckpt = torch.load(
    "cardiocodec/medium.pt",
    map_location=DEVICE,
    weights_only=False,
)

codec_config = CodecConfig(**ckpt["codec_config"])
codec = CardioCodec(codec_config)
codec.load_state_dict(ckpt["model_state_dict"])
codec.eval().to(DEVICE)

print("Codec loaded.")

print("\n========== LOADING CARDIOLM ==========")

model = load_frozen_lm(
    "finetuned/medium_ppg_to_ecg.pt",
    device=DEVICE,
)
model.eval()

assert model.config.num_codebooks == 1

print("CardioLM loaded.")

print("\n========== LOADING CORE ML ==========")

coreml_model = ct.models.MLModel(
    "CardioLM_Transformer.mlpackage",
    compute_units=ct.ComputeUnit.CPU_ONLY,
)

print("Core ML loaded.")

print("\n========== CREATING TEST PPG ==========")

waveform = torch.randn(
    1, 1, 500,
    dtype=torch.float32,
)

segments = [{
    "waveform": waveform[0],
    "modality": 0,
    "start_sample": 0,
}]

encoded_segments = encode_waveform_segments(
    segments=segments,
    codec=codec,
    device=DEVICE,
    num_codebooks=model.config.num_codebooks,
)

ppg_codes = encoded_segments[0]

print("PPG codes:", tuple(ppg_codes.shape))

print("\n========== BUILDING CONDITION LAYOUT ==========")

conditions = [[{
    "modality": 0,
    "codes": ppg_codes,
    "start_sample": 0,
}]]

condition_layout = build_condition_layout(
    conditions=conditions,
    reference_token_lengths=[100],
    compression_factor=COMPRESSION_FACTOR,
    num_codebooks=model.config.num_codebooks,
    num_modalities=model.config.num_modalities,
    device=DEVICE,
)

print("Condition length:", condition_layout["max_length"])

target_modalities = torch.tensor([2], dtype=torch.long)
task_ids = torch.tensor([0], dtype=torch.long)
target_start_sample = torch.tensor([500], dtype=torch.long)

print("\n========== OFFICIAL GENERATION ==========")

with torch.no_grad():
    official_codes = model.generate(
        condition_layout=condition_layout,
        target_modalities=target_modalities,
        task_ids=task_ids,
        target_start_sample=target_start_sample,
        prediction_length=PREDICTION_LENGTH,
        compression_factor=COMPRESSION_FACTOR,
        sample=False,
    )

print("Official:", official_codes.cpu().tolist())

print("\n========== CORE ML AUTOREGRESSIVE GENERATION ==========")

generated = torch.zeros(
    1,
    PREDICTION_LENGTH,
    model.config.num_codebooks,
    dtype=torch.long,
)

logit_errors = []
coreml_codes = []

with torch.no_grad():
    for step in range(PREDICTION_LENGTH):

        batch = {
            "target_codes": generated[:, :step + 1, :],
            "target_modality": target_modalities,
            "target_start_sample": target_start_sample,
            "task_id": task_ids,
            "loss_mask": torch.ones(
                1,
                step + 1,
                dtype=torch.bool,
            ),
        }

        global_inputs = model.build_teacher_forcing_inputs(
            batch=batch,
            condition_layout=condition_layout,
            compression_factor=COMPRESSION_FACTOR,
        )

        # PyTorch reference logits at the current target position
        target_hidden = model.forward_global(global_inputs)
        torch_logits = model.global_head(
            target_hidden[:, -1, :]
        ).cpu().numpy()

        # Actual sequence length for this generation step
        actual_length = global_inputs["tokens"].shape[1]

        if actual_length > MAX_LENGTH:
            raise RuntimeError(
                f"Sequence length {actual_length} exceeds {MAX_LENGTH}"
            )

        # Pad tokens to Core ML's fixed input length
        tokens = torch.zeros(
            1, MAX_LENGTH, 512,
            dtype=torch.float32,
        )
        tokens[:, :actual_length, :] = global_inputs["tokens"].cpu()

        position_ids = torch.zeros(
            1, MAX_LENGTH,
            dtype=torch.float32,
        )
        position_ids[:, :actual_length] = (
            global_inputs["position_ids"].cpu()
        )

        modality_ids = torch.zeros(
            1, MAX_LENGTH,
            dtype=torch.int32,
        )
        modality_ids[:, :actual_length] = (
            global_inputs["modality_ids"].cpu().to(torch.int32)
        )

        # Only real sequence positions are allowed to attend.
        allowed = torch.zeros(
            1, 1, MAX_LENGTH, MAX_LENGTH,
            dtype=torch.float32,
        )
        allowed[:, :, :actual_length, :actual_length] = (
            global_inputs["allowed"].cpu().float()
        )

        prediction = coreml_model.predict({
            "tokens": tokens.numpy().astype(np.float32),
            "allowed": allowed.numpy().astype(np.float32),
            "position_ids": position_ids.numpy().astype(np.float32),
            "modality_ids": modality_ids.numpy().astype(np.int32),
        })

        coreml_logits = prediction["logits"][
            0, actual_length - 1, :
        ]

        diff = np.abs(torch_logits[0] - coreml_logits)
        max_error = float(diff.max())
        mean_error = float(diff.mean())

        # Deterministic generation: argmax
        next_token = int(np.argmax(coreml_logits))

        generated[0, step, 0] = next_token
        coreml_codes.append(next_token)
        logit_errors.append(max_error)

        torch_token = int(np.argmax(torch_logits[0]))

        print(
            f"Step {step + 1}/{PREDICTION_LENGTH} | "
            f"Length={actual_length} | "
            f"PyTorch={torch_token} | "
            f"CoreML={next_token} | "
            f"MaxLogitError={max_error:.8g}"
        )

print("\n========== FINAL COMPARISON ==========")

official_list = official_codes.cpu().tolist()
coreml_list = generated.tolist()

print("Official:", official_list)
print("Core ML:", coreml_list)

exact_match = torch.equal(official_codes.cpu(), generated)

print("Exact token match:", exact_match)
print("Different tokens:", int(
    (official_codes.cpu() != generated).sum().item()
))

print("Maximum logit error:", max(logit_errors))
print("Mean step max logit error:", np.mean(logit_errors))

print("\n========== RESULT ==========")

if exact_match:
    print("SUCCESS: Core ML matches official PyTorch generation.")
else:
    print("FAILED: Core ML generation differs from official output.")
    print("Inspect the first step where PyTorch and Core ML tokens differ.")

print("\nVALIDATION FINISHED.")
