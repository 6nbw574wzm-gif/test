import torch
import numpy as np
import coremltools as ct

from cardiolm_export_wrapper import CardioLMExportWrapper
from omnicardio.cardiolm.inference import load_frozen_lm

torch.manual_seed(42)
np.random.seed(42)

print("Loading PyTorch model...")

model = load_frozen_lm(
    "finetuned/medium_ppg_to_ecg.pt",
    device="cpu"
)

wrapper = CardioLMExportWrapper(model).eval()

B, L = 1, 32

tokens = torch.randn(B, L, 512)

allowed = torch.ones(
    B, 1, L, L,
    dtype=torch.bool
).tril()

allowed[:, :, :20, :20] = True

position_ids = torch.arange(
    L, dtype=torch.float32
).unsqueeze(0)

modality_ids = torch.zeros(
    B, L, dtype=torch.long
)

print("Running PyTorch reference...")

with torch.no_grad():
    torch_output = wrapper(
        tokens,
        allowed,
        position_ids,
        modality_ids
    ).numpy()

print("Loading Core ML model...")

coreml_model = ct.models.MLModel(
    "CardioLM_Transformer.mlpackage",
    compute_units=ct.ComputeUnit.CPU_ONLY
)

print("Running Core ML prediction...")

prediction = coreml_model.predict({
    "tokens": tokens.numpy().astype(np.float32),
    "allowed": allowed.numpy().astype(np.float32),
    "position_ids": position_ids.numpy().astype(np.float32),
    "modality_ids": modality_ids.numpy().astype(np.int32)
})

print("Output keys:", prediction.keys())

coreml_output = prediction["logits"]

diff = np.abs(torch_output - coreml_output)

print("\n========== VALIDATION ==========")
print("PyTorch shape:", torch_output.shape)
print("Core ML shape:", coreml_output.shape)
print("Max absolute error:", diff.max())
print("Mean absolute error:", diff.mean())
print("RMSE:", np.sqrt(np.mean(diff ** 2)))

print("\n========== RESULT ==========")

if diff.max() < 1e-4:
    print("EXCELLENT: Numerical parity achieved.")
elif diff.max() < 1e-3:
    print("GOOD: Small numerical differences.")
elif diff.max() < 1e-2:
    print("WARNING: Noticeable numerical differences.")
else:
    print("FAILED: Significant numerical mismatch.")
