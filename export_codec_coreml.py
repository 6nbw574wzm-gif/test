import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct

from omnicardio.cardiocodec.config import CodecConfig
from omnicardio.cardiocodec.model import CardioCodec


DEVICE = "cpu"
OUT_DIR = "coreml_export"
os.makedirs(OUT_DIR, exist_ok=True)

torch.manual_seed(42)


# --------------------------------------------------
# Load official codec checkpoint
# --------------------------------------------------

ckpt = torch.load(
    "cardiocodec/medium.pt",
    map_location=DEVICE,
    weights_only=False,
)

config = CodecConfig(**ckpt["codec_config"])

codec = CardioCodec(config)
codec.load_state_dict(ckpt["model_state_dict"])
codec.eval().cpu()


# --------------------------------------------------
# PPG Encoder + Compressor + PreQuant
# Output: [B, 8, 100]
# --------------------------------------------------

class PPGEncoderLatent(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoders[0]
        self.compress = model.compress
        self.pre_quant = model.pre_quant

    def forward(self, waveform):
        x = self.encoder(waveform)
        x = self.compress(x)
        x = self.pre_quant(x)
        return x


# --------------------------------------------------
# ECG Decoder
# Input: q0 codes [B, 100, 1]
# Output: [B, 500]
# --------------------------------------------------

class ECGDecoder(nn.Module):
    def __init__(self, model):
        super().__init__()

        # Exact first RVQ codebook embedding table
        embedding = (
            model.quantizer.rvq.layers[0]
            ._codebook.embed[0]
            .detach()
            .clone()
        )

        self.codebook = nn.Embedding.from_pretrained(
            embedding,
            freeze=True,
        )

        self.post_quant = model.post_quant
        self.expand = model.expand
        self.decoder = model.decoders[2]

    def forward(self, codes):
        codes = codes.long().squeeze(-1)

        vectors = F.embedding(codes, self.codebook.weight)
        vectors = vectors.transpose(1, 2)

        x = self.post_quant(vectors)
        x = self.expand(x)
        x = self.decoder(x)

        return x


encoder = PPGEncoderLatent(codec).eval()
decoder = ECGDecoder(codec).eval()


# --------------------------------------------------
# Reference inputs
# --------------------------------------------------

waveform = torch.randn(1, 1, 500, dtype=torch.float32)
codes = torch.randint(0, 64, (1, 100, 1), dtype=torch.int32)

with torch.no_grad():
    torch_latent = encoder(waveform)
    torch_ecg = decoder(codes)

    official_ecg = codec.decode_codes(
        codes.long(),
        torch.tensor([2], dtype=torch.long),
    )

print("PPG latent:", tuple(torch_latent.shape))
print("Decoder output:", tuple(torch_ecg.shape))
print("Official decoder output:", tuple(official_ecg.shape))

decoder_error = (torch_ecg - official_ecg).abs().max().item()
print("Decoder vs official max error:", decoder_error)

assert torch_latent.shape == (1, 8, 100)
assert torch_ecg.shape == (1, 500)
assert decoder_error < 1e-5, "Decoder wrapper does not match official decoder!"


# --------------------------------------------------
# Convert PPG encoder
# --------------------------------------------------

print("\nConverting PPG Encoder...")

traced_encoder = torch.jit.trace(
    encoder,
    waveform,
    check_trace=True,
)

ml_encoder = ct.convert(
    traced_encoder,
    source="pytorch",
    inputs=[
        ct.TensorType(
            name="waveform",
            shape=(1, 1, 500),
            dtype=np.float32,
        )
    ],
    outputs=[
        ct.TensorType(name="latent")
    ],
    convert_to="mlprogram",
    minimum_deployment_target=ct.target.iOS17,
    compute_precision=ct.precision.FLOAT32,
)

encoder_path = os.path.join(
    OUT_DIR, "PPGEncoderLatent.mlpackage"
)
ml_encoder.save(encoder_path)


# --------------------------------------------------
# Convert ECG decoder
# --------------------------------------------------

print("\nConverting ECG Decoder...")

traced_decoder = torch.jit.trace(
    decoder,
    codes,
    check_trace=True,
)

ml_decoder = ct.convert(
    traced_decoder,
    source="pytorch",
    inputs=[
        ct.TensorType(
            name="codes",
            shape=(1, 100, 1),
            dtype=np.int32,
        )
    ],
    outputs=[
        ct.TensorType(name="ecg")
    ],
    convert_to="mlprogram",
    minimum_deployment_target=ct.target.iOS17,
    compute_precision=ct.precision.FLOAT32,
)

decoder_path = os.path.join(
    OUT_DIR, "ECGDecoder.mlpackage"
)
ml_decoder.save(decoder_path)


# --------------------------------------------------
# Core ML numerical validation
# --------------------------------------------------

print("\nValidating PPG Encoder...")

coreml_latent = ml_encoder.predict({
    "waveform": waveform.numpy()
})

latent_result = next(iter(coreml_latent.values()))

latent_error = np.abs(
    torch_latent.numpy() - latent_result
)

print("Latent max abs error:", latent_error.max())
print("Latent mean abs error:", latent_error.mean())


print("\nValidating ECG Decoder...")

coreml_ecg = ml_decoder.predict({
    "codes": codes.numpy()
})

ecg_result = next(iter(coreml_ecg.values()))

ecg_error = np.abs(
    torch_ecg.numpy() - ecg_result
)

print("ECG max abs error:", ecg_error.max())
print("ECG mean abs error:", ecg_error.mean())


print("\nExport complete.")
print("Encoder:", encoder_path)
print("Decoder:", decoder_path)
