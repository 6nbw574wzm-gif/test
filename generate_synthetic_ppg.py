import numpy as np

fs = 125
duration = 4.0
n = int(fs * duration)
t = np.arange(n, dtype=np.float32) / fs

rng = np.random.default_rng(20261218)
ppg = np.zeros(n, dtype=np.float32)

# Slightly varying beat intervals, approximately 70–74 BPM.
beat_times = []
beat_time = -0.18
beat_index = 0
while beat_time < duration + 0.5:
    beat_times.append(beat_time)
    beat_time += 60.0 / (72.0 + 2.0 * np.sin(beat_index * 0.8))
    beat_index += 1

# Loop over samples and beats to construct a pulse-like waveform.
for i in range(n):
    ti = float(t[i])
    value = 0.0

    for bt in beat_times:
        phase = ti - bt
        if phase < 0.0:
            continue

        # Systolic upstroke and decay.
        if phase < 0.16:
            x = phase / 0.16
            main = (x ** 2.2) * np.exp(2.2 * (1.0 - x))
        elif phase < 0.95:
            main = np.exp(-(phase - 0.16) / 0.31)
        else:
            main = 0.0

        # Small reflected-wave component.
        reflected_phase = phase - 0.27
        if 0.0 <= reflected_phase < 0.55:
            reflected = 0.16 * np.exp(-reflected_phase / 0.19) * (
                1.0 - np.exp(-reflected_phase / 0.035)
            )
        else:
            reflected = 0.0

        value += main + reflected

    baseline = 0.035 * np.sin(2.0 * np.pi * 0.22 * ti)
    noise = float(rng.normal(0.0, 0.008))
    ppg[i] = value + baseline + noise

# Map this synthetic fixture to [-1, 1].
ppg -= ppg.min()
ppg = (2.0 * ppg / ppg.max()) - 1.0
ppg = ppg.astype(np.float32)

np.save("ppg_500.npy", ppg)
print("Saved ppg_500.npy")
print("shape:", ppg.shape, "dtype:", ppg.dtype)
print("range:", float(ppg.min()), float(ppg.max()))
