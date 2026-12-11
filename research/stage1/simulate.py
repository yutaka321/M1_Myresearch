"""Direct-path, single-frequency pressure matching using simulated RIRs."""

import argparse
import json

import numpy as np
import pyroomacoustics as pra

SAMPLE_RATE = 4000
ROOM_DIM = (10, 8, 4)
SOUND_SPEED = 343.0
SPEAKER_RADIUS = 2.0
N_SPEAKERS = 10
MIC_RADIUS = 0.2
MICS_PER_ZONE = 8
BRIGHT_CENTER = (4.6, 4.5, 2.0)
DARK_CENTER = (5.4, 4.5, 2.0)
REGULARIZATION = 1e-3


def circle(center, radius, count):
    angles = 2 * np.pi * np.arange(count) / count
    return np.asarray(center) + radius * np.column_stack(
        (np.cos(angles), np.sin(angles), np.zeros(count))
    )


def evaluate(bright, dark, target, weights):
    bright_pressure = bright @ weights
    dark_pressure = dark @ weights
    bright_power = np.mean(np.abs(bright_pressure) ** 2)
    dark_power = np.mean(np.abs(dark_pressure) ** 2)
    return {
        "bright_power": float(bright_power),
        "dark_power": float(dark_power),
        "acoustic_contrast_db": float(10 * np.log10(bright_power / dark_power)),
        "bright_nmse": float(np.linalg.norm(bright_pressure - target) ** 2
                             / np.linalg.norm(target) ** 2),
        "peak_gain": float(np.max(np.abs(weights))),
    }


def simulate(frequency_hz):
    speakers = circle(np.asarray(ROOM_DIM) / 2, SPEAKER_RADIUS, N_SPEAKERS)
    microphones = np.vstack((
        circle(BRIGHT_CENTER, MIC_RADIUS, MICS_PER_ZONE),
        circle(DARK_CENTER, MIC_RADIUS, MICS_PER_ZONE),
    ))
    room = pra.ShoeBox(ROOM_DIM, fs=SAMPLE_RATE, max_order=0)
    room.c = SOUND_SPEED
    for speaker in speakers:
        room.add_source(speaker)
    room.add_microphone_array(microphones.T)
    room.compute_rir()

    omega = 2 * np.pi * frequency_hz / SAMPLE_RATE
    transfer = np.array([
        [rir @ np.exp(-1j * omega * np.arange(len(rir))) for rir in row]
        for row in room.rir
    ])
    if transfer.shape != (2 * MICS_PER_ZONE, N_SPEAKERS) or not np.isfinite(transfer).all():
        raise ValueError("Expected a finite transfer matrix with 16 rows and 10 columns")
    bright, dark = np.split(transfer, 2)
    reference = np.eye(N_SPEAKERS)[N_SPEAKERS // 2]
    target = bright @ reference
    desired = np.concatenate((target, np.zeros(MICS_PER_ZONE)))
    design = np.vstack((transfer, np.sqrt(REGULARIZATION) * np.eye(N_SPEAKERS)))
    rhs = np.concatenate((desired, np.zeros(N_SPEAKERS)))
    weights = np.linalg.lstsq(design, rhs, rcond=None)[0]

    baseline_cost = float(np.linalg.norm(design @ reference - rhs) ** 2)
    fitted_cost = float(np.linalg.norm(design @ weights - rhs) ** 2)
    if not np.isfinite(fitted_cost) or fitted_cost > baseline_cost * (1 + 1e-10):
        raise ValueError("The fitted regularized objective exceeds the reference objective")

    return {
        "result_type": "simulation",
        "parameters": {
            "room_m": ROOM_DIM,
            "sound_speed_m_per_s": room.c,
            "sample_rate_hz": SAMPLE_RATE,
            "frequency_hz": frequency_hz,
            "speaker_radius_m": SPEAKER_RADIUS,
            "speaker_count": N_SPEAKERS,
            "mic_radius_m": MIC_RADIUS,
            "mics_per_zone": MICS_PER_ZONE,
            "bright_center_m": BRIGHT_CENTER,
            "dark_center_m": DARK_CENTER,
            "image_source_order": 0,
            "regularization": REGULARIZATION,
            "reference_speaker_zero_based": N_SPEAKERS // 2,
            "seed": None,
        },
        "transfer_matrix_shape": transfer.shape,
        "reference": {**evaluate(bright, dark, target, reference), "objective": baseline_cost},
        "pressure_matching": {**evaluate(bright, dark, target, weights), "objective": fitted_cost},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frequency-hz", type=float, default=500.0)
    args = parser.parse_args()
    if not 0 < args.frequency_hz < SAMPLE_RATE / 2:
        parser.error(f"--frequency-hz must be between 0 and {SAMPLE_RATE / 2:g} Hz")
    print(json.dumps(simulate(args.frequency_hz), indent=2, allow_nan=False))
