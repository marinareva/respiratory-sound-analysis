"""Basic ICBHI file checks and a waveform/spectrogram visualization."""

# Run from the project root:
# docker compose run --rm app python -m respiratory_sound_analysis.inspect_dataset

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import spectrogram

DATA_DIR = Path("data/raw/icbhi")


# find all wav recording; return paths in a sorted list 
def find_recordings(data_dir: Path) -> list[Path]:
    return sorted(data_dir.rglob("*.wav"))


def inspect(data_dir: Path = DATA_DIR) -> None:
    if not data_dir.exists():
        print(f"Dataset directory not found: {data_dir.resolve()}")
        print("Download ICBHI and extract its files into data/raw/icbhi/.")
        sys.exit(1)

    recordings = find_recordings(data_dir)
    annotations = list(data_dir.rglob("*.txt"))

    print(f"Dataset directory : {data_dir.resolve()}")
    print(f"WAV recordings    : {len(recordings)}")
    print(f"TXT files         : {len(annotations)}")

    if not recordings:
        print("No WAV files found. Check the extraction path.")
        sys.exit(1)

    # extract filenames without extesnsion, check for wav files without corresponding txt file
    annotation_stems = {p.stem for p in annotations}
    missing = [p.name for p in recordings if p.stem not in annotation_stems]
    print(f"Missing annotation: {len(missing)}")
    if missing[:10]:
        print("Examples:", ", ".join(missing[:10]))

    # Display metadata for a sample recording (blank for first one, or choose a number).
    print("\nAvailable recordings:", len(recordings))
    print("Enter a recording number, or press Enter to select the first one.")

    while True:
        choice = input("Recording number: ").strip()
        if choice == "":
            sample_index = 0
            break
        if choice.isdigit():
            sample_index = int(choice) - 1
            if 0 <= sample_index < len(recordings):
                break
        print(f"Please enter a number between 1 and {len(recordings)}, or press Enter.")

    sample_path = recordings[sample_index]
    audio, sample_rate = sf.read(sample_path)
    duration = len(audio) / sample_rate
    print("\nExample recording")
    print(f"  File       : {sample_path.name}")
    print(f"  Sample rate: {sample_rate} Hz")
    print(f"  Duration   : {duration:.2f} s")
    print(f"  Shape      : {audio.shape}")

    # checks for stereo recording, convert to mono
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # setup spectrogram
    times = np.arange(len(audio)) / sample_rate
    frequencies, frame_times, power = spectrogram(
        audio, fs=sample_rate, nperseg=min(1024, len(audio)),
        noverlap=min(768, max(0, min(1024, len(audio)) - 1))
    )

    # visualize spectrogram
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), constrained_layout=True)
    axes[0].plot(times, audio, linewidth=0.5)
    axes[0].set(title=f"Waveform — {sample_path.name}",
                xlabel="Time (s)", ylabel="Amplitude")

    axes[1].pcolormesh(
        frame_times, frequencies, 10 * np.log10(power + 1e-12),
        shading="auto", cmap="magma"
    )
    axes[1].set(
        title="Power spectrogram",
        xlabel="Time (s)", ylabel="Frequency (Hz)"
    )
    axes[1].set_ylim(0, min(2000, sample_rate / 2))

    
    # Ask whether figure should be saved
    save_choice = input(
        "\nWould you like to save this visualization? (y/n): "
    ).strip().lower()

    if save_choice == "y":
        output_dir = Path("data/report/figures")
        output_dir.mkdir(parents=True, exist_ok=True)

        # Use the actual recording filename.
        output_path = output_dir / f"{sample_path.stem}.png"

        fig.savefig(output_path, dpi=160)
        print(f"\nSaved visualization: {output_path.resolve()}")

    elif save_choice == "n":
        print("\nVisualization was not saved.")

    else:
        print("\nInvalid choice. Visualization was not saved.")

    plt.show()



if __name__ == "__main__":
    inspect()
