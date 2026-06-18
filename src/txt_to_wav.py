import argparse
from pathlib import Path

import soundfile as sf
import torch
from kokoro import KModel, KPipeline

REPO_ID = "hexgrad/Kokoro-82M"
SAMPLE_RATE = 24000

VOICES = {
    "Heart": "af_heart",
    "Bella": "af_bella",
    "Nicole": "af_nicole",
    "Aoede": "af_aoede",
    "Kore": "af_kore",
    "Sarah": "af_sarah",
    "Nova": "af_nova",
    "Sky": "af_sky",
    "Alloy": "af_alloy",
    "Jessica": "af_jessica",
    "River": "af_river",
    "Michael": "am_michael",
    "Fenrir": "am_fenrir",
    "Puck": "am_puck",
    "Echo": "am_echo",
    "Eric": "am_eric",
    "Liam": "am_liam",
    "Onyx": "am_onyx",
    "Santa": "am_santa",
    "Adam": "am_adam",
    "Emma": "bf_emma",
    "Isabella": "bf_isabella",
    "Alice": "bf_alice",
    "Lily": "bf_lily",
    "George": "bm_george",
    "Fable": "bm_fable",
    "Lewis": "bm_lewis",
    "Daniel": "bm_daniel",
}


def available_devices() -> list[str]:
    # CPU always works; CUDA is included only if this Torch build can use it.
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def pick_device(requested: str) -> str:
    devices = available_devices()
    if requested == "auto":
        # Prefer the fastest common backends, then fall back to CPU.
        for device in ("cuda", "cpu"):
            if device in devices:
                return device
    if requested not in devices:
        raise SystemExit(
            f"Device '{requested}' is not available. Available devices: {', '.join(devices)}"
        )
    return requested


def language_for_voice(voice: str) -> str:
    # Kokoro voice ids start with their language family: a=American, b=British.
    first_voice = voice.split(",", 1)[0].strip()
    if not first_voice:
        raise SystemExit("Voice cannot be empty.")
    return first_voice[0]


def load_text_lines(args: argparse.Namespace) -> list[str]:
    # Stop before loading the model if the input text is missing.
    if not args.input:
        raise SystemExit("Provide a text file with --input.")
    text_path = Path(args.input)
    if not text_path.is_file():
        raise SystemExit(f"Text file not found: {text_path}")
    return [
        line.strip()
        for line in text_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def list_voices() -> None:
    for name, voice in VOICES.items():
        print(f"{voice:12} {name}")
    print()
    print("You can blend voices with commas, for example: af_heart,af_bella")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert text to speech with Kokoro.")
    parser.add_argument("--input", help="UTF-8 text file to convert.")
    parser.add_argument(
        "--voice",
        default="af_heart",
        help="Voice id, or comma-separated voices to blend. Default: af_heart.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speech speed multiplier. Default: 1.0.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Local device to use. Default: auto.",
    )
    parser.add_argument(
        "--output",
        help="Output WAV path. Defaults to the input filename with .wav extension.",
    )
    parser.add_argument(
        "--line-pause",
        type=float,
        default=1.0,
        help="Seconds of silence to insert between vocabulary lines. Default: 1.0.",
    )
    parser.add_argument(
        "--list-voices",
        action="store_true",
        help="Print available voice ids and exit.",
    )
    return parser


def write_audio(path: Path, audio: torch.Tensor) -> None:
    # Kokoro returns 24 kHz mono audio tensors.
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio.detach().cpu().numpy(), SAMPLE_RATE)


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.list_voices:
        list_voices()
        return

    lines = load_text_lines(args)
    if not lines:
        raise SystemExit("No text to convert.")
    if args.line_pause < 0:
        raise SystemExit("--line-pause must be zero or greater.")

    device = pick_device(args.device)
    voice = args.voice.strip()
    lang_code = language_for_voice(voice)
    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.with_suffix(".wav")

    print(f"Loading Kokoro model on {device}...")
    model = KModel(repo_id=REPO_ID).to(device).eval()
    # model=False makes the pipeline only split text and produce phonemes.
    # The shared KModel below generates audio for every chunk.
    pipeline = KPipeline(lang_code=lang_code, repo_id=REPO_ID, model=False)

    # Force a stable pronunciation for the model name when it appears in text.
    if lang_code == "a":
        pipeline.g2p.lexicon.golds["kokoro"] = "kˈOkəɹO"
    elif lang_code == "b":
        pipeline.g2p.lexicon.golds["kokoro"] = "kˈQkəɹQ"

    voice_pack = pipeline.load_voice(voice)
    audio_chunks: list[torch.Tensor] = []

    print(f"Generating with voice={voice}, speed={args.speed}...")
    pause_samples = int(SAMPLE_RATE * args.line_pause)
    with torch.no_grad():
        for line_index, line in enumerate(lines, start=1):
            # Generate each vocabulary line independently so the input line is the output chunk boundary.
            line_parts = []
            for _, phonemes, _ in pipeline(line, voice, args.speed):
                ref_s = voice_pack[len(phonemes) - 1]
                line_parts.append(model(phonemes, ref_s, args.speed))

            if not line_parts:
                continue

            line_audio = torch.cat(line_parts) if len(line_parts) > 1 else line_parts[0]
            audio_chunks.append(line_audio)

            if pause_samples and line_index < len(lines):
                audio_chunks.append(
                    torch.zeros(
                        pause_samples,
                        dtype=line_audio.dtype,
                        device=line_audio.device,
                    )
                )

            print(f"Generated chunk {line_index}/{len(lines)}")

    if not audio_chunks:
        raise SystemExit("No audio was generated.")

    # Join all generated chunks into one final WAV.
    full_audio = torch.cat(audio_chunks)
    write_audio(output_path, full_audio)
    print(f"Wrote {output_path}")

if __name__ == "__main__":
    main()
