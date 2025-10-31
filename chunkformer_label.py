import json
from pathlib import Path

from chunkformer import ChunkFormerModel


def main() -> None:
    data_dir = Path(__file__).resolve().parent / "data"
    audio_paths = sorted(
        data_dir.glob("*.mp3"),
        key=lambda path: int(path.stem),
    )

    if not audio_paths:
        raise FileNotFoundError(f"No MP3 files found in {data_dir}")

    model = ChunkFormerModel.from_pretrained("khanhld/chunkformer-ctc-large-vie")

    for audio_path in audio_paths:
        transcription = model.endless_decode(
            audio_path=str(audio_path),
            chunk_size=64,
            left_context_size=128,
            right_context_size=128,
            return_timestamps=True,
        )
        output_path = audio_path.with_suffix(".json")
        output_path.write_text(
            json.dumps(transcription, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Saved transcript to {output_path.name}")


if __name__ == "__main__":
    main()
