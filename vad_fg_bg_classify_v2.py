"""
V2 pipeline for foreground/background speech classification using an external VAD.

Workflow:
1. Run Silero VAD on every chunk and keep only speech-positive frames.
2. Compute energy/spectral features over speech chunks and score them for FG/BG.
3. Merge consecutive speech chunks into longer segments for downstream ASR review.

Outputs:
- Chunk-level TSV with per-frame diagnostics and FG/BG labels.
- Segment-level TSV aggregating contiguous speech, optionally exporting WAV snippets.
"""

import argparse
import csv
import glob
import os
from dataclasses import dataclass
from typing import List, Optional

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import welch
try:
    import torch
except ImportError as exc:  # pragma: no cover - torch is required when running script
    torch = None
    _torch_import_error = exc
else:
    _torch_import_error = None


@dataclass
class ChunkRecord:
    file: str
    chunk_idx: int
    start_sample: int
    frame_len: int
    start_ms: float
    vad_prob: float
    is_speech: bool
    log_energy: Optional[float] = None
    rms_energy: Optional[float] = None
    spectral_flatness: Optional[float] = None
    score: Optional[float] = None
    is_fg: Optional[bool] = None


@dataclass
class SpeechSegment:
    file: str
    segment_id: int
    label: str
    start_sample: int
    end_sample: int
    avg_vad_prob: float
    avg_score: float
    avg_log_energy: float
    avg_sfm: float
    chunk_count: int

    @property
    def start_s(self) -> float:
        return self.start_sample_sec

    @property
    def end_s(self) -> float:
        return self.end_sample_sec

    @property
    def start_sample_sec(self) -> float:
        return self.start_sample / self.sample_rate

    @property
    def end_sample_sec(self) -> float:
        return self.end_sample / self.sample_rate

    @property
    def duration_s(self) -> float:
        return (self.end_sample - self.start_sample) / self.sample_rate

    def attach_sample_rate(self, sample_rate: int):
        self.sample_rate = sample_rate
        return self


class SileroVAD:
    def __init__(self, model_path: str, sample_rate: int, device: str = "cpu"):
        if torch is None:
            raise RuntimeError(
                "PyTorch is required for VAD inference but is not available. "
                "Install torch or adjust your environment."
            ) from _torch_import_error
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Cannot find VAD model at {model_path}")
        self.sample_rate = sample_rate
        self.device = torch.device(device)
        self.model = torch.jit.load(model_path, map_location=self.device)
        self.model.eval()
        self.reset_state()

    def reset_state(self):
        self._state = torch.zeros((2, 1, 128), dtype=torch.float32, device=self.device)

    def __call__(self, frame: np.ndarray) -> float:
        if frame.ndim > 1:
            frame = frame.mean(axis=1)
        tensor = torch.from_numpy(frame.astype(np.float32)).to(self.device)
        if tensor.dim() == 1:
            tensor = tensor.unsqueeze(0)
        with torch.no_grad():
            vad_prob, self._state = self.model(tensor, self.sample_rate, self._state)
        return float(vad_prob.squeeze().cpu())


def load_audio_any(path: str, target_sr: int) -> tuple[np.ndarray, int]:
    try:
        y, sr_in = sf.read(path, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr_in != target_sr:
            y = librosa.resample(y, orig_sr=sr_in, target_sr=target_sr)
        return y.astype(np.float32), target_sr
    except Exception:
        y, sr_in = librosa.load(path, sr=target_sr, mono=True)
        return y.astype(np.float32), sr_in


def spectral_flatness(frame: np.ndarray, sr: int) -> float:
    nper = min(256, len(frame))
    _, Pxx = welch(frame, fs=sr, nperseg=nper)
    Pxx = np.maximum(Pxx, 1e-12)
    geo = np.exp(np.mean(np.log(Pxx)))
    arith = np.mean(Pxx)
    return float(geo / (arith + 1e-12))


def log_energy(frame: np.ndarray) -> float:
    rms = np.sqrt(np.mean(frame.astype(np.float32) ** 2) + 1e-12)
    return float(np.log(rms + 1e-12))


def rms_energy(frame: np.ndarray) -> float:
    return float(np.sqrt(np.mean(frame.astype(np.float32) ** 2) + 1e-12))


def classify_chunks(
    chunks: List[ChunkRecord],
    fg_energy_quantile: float,
    fg_sfm_quantile: float,
    energy_weight: float,
    score_threshold: float,
) -> None:
    speech_chunks = [c for c in chunks if c.is_speech and c.log_energy is not None]
    if not speech_chunks:
        return
    energy_values = np.array([c.log_energy for c in speech_chunks])
    sfm_values = np.array([c.spectral_flatness for c in speech_chunks])
    energy_quantile = float(np.quantile(energy_values, fg_energy_quantile))
    sfm_quantile = float(np.quantile(sfm_values, fg_sfm_quantile))

    energy_min = float(np.min(energy_values))
    energy_max = float(np.max(energy_values))
    sfm_min = float(np.min(sfm_values))
    sfm_max = float(np.max(sfm_values))

    denom_energy = max(energy_max - energy_min, 1e-6)
    denom_sfm = max(sfm_max - sfm_min, 1e-6)
    sfm_weight = 1.0 - energy_weight

    for chunk in speech_chunks:
        norm_energy = (chunk.log_energy - energy_min) / denom_energy
        inv_sfm = (sfm_max - chunk.spectral_flatness) / denom_sfm
        chunk.score = energy_weight * norm_energy + sfm_weight * inv_sfm
        chunk.is_fg = (
            chunk.score >= score_threshold
            and chunk.log_energy >= energy_quantile
            and chunk.spectral_flatness <= sfm_quantile
        )


def build_segments(
    chunks: List[ChunkRecord],
    sample_rate: int,
    min_duration: float,
) -> List[SpeechSegment]:
    segments: List[SpeechSegment] = []
    current = None
    for chunk in chunks:
        if not chunk.is_speech:
            if current is not None:
                segments.append(current)
                current = None
            continue
        label = "fg" if chunk.is_fg else "bg"
        if current is None:
            current = SpeechSegment(
                file=chunk.file,
                segment_id=len(segments),
                label=label,
                start_sample=chunk.start_sample,
                end_sample=chunk.start_sample + chunk.frame_len,
                avg_vad_prob=chunk.vad_prob,
                avg_score=chunk.score or 0.0,
                avg_log_energy=chunk.log_energy or 0.0,
                avg_sfm=chunk.spectral_flatness or 0.0,
                chunk_count=1,
            )
            continue
        same_file = current.file == chunk.file
        same_label = current.label == label
        contiguous = chunk.start_sample == current.end_sample
        if same_file and same_label and contiguous:
            total_chunks = current.chunk_count + 1
            current.avg_vad_prob = (
                current.avg_vad_prob * current.chunk_count + chunk.vad_prob
            ) / total_chunks
            current.avg_score = (
                current.avg_score * current.chunk_count + (chunk.score or 0.0)
            ) / total_chunks
            current.avg_log_energy = (
                current.avg_log_energy * current.chunk_count + (chunk.log_energy or 0.0)
            ) / total_chunks
            current.avg_sfm = (
                current.avg_sfm * current.chunk_count + (chunk.spectral_flatness or 0.0)
            ) / total_chunks
            current.chunk_count = total_chunks
            current.end_sample = chunk.start_sample + chunk.frame_len
        else:
            segments.append(current)
            current = SpeechSegment(
                file=chunk.file,
                segment_id=len(segments),
                label=label,
                start_sample=chunk.start_sample,
                end_sample=chunk.start_sample + chunk.frame_len,
                avg_vad_prob=chunk.vad_prob,
                avg_score=chunk.score or 0.0,
                avg_log_energy=chunk.log_energy or 0.0,
                avg_sfm=chunk.spectral_flatness or 0.0,
                chunk_count=1,
            )
    if current is not None:
        segments.append(current)
    filtered = []
    min_samples = int(min_duration * sample_rate)
    for seg in segments:
        if (seg.end_sample - seg.start_sample) >= min_samples:
            filtered.append(seg.attach_sample_rate(sample_rate))
    for idx, seg in enumerate(filtered):
        seg.segment_id = idx
    return filtered


def process_file(
    wav_path: str,
    vad: SileroVAD,
    sr: int,
    chunk: int,
    speech_threshold: float,
    fg_energy_quantile: float,
    fg_sfm_quantile: float,
    energy_weight: float,
    score_threshold: float,
    min_segment_duration: float,
    debug: bool = False,
) -> tuple[List[ChunkRecord], List[SpeechSegment], np.ndarray]:
    if debug:
        print(f"[Process] Loading {wav_path}")
    y, _ = load_audio_any(wav_path, target_sr=sr)
    vad.reset_state()
    chunks: List[ChunkRecord] = []
    n = len(y)
    for start in range(0, n, chunk):
        frame_orig = y[start : start + chunk]
        frame_len = len(frame_orig)
        frame = frame_orig
        if frame_len < chunk:
            frame = np.pad(frame, (0, chunk - frame_len))
        vad_prob = vad(frame)
        is_speech = vad_prob >= speech_threshold
        record = ChunkRecord(
            file=os.path.basename(wav_path),
            chunk_idx=start // chunk,
            start_sample=start,
            frame_len=frame_len,
            start_ms=1000.0 * start / sr,
            vad_prob=vad_prob,
            is_speech=is_speech,
        )
        if is_speech:
            record.log_energy = log_energy(frame_orig)
            record.rms_energy = rms_energy(frame_orig)
            record.spectral_flatness = spectral_flatness(frame_orig, sr)
        chunks.append(record)
    classify_chunks(
        chunks,
        fg_energy_quantile=fg_energy_quantile,
        fg_sfm_quantile=fg_sfm_quantile,
        energy_weight=energy_weight,
        score_threshold=score_threshold,
    )
    segments = build_segments(
        chunks,
        sample_rate=sr,
        min_duration=min_segment_duration,
    )
    return chunks, segments, y


def export_segment_audio(
    segments: List[SpeechSegment],
    audio: np.ndarray,
    sample_rate: int,
    output_dir: str,
    file_basename: str,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    for idx, seg in enumerate(segments, start=1):
        if seg.file != file_basename:
            continue
        start = seg.start_sample
        end = seg.end_sample
        out_path = os.path.join(
            output_dir,
            f"{os.path.splitext(file_basename)[0]}_seg{idx:03d}_{seg.label}.wav",
        )
        sf.write(out_path, audio[start:end], sample_rate)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True, help="Directory containing audio files")
    ap.add_argument("--out_tsv", default="out/fg_bg_classify_v2.tsv")
    ap.add_argument("--segments_tsv", default="out/fg_bg_segments.tsv")
    ap.add_argument("--segments_audio_dir", default=None)
    ap.add_argument("--vad_model", default="models/silero_vad.jit")
    ap.add_argument("--vad_device", default="cpu")
    ap.add_argument("--speech_threshold", type=float, default=0.5)
    ap.add_argument("--fg_energy_quantile", type=float, default=0.75)
    ap.add_argument("--fg_sfm_quantile", type=float, default=0.35)
    ap.add_argument("--energy_weight", type=float, default=0.7)
    ap.add_argument("--score_threshold", type=float, default=0.55)
    ap.add_argument("--min_segment_duration", type=float, default=0.8)
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    if args.debug:
        print("=== VAD FG/BG Classify v2 ===")
        print(f"[Main] Input dir: {args.in_dir}")
        print(f"[Main] Output chunk TSV: {args.out_tsv}")
        print(f"[Main] Output segment TSV: {args.segments_tsv}")
        if args.segments_audio_dir:
            print(f"[Main] Segment audio dir: {args.segments_audio_dir}")

    vad = SileroVAD(args.vad_model, sample_rate=args.sr, device=args.vad_device)

    os.makedirs(os.path.dirname(args.out_tsv) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.segments_tsv) or ".", exist_ok=True)

    audio_patterns = ("*.wav", "*.mp3", "*.flac", "*.ogg", "*.m4a", "*.aac")
    wavs: List[str] = []
    for pattern in audio_patterns:
        wavs.extend(glob.glob(os.path.join(args.in_dir, pattern)))
    wavs = sorted(wavs)
    if not wavs:
        raise RuntimeError("No audio files found in input directory")

    all_segments: List[SpeechSegment] = []

    with open(args.out_tsv, "w", newline="", encoding="utf-8") as f_chunk:
        chunk_writer = csv.writer(f_chunk, delimiter="\t")
        chunk_writer.writerow(
            [
                "file",
                "chunk_idx",
                "t_ms",
                "vad_prob",
                "is_speech",
                "log_energy",
                "rms_energy",
                "spectral_flatness",
                "score",
                "label",
            ]
        )
        for wav_path in wavs:
            chunks, segments, audio = process_file(
                wav_path=wav_path,
                vad=vad,
                sr=args.sr,
                chunk=args.chunk,
                speech_threshold=args.speech_threshold,
                fg_energy_quantile=args.fg_energy_quantile,
                fg_sfm_quantile=args.fg_sfm_quantile,
                energy_weight=args.energy_weight,
                score_threshold=args.score_threshold,
                min_segment_duration=args.min_segment_duration,
                debug=args.debug,
            )
            basename = os.path.basename(wav_path)
            for chunk in chunks:
                label = "fg" if chunk.is_fg else ("bg" if chunk.is_speech else "none")
                chunk_writer.writerow(
                    [
                        chunk.file,
                        chunk.chunk_idx,
                        f"{chunk.start_ms:.1f}",
                        f"{chunk.vad_prob:.3f}",
                        int(chunk.is_speech),
                        (
                            f"{chunk.log_energy:.6f}"
                            if chunk.log_energy is not None
                            else ""
                        ),
                        (
                            f"{chunk.rms_energy:.6f}"
                            if chunk.rms_energy is not None
                            else ""
                        ),
                        (
                            f"{chunk.spectral_flatness:.3f}"
                            if chunk.spectral_flatness is not None
                            else ""
                        ),
                        f"{(chunk.score or 0.0):.3f}" if chunk.score is not None else "",
                        label,
                    ]
                )
            for seg in segments:
                seg.attach_sample_rate(args.sr)
            all_segments.extend(segments)
            if args.segments_audio_dir:
                export_segment_audio(
                    segments=segments,
                    audio=audio,
                    sample_rate=args.sr,
                    output_dir=args.segments_audio_dir,
                    file_basename=basename,
                )

    with open(args.segments_tsv, "w", newline="", encoding="utf-8") as f_seg:
        seg_writer = csv.writer(f_seg, delimiter="\t")
        seg_writer.writerow(
            [
                "file",
                "segment_id",
                "label",
                "start_s",
                "end_s",
                "duration_s",
                "avg_vad_prob",
                "avg_score",
                "avg_log_energy",
                "avg_sfm",
                "chunk_count",
            ]
        )
        for seg in all_segments:
            seg_writer.writerow(
                [
                    seg.file,
                    seg.segment_id,
                    seg.label,
                    f"{seg.start_sample / args.sr:.3f}",
                    f"{seg.end_sample / args.sr:.3f}",
                    f"{(seg.end_sample - seg.start_sample) / args.sr:.3f}",
                    f"{seg.avg_vad_prob:.3f}",
                    f"{seg.avg_score:.3f}",
                    f"{seg.avg_log_energy:.6f}",
                    f"{seg.avg_sfm:.3f}",
                    seg.chunk_count,
                ]
            )

    print(f"✓ Chunk-level TSV saved to {args.out_tsv}")
    print(f"✓ Segment-level TSV saved to {args.segments_tsv}")
    if args.segments_audio_dir:
        print(f"✓ Segment audio snippets saved to {args.segments_audio_dir}")


if __name__ == "__main__":
    main()
