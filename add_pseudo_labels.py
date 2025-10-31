import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def parse_timestamp(timestamp: str) -> float:
    """Convert HH:MM:SS:MS timestamp (string) to milliseconds."""
    parts = timestamp.split(":")
    if len(parts) != 4:
        raise ValueError(f"Unsupported timestamp format: {timestamp!r}")
    hours, minutes, seconds, millis = map(int, parts)
    total_ms = (((hours * 60) + minutes) * 60 + seconds) * 1000 + millis
    return float(total_ms)


def merge_intervals(intervals: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Merge overlapping intervals to simplify lookup."""
    if not intervals:
        return []
    sorted_intervals = sorted(intervals, key=lambda item: item[0])
    merged: List[Tuple[float, float]] = []
    cur_start, cur_end = sorted_intervals[0]
    for start, end in sorted_intervals[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    merged.append((cur_start, cur_end))
    return merged


def load_speech_intervals(transcripts_dir: Path) -> Dict[str, List[Tuple[float, float]]]:
    """Build a mapping from audio filename to merged speech intervals."""
    intervals_by_file: Dict[str, List[Tuple[float, float]]] = {}
    for json_path in sorted(transcripts_dir.glob("*.json")):
        with json_path.open("r", encoding="utf-8") as f:
            segments = json.load(f)
        intervals: List[Tuple[float, float]] = []
        for segment in segments:
            text = segment.get("decode", "").strip()
            if not text:
                continue
            start = parse_timestamp(segment["start"])
            end = parse_timestamp(segment["end"])
            if end > start:
                intervals.append((start, end))
        if intervals:
            audio_name = f"{json_path.stem}.mp3"
            intervals_by_file[audio_name] = merge_intervals(intervals)
    return intervals_by_file


def guess_chunk_duration(rows: Sequence[dict]) -> float:
    """Infer chunk duration from the CSV t_ms column."""
    t_by_file: Dict[str, List[float]] = defaultdict(list)
    for row in rows:
        try:
            t_ms = float(row["t_ms"])
        except (ValueError, TypeError):
            continue
        t_by_file[row["file"]].append(t_ms)

    deltas: List[float] = []
    for times in t_by_file.values():
        times.sort()
        for prev, curr in zip(times, times[1:]):
            diff = curr - prev
            if diff > 0:
                deltas.append(diff)
    if not deltas:
        return 32.0
    return min(deltas)


def overlaps(intervals: Sequence[Tuple[float, float]], start: float, end: float) -> bool:
    """Return True if [start, end) intersects any interval."""
    for iv_start, iv_end in intervals:
        if end > iv_start and start < iv_end:
            return True
    return False


def main() -> None:
    root = Path(__file__).resolve().parent
    transcripts_dir = root / "transcripts"
    csv_path = root / "out" / "fg_bg_abtest.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    speech_intervals = load_speech_intervals(transcripts_dir)

    with csv_path.open("r", encoding="utf-8", newline="") as f_in:
        reader = csv.DictReader(f_in, delimiter="\t")
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    if "pseudo_label" not in fieldnames:
        fieldnames.append("pseudo_label")

    chunk_duration_ms = guess_chunk_duration(rows)

    for row in rows:
        filename = row["file"]
        intervals = speech_intervals.get(filename, [])
        try:
            start_ms = float(row["t_ms"])
        except (ValueError, TypeError):
            pseudo = "0"
        else:
            end_ms = start_ms + chunk_duration_ms
            pseudo = "1" if overlaps(intervals, start_ms, end_ms) else "0"
        row["pseudo_label"] = pseudo

    with csv_path.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Pseudo labels written to {csv_path}")


if __name__ == "__main__":
    main()
