# tools/vad_fg_bg_abtest.py
import os, csv, math, glob, argparse
import numpy as np
import soundfile as sf
import librosa
from collections import deque
from scipy.signal import welch
from scipy.special import expit

# ---------- Background model (online Gaussian, giống bản của bạn, có var_floor) ----------
class OnlineGaussianModel:
    def __init__(self, alpha=0.05, var_floor=1e-8):
        self.mean = 0.0
        self.m2   = 1.0        # EWMA của x^2
        self.var  = 1.0
        self.alpha = float(np.clip(alpha, 1e-4, 0.2))
        self.var_floor = var_floor
        self.initialized = False

    def update(self, x: float):
        x = float(x)
        if not self.initialized:
            self.mean = x
            self.m2   = x*x
            self.var  = max(self.m2 - self.mean**2, self.var_floor)
            self.initialized = True
            return
        self.mean = (1 - self.alpha)*self.mean + self.alpha*x
        self.m2   = (1 - self.alpha)*self.m2   + self.alpha*(x*x)
        self.var  = max(self.m2 - self.mean**2, self.var_floor)

    def p_background(self, x: float) -> float:
        sigma = math.sqrt(max(self.var, self.var_floor))
        z = (x - self.mean) / sigma
        return float(np.clip(1.0 - expit(z), 0.0, 1.0))

class BackgroundModel(OnlineGaussianModel):
    def __init__(self, rate: int, chunk_size: int, window_size_in_second: float):
        alpha = chunk_size / (rate * window_size_in_second)
        super().__init__(alpha=alpha, var_floor=1e-8)

# ---------- Feature helpers ----------
def spectral_flatness(frame: np.ndarray, sr=16000):
    # Giữ đúng tinh thần code của bạn: Welch, nperseg=256
    nper = min(256, len(frame))
    f, Pxx = welch(frame, fs=sr, nperseg=nper)
    Pxx = np.maximum(Pxx, 1e-12)
    geo = np.exp(np.mean(np.log(Pxx)))
    arith = np.mean(Pxx)
    return float(geo / (arith + 1e-12))

def rms_energy(frame: np.ndarray):
    return float(np.sqrt(np.mean(frame.astype(np.float32)**2) + 1e-12))

def log_energy(frame: np.ndarray):
    rms = rms_energy(frame)
    return float(np.log(rms + 1e-12))

# ---------- CASE 1: Baseline (giống code hiện tại) ----------
class ForegroundBaseline:
    """
    Bám sát logic hiện tại:
    - Dùng RMS energy (không log)
    - Luôn update background mỗi khung
    - Quyết định foreground nếu (p_bg < 0.2) AND (sfm < 0.1)
    """
    def __init__(self, rate: int, chunk: int, window_s: float = 15.0, debug: bool = False):
        self.bg = BackgroundModel(rate=rate, chunk_size=chunk, window_size_in_second=window_s)
        self._debug = debug

    def step(self, frame: np.ndarray, sr: int, frame_idx: int = None):
        e = rms_energy(frame)                      # giống code gốc
        sfm = spectral_flatness(frame, sr)
        self.bg.update(e)                          # cập nhật mọi khung
        p_bg = self.bg.p_background(e)
        is_fg = (p_bg < 0.2) and (sfm < 0.1)       # ngưỡng hiện tại
        if self._debug:
            idx_info = f"#{frame_idx}" if frame_idx is not None else ""
            print(f"[Baseline] frame{idx_info} energy={e:.6f} sfm={sfm:.3f} p_bg={p_bg:.3f} -> fg={is_fg}")
        return is_fg, p_bg, sfm, e

# ---------- CASE 2: Fixed (đã chỉnh như đề xuất) ----------
class ForegroundFixed:
    """
    Bản đã chỉnh:
    - Dùng log-energy cho mô hình nền (ổn định hơn)
    - Chỉ update background khi nghi là nền (gate theo vad_prob/sfm)
    - SFM nới lỏng 0.30, smoothing median p_bg & sfm, hysteresis foreground
    - Không phụ thuộc VAD; nếu có thể cung cấp vad_prob thì thêm override.
    """
    def __init__(self, rate: int, chunk: int, window_s: float = 15.0,
                 sfm_fg_thr: float = 0.30, pbg_fg_thr: float = 0.25,
                 vad_hi_guard: float = 0.60,
                 fg_on_frames: int = 2, fg_off_frames: int = 3,
                 debug: bool = False):
        self.bg = BackgroundModel(rate=rate, chunk_size=chunk, window_size_in_second=window_s)
        self._sfm_buf = deque(maxlen=5)
        self._pbg_buf = deque(maxlen=5)
        self._sfm_fg_thr = sfm_fg_thr
        self._pbg_fg_thr = pbg_fg_thr
        self._vad_hi_guard = vad_hi_guard
        self._fg_on_frames = fg_on_frames
        self._fg_off_frames = fg_off_frames
        self._on_count = 0
        self._off_count = 0
        self._fg_state = False
        self._debug = debug

    def step(self, frame: np.ndarray, sr: int, vad_prob: float = None, frame_idx: int = None):
        le  = log_energy(frame)
        sfm = spectral_flatness(frame, sr)

        # Gate update nền
        allow_bg_update = True
        if vad_prob is not None and vad_prob > 0.35:
            allow_bg_update = False
        if sfm < 0.20:  # tonal → có khả năng speech
            allow_bg_update = False
        if allow_bg_update:
            self.bg.update(le)

        p_bg_raw = self.bg.p_background(le)
        self._sfm_buf.append(sfm)
        self._pbg_buf.append(p_bg_raw)
        sfm_med = float(np.median(self._sfm_buf))
        p_bg    = float(np.median(self._pbg_buf))

        # Quyết định mềm + override nếu vad_prob rất cao (không bắt buộc)
        candidate = (p_bg <= self._pbg_fg_thr and sfm_med <= self._sfm_fg_thr)
        if vad_prob is not None and vad_prob >= self._vad_hi_guard:
            candidate = True

        # Hysteresis foreground gate
        if candidate:
            self._on_count += 1
            self._off_count = 0
            if not self._fg_state and self._on_count >= self._fg_on_frames:
                self._fg_state = True
        else:
            self._off_count += 1
            self._on_count = 0
            if self._fg_state and self._off_count >= self._fg_off_frames:
                self._fg_state = False
        if self._debug:
            idx_info = f"#{frame_idx}" if frame_idx is not None else ""
            vad_val = f"{vad_prob:.3f}" if vad_prob is not None else "na"
            print(
                f"[Fixed] frame{idx_info} logE={le:.6f} sfm_med={sfm_med:.3f} "
                f"p_bg_med={p_bg:.3f} bg_update={allow_bg_update} "
                f"candidate={candidate} vad={vad_val} state={self._fg_state}"
            )
        return self._fg_state, p_bg, sfm_med, le

# ---------- Utils ----------
def load_audio_any(path: str, target_sr: int, debug: bool = False) -> tuple[np.ndarray, int]:
    """
    Đọc audio với nhiều định dạng (wav/mp3/ogg/...). Ưu tiên soundfile (nhanh) và fallback sang librosa.
    Trả về tín hiệu mono float32 đã resample về target_sr.
    """
    ext = os.path.splitext(path)[1].lower()
    try:
        y, sr_in = sf.read(path, dtype='float32', always_2d=False)
        if debug:
            print(f"[Load] Backend=soundfile sr_in={sr_in} ext={ext}")
        if y.ndim > 1:
            y = y.mean(axis=1)
            if debug:
                print("[Load] Converted multi-channel audio to mono (mean)")
        if sr_in != target_sr:
            if debug:
                print(f"[Load] Resampling from {sr_in} Hz to {target_sr} Hz")
            y = librosa.resample(y, orig_sr=sr_in, target_sr=target_sr)
        return y.astype(np.float32), target_sr
    except Exception as err:
        if debug:
            print(f"[Load] soundfile failed ({err}). Fallback to librosa.")

    # Fallback: librosa (handles compressed formats like mp3)
    y, sr_in = librosa.load(path, sr=target_sr, mono=True)
    if debug:
        print(f"[Load] Backend=librosa sr_in~{sr_in} ext={ext} (auto mono & resample)")
    return y.astype(np.float32), sr_in

# ---------- Runner ----------
def process_file(wav_path: str, wr: csv.writer, sr: int, chunk: int, window: float, debug: bool = False):
    if debug:
        print(f"\n[Process] Loading file: {wav_path}")
    y, sr_eff = load_audio_any(wav_path, target_sr=sr, debug=debug)
    if debug and sr_eff != sr:
        print(f"[Process][WARN] Expected sr={sr} but loader returned sr={sr_eff}")

    base = ForegroundBaseline(rate=sr, chunk=chunk, window_s=window, debug=debug)
    fix  = ForegroundFixed(rate=sr, chunk=chunk, window_s=window, debug=debug)

    n = len(y)
    if debug:
        print(f"[Process] Samples={n} Duration={n/sr:.2f}s TotalChunks={math.ceil(n/chunk)}")
    for i in range(0, n, chunk):
        frame = y[i:i+chunk]
        if len(frame) < chunk:
            frame = np.pad(frame, (0, chunk - len(frame)))
        t_ms = 1000.0 * i / sr

        # CASE 1 (baseline)
        fg_b, pbg_b, sfm_b, e_b = base.step(frame, sr, frame_idx=i//chunk)

        # CASE 2 (fixed) - không cần vad_prob
        fg_f, pbg_f, sfm_f, le_f = fix.step(frame, sr, vad_prob=None, frame_idx=i//chunk)

        diff_fg = int(fg_b != fg_f)
        wr.writerow([
            os.path.basename(wav_path), i//chunk, f"{t_ms:.1f}",
            # baseline
            f"{e_b:.6f}", f"{sfm_b:.3f}", f"{pbg_b:.3f}", int(fg_b),
            # fixed
            f"{le_f:.6f}", f"{sfm_f:.3f}", f"{pbg_f:.3f}", int(fg_f),
            diff_fg,
        ])
    if debug:
        print(f"[Process] Finished file: {wav_path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True, help="Thư mục chứa .wav (N≈20)")
    ap.add_argument("--out_csv", default="out/fg_bg_abtest.tsv")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--chunk", type=int, default=512)      # 32 ms @16k
    ap.add_argument("--window", type=float, default=15.0)  # thời gian thích nghi nền
    ap.add_argument("--debug", action="store_true", help="In log chi tiết từng bước xử lý")
    args = ap.parse_args()

    if args.debug:
        print("=== VAD FG/BG A/B Test Debug Mode ===")
        print(f"[Main] Input dir: {args.in_dir}")
        print(f"[Main] Output TSV: {args.out_csv}")
        print(f"[Main] Params: sr={args.sr} chunk={args.chunk} window={args.window}")

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    audio_patterns = ("*.wav", "*.mp3", "*.flac", "*.ogg", "*.m4a", "*.aac")
    wavs = []
    for pattern in audio_patterns:
        wavs.extend(glob.glob(os.path.join(args.in_dir, pattern)))
    wavs = sorted(wavs)
    if args.debug:
        print(f"[Main] Found {len(wavs)} audio files (extensions: {', '.join(audio_patterns)})")
        if not wavs:
            print("[Main][WARN] Không tìm thấy file audio hợp lệ. Kiểm tra lại đường dẫn hoặc định dạng file.")

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, delimiter="\t")
        wr.writerow([
            "file","chunk_idx","t_ms",
            # baseline
            "energy_rms","sfm_baseline","pbg_baseline","fg_baseline",
            # fixed
            "log_energy","sfm_fixed_med","pbg_fixed_med","fg_fixed",
            "diff_fg"
        ])
        for wp in wavs:
            process_file(wp, wr, args.sr, args.chunk, args.window, debug=args.debug)
    if args.debug:
        print("[Main] CSV writing completed. Kiểm tra file output để đảm bảo có dữ liệu.")

    print(f"✓ Done. TSV saved: {args.out_csv}")

if __name__ == "__main__":
    main()

'''
# 1) Chuẩn bị 20 file wav thật (mono/stereo đều được)
python vad_fg_bg_abtest.py \
  --in_dir data/ \
  --out_csv out/fg_bg_abtest.csv \
  --sr 16000 --chunk 512 --window 15.0


'''
