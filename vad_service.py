import logging
import os
import signal
import time
from metrics import speech_segment_duration, backend_to_vad_ms
import numpy as np
import torch
from typing import Optional, List, Deque
from collections import deque
from state.shared_state import SharedState
from models.vad_model import load_silero_vad
from scipy.signal import welch
from .background_speech_model import BackgroundModel
from utils.process import cpu_core_priority

logger = logging.getLogger(__name__)


class VADService:
    def __init__(
            self,
            shared_state: SharedState,
            device: str,
            rate: int = 16000,
            chunk: int = 512,
            speech_threshold: float = 0.3,
            trigger_threshold: float = 0.25,
            release_threshold: float = 0.2,
            use_interrupt: bool = False,
    ):
        """
        Initialize the VAD service.

        Args:
            shared_state: Shared state object for communication
            device: Computation device ('cuda' or 'cpu')
            rate: Audio sample rate in Hz
            speech_threshold: Main threshold for speech detection
            trigger_threshold: Threshold to start speech detection
            release_threshold: Threshold to end speech detection
        """
        # 1.1 Lưu lại các tham số cấu hình chính để dùng xuyên suốt vòng đời dịch vụ
        self.shared_state = shared_state
        self.device = device
        self.rate = rate
        self.use_interrupt = use_interrupt
        # self.audio_normalized = audio_normalized
        # self.normalize_speech = normalize_speech

        # Speech detection thresholds
        # 1.2 Ghi nhận các ngưỡng với nhiệm vụ cụ thể: trigger, speech, release
        self.speech_threshold = speech_threshold
        self.trigger_threshold = trigger_threshold
        self.release_threshold = release_threshold
        # 1.3 Đặt kích thước chunk để thống nhất với pipeline xử lý âm thanh
        self.chunk = chunk
        # Counters and state
        # 1.4 Khởi tạo bộ đếm số đoạn speech để phục vụ logging và giám sát
        self.no_speech = 0

        # Thêm buffer để theo dõi speech probability
        # 1.5 Tạo buffer rolling để theo dõi xác suất speech gần nhất phục vụ phân tích
        self.speech_prob_buffer: Deque[float] = deque(maxlen=10)
        # 1.6 Thiết lập tham số thời lượng tối thiểu cho speech và silence nhằm tránh nhiễu
        self.min_speech_duration_ms = 80  # 300ms
        self.min_silence_duration_ms = 600  # 300ms
        self.min_frame_prefix = 30  # 600ms
        self.min_frame_suffix = 30  # 600ms
        # self.adaptive_peak_energy = 0.1 
        # Load VAD model
        # 1.7 Load model Silero VAD (dạng ONNX) để dự đoán xác suất giọng nói
        self.vad_model = load_silero_vad(model_path='models/silero_vad.onnx',
                                         onnx=True)  # load_silero_vad()[0].to(self.device)
        # thời điểm đầu tiên xác định có giọng khách hàng (time_ns())
        # 1.8 Khởi tạo timestamp đầu tiên của speech để tracking thời gian trả lời
        self.cus_speech_time = time.time_ns()
        logger.info(f"Loaded Silero VAD model on {self.device}")
        logger.info(
            f"Initialized VADService (device={device}, rate={rate}, thresholds={speech_threshold}/{trigger_threshold}/{release_threshold})")

        # 1.9 Khởi tạo mô hình nền để phân biệt foreground/background theo năng lượng
        self.e_bg_model = BackgroundModel(rate=rate, chunk_size=self.chunk, window_size_in_second=15)

    def append_silence(self, audio: np.ndarray, duration_sec: float, rate: int) -> np.ndarray:
        # 2.1 Tạo chuỗi mẫu 0 tương ứng với độ dài im lặng và ghép vào đuôi audio gốc
        silence_samples = int(duration_sec * rate)
        silence = np.zeros(silence_samples, dtype=audio.dtype)
        return np.concatenate([audio, silence])

    def spectral_flatness(self, frame: np.ndarray, sr=16000):
        # 3.1 Tính phổ năng lượng bằng phương pháp Welch để phân tích cấu trúc tín hiệu
        f, Pxx = welch(frame, fs=sr, nperseg=256)

        # ensure non-negative
        Pxx = np.maximum(Pxx, 1e-12)

        # 3.2 Lấy trung bình hình học và trung bình cộng để đo độ phẳng phổ
        geo_mean = np.exp(np.mean(np.log(Pxx)))
        arith_mean = np.mean(Pxx)

        sfm = geo_mean / (arith_mean + 1e-12)
        return sfm  # closer to 0 → tonal (speech), closer to 1 → noise-like

    def is_foreground(self, frame: np.ndarray, sr=16000):
        # 4.1 Đo năng lượng khung âm và độ phẳng để hỗ trợ phân loại foreground
        tic = time.time()
        energy = np.sqrt(np.mean(frame.astype(np.float32) ** 2))
        sfm = self.spectral_flatness(frame, sr)

        # update background model
        # 4.2 Cập nhật mô hình nền và lấy xác suất khung thuộc về background
        self.e_bg_model.update(energy)
        e_bg_prob = self.e_bg_model.p_background(energy)
        cost = time.time() - tic
        logger.debug(f"E={energy:.4f}, sfm={sfm:.2f}, e_bg_prob={e_bg_prob:.2f}, cost: {cost:2f}")

        # Decision: low probability of being background and low flatness
        # 4.3 Quyết định foreground khi khung ít khả năng là nền và phổ không phẳng
        if e_bg_prob < 0.2 and sfm < 0.1:
            return True
        return False

    def run(self, shared_state: SharedState):
        """
        Run the VAD service to process audio and detect speech.

        This method runs in a separate process and continuously processes
        audio chunks from the customer audio queue, detecting speech segments
        and sending them to the speech queue.
        """
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            # 5.1 Lấy CPU ưu tiên cho tiến trình VAD nhằm giảm latency
            ws_server_cpu = shared_state.get_ws_server_cpu()
            cpu_core_priority(cpus=[ws_server_cpu], nice=10)
            # Initialize state variables
            # 5.2 Chuẩn bị buffer tạm và bộ đệm chính để ghép các khung speech
            speech_buffer = []
            temp_buffer = []

            triggered = False
            released = True
            trigger_count = 0
            release_count = 0

            # ✅ THÊM: Biến để track speech start time
            # 5.3 Ghi lại thời điểm bắt đầu nói để gửi kèm metadata xuống pipeline
            speech_start_time_ns = None

            if not self.shared_state:
                self.shared_state = shared_state

            logger.info("VAD service started")
            # Main processing loop
            # 5.4 Vòng lặp chính chạy tới khi cuộc gọi kết thúc hoặc PTP kích hoạt
            while self.shared_state.get_is_conversation() and not self.shared_state.get_ptp():
                # Stop receiving when customer has promised to pay or conversation flag is off
                try:
                    # Record VAD request and measure response time
                    # 5.5 Đánh dấu trạng thái đang xử lý VAD để tránh race-condition
                    self.shared_state.set_processing_vad(value=True)

                    # Get audio chunk from queue
                    # data = self.shared_state.get_queue(queue_name='customer_audio_queue')
                    # 5.6 Lấy một phần tử audio (numpy) kèm timestamp từ hàng đợi chung
                    combine_data = self.shared_state.get_queue("customer_audio_queue", (np.ndarray, str, str))
                    if combine_data is None:
                        time.sleep(0.01)
                        continue

                    # Convert to tensor for VAD model
                    # 5.7 Chuyển đổi sang tensor (float32) theo định dạng model yêu cầu
                    data, backend_receive_time, cmc_to_backend_time = combine_data
                    vad_time = int(time.time() * 1000)
                    logger.debug(f'[{self.shared_state.get_call_id()}] [DASHBOARD] backend -> vad: {vad_time - int(backend_receive_time)}ms')
                    backend_to_vad_ms.labels(call_id=self.shared_state.get_call_id()).observe(vad_time - int(backend_receive_time))
                    tensor_data = torch.from_numpy(data.copy()).float().to(self.device)
                    tensor_data = tensor_data.unsqueeze(0)

                    # Get speech probability with timing
                    # 5.8 Chạy dự đoán VAD (torch module hoặc onnx runtime) để lấy xác suất speech
                    if isinstance(self.vad_model, torch.nn.Module):
                        with torch.no_grad():
                            speech_prob = self.vad_model(tensor_data, self.rate).item()
                    else:
                        _state = torch.zeros((2, 1, 128)).float()
                        ort_inputs = {'input': tensor_data.numpy(), 'state': _state.numpy(),
                                      'sr': np.array(self.rate, dtype='int64')}
                        ort_outs = self.vad_model.run(None, ort_inputs)
                        speech_prob, state = ort_outs
                        speech_prob = speech_prob[0][0]

                    # is_foreground = True
                    # Foreground speech detection
                    # if speech_prob >= self.trigger_threshold:
                    # 5.9 Đánh giá foreground bằng rule năng lượng/phổ để lọc tiếng nền
                    is_foreground = self.is_foreground(data.copy(), self.rate)

                    ##
                    # Speech detection state machine
                    # 5.10 Xây dựng trạng thái trigger/release dựa trên xác suất và ngưỡng
                    is_trigger = speech_prob >= self.trigger_threshold and is_foreground
                    is_release = speech_prob <= self.release_threshold
                    if is_trigger:
                        trigger_count += 1

                        # If speech_prob > trigger_threshold for more than 1 chunk, trigger VAD
                        # 5.10.1 Xác nhận trigger sau khi vượt ngưỡng liên tiếp nhằm giảm false positive
                        if trigger_count > 1:
                            triggered = True
                            if len(temp_buffer) > 0:
                                # 5.10.1.1 Khi vừa vượt trigger thì đổ phần context đang chờ vào buffer chính
                                released = False
                                speech_buffer.extend(temp_buffer)
                                temp_buffer = []
                        release_count = 0
                    else:
                        # Reset trigger count
                        # 5.10.2 Reset bộ đếm trigger nếu xác suất hạ xuống
                        trigger_count = 0
                        # If speech probability is low, increase release count
                        if is_release:
                            release_count += 1
                            if release_count > 2:
                                # 5.10.2.1 Coi như đã release hoàn toàn sau vài khung im lặng liên tiếp
                                released = True
                        else:
                            # If speech probability is moderate, reset release count
                            # 5.10.3 Giữ trạng thái trung gian khi xác suất không quá thấp
                            release_count = 0

                    # Processing logic based on state
                    if triggered and released:
                        # Speech has ended, waiting for confirmation
                        # 5.11 Gom thêm một lượng im lặng để chắc chắn kết thúc đoạn speech
                        temp_buffer.append(data)
                        if len(temp_buffer) > 20:  # Wait ~0.6s of silence to confirm end, sample rate 16K, chunk_size 512,
                            if len(speech_buffer) > 0:
                                try:
                                    # 5.11.1 Khi có đủ im lặng, ghép các frame thành đoạn speech hoàn chỉnh
                                    self.no_speech += 1
                                    speech_buffer.extend(temp_buffer[:5])
                                    audio_data = np.concatenate(speech_buffer)
                                    speech_start_time_ns = time.time_ns()
                                    logger.info(
                                        f'[{shared_state.get_call_id()}]'
                                        f'Speech segment #{self.no_speech} detected '
                                        f'({len(audio_data)} samples, '
                                        f'~{len(audio_data) / self.rate:.2f}s)'
                                        # ✅ THÊM: Log speech start time
                                        f' Start time: {speech_start_time_ns}'
                                    )
                                    speech_segment_duration.observe(len(audio_data) / self.rate)

                                    # ✅ THÊM: Include speech start time trong data
                                    # 5.11.2 Đóng gói dữ liệu kèm timestamp đẩy vào queue speech
                                    vad_enqueue_time = int(time.time() * 1000)
                                    speech_data = (audio_data, str(speech_start_time_ns), str(vad_time), str(vad_enqueue_time))
                                    logger.info(f'[{self.shared_state.get_call_id()}] [DASHBOARD_DEBUG_USER_TIME] vad_service.run user_time: {speech_start_time_ns}')
                                    # Push speech audio to queue
                                    self.shared_state.put_queue(
                                        queue_name='customer_speech_queue',
                                        item=speech_data
                                    )
                                    logger.debug(f"[{self.shared_state.get_call_id()}] Pushed speech segment #{self.no_speech} to queue, vad_process_cost: {time.time() * 1000 - vad_time}ms")

                                    # Update state that customer is speaking
                                    # self.shared_state.set_have_new_customer_speech(True)
                                    # self.shared_state.set_last_customer_speech_time(time.time_ns())
                                    # self.shared_state.reset_unanswered_responses()

                                    # Clear TTS and agent audio queues to stop agent speech
                                    # when customer starts talking
                                    # only interrupt if the conversation is not playing summary content
                                    # if not self.shared_state.get_state_end() and self.use_interrupt:
                                    #     self.shared_state.clear_queue(queue_name='tts_queue')
                                    #     self.shared_state.clear_queue(queue_name='agent_audio_queue')

                                except Exception as e:
                                    logger.error(f"Error processing speech segment: {e}")

                                # ✅ THÊM: Reset speech_start_time_ns
                                # 5.11.3 Reset toàn bộ trạng thái để sẵn sàng cho đoạn speech kế tiếp
                                speech_buffer = []
                                temp_buffer = []
                                triggered = False
                                released = True
                                speech_start_time_ns = None  # Reset for next speech segment

                    elif triggered and not released:
                        # Active speech, collect audio
                        # 5.12 Đang ở trạng thái nói nên tiếp tục tích lũy frame vào buffer chính
                        speech_buffer.append(data)
                        # if len(speech_buffer) > 20:  # After ~0.5s of speech to confirm customer talking
                        #     # Update state that customer is speaking
                        #     self.shared_state.set_have_new_customer_speech(True)
                        #     self.shared_state.set_last_customer_speech_time(time.time_ns())
                        #     self.shared_state.reset_unanswered_responses()
                    else:
                        # No active speech, maintain a buffer for context
                        # 5.13 Trong lúc im lặng vẫn giữ một ít context để đảm bảo đoạn speech đầu có tiền tố
                        temp_buffer.append(data)
                        if len(temp_buffer) > 10:  # ~0.3s of context
                            temp_buffer.pop(0)

                    # 5.14 Báo hiệu xong một vòng xử lý để các thành phần khác biết trạng thái rảnh
                    self.shared_state.set_processing_vad(value=False)

                except Exception as e:
                    import traceback
                    logger.error(f"[{shared_state.get_call_id()}]Error in VAD processing: {traceback.format_exc()}")
                    continue

            # 5.15 Log lại khi kết thúc toàn bộ vòng lặp VAD
            logger.info(f"[{shared_state.get_call_id()}] VAD service stopped")

        except Exception as e:
            # 5.16 Bắt lỗi tổng quát của thread VAD và ghi log để điều tra
            logger.error(f"[{shared_state.get_call_id()}] Critical error in VAD service: {e}")
