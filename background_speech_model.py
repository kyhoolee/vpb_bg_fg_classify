"""
Background Speech Model for Audio Processing

This module implements a statistical model for distinguishing between background noise
and actual speech in audio streams. It uses an online Gaussian model to learn the
characteristics of background audio and provides probability estimates for whether
new audio samples belong to background noise or potential speech.

Key Components:
- OnlineGaussianModel: Adaptive statistical model that learns audio characteristics
- BackgroundModel: Specialized model for background vs speech classification

Use Case:
This model is typically used in voice activity detection (VAD) systems to help
determine when a person is speaking versus when there's only background noise.
It's particularly useful in real-time audio processing where we need to adapt
to changing background conditions.

Author: VPBank Debt Collection Voice Bot Team
"""

import numpy as np
from scipy.special import expit


class OnlineGaussianModel:
    """
    Online Gaussian Model for Real-time Statistical Learning
    
    This class implements an adaptive Gaussian probability model that learns
    the mean and variance of a data stream in real-time using exponential
    moving averages. It's designed for scenarios where we need to continuously
    update our understanding of data characteristics without storing historical data.
    
    Mathematical Foundation:
    - Uses exponential weighted moving average (EWMA) for online learning
    - Updates: mean(t) = (1-α) * mean(t-1) + α * x(t)
    - Variance: var(t) = (1-α) * var(t-1) + α * (x(t) - mean(t))²
    
    Attributes:
        mean (float): Current estimated mean of the data distribution
        var (float): Current estimated variance of the data distribution
        alpha (float): Learning rate (0 < α < 1), higher values adapt faster
        initialized (bool): Flag indicating if the model has seen any data
    """
    
    def __init__(self, alpha=0.05):
        """
        Initialize the online Gaussian model.
        
        Args:
            alpha (float): Learning rate for exponential moving average.
                          - Smaller values (e.g., 0.01): More stable, slower adaptation
                          - Larger values (e.g., 0.1): Faster adaptation, more sensitive to outliers
                          Default: 0.05 provides balanced adaptation speed
        """
        # 1.1 Khởi tạo giá trị mặc định cho mean/var giúp mô hình hoạt động ngay từ đầu
        self.mean = 0.0          # Initial mean estimate
        self.var = 1.0           # Initial variance estimate (positive to avoid division by zero)
        self.alpha = alpha       # Learning rate for updates
        self.initialized = False # Track if we've seen any data yet

    def update(self, x):
        """
        Update the model with a new data point using online learning.
        
        This method implements the core online learning algorithm:
        1. For the first data point, initialize mean and variance
        2. For subsequent points, use exponential moving averages to update parameters
        
        Args:
            x (float): New data point (e.g., audio feature value)
        
        Mathematical Details:
        - Delta method: delta = x - current_mean
        - Mean update: mean = mean + α * delta
        - Variance update: var = (1-α) * var + α * delta²
        """
        if not self.initialized:
            # First data point: initialize with actual values
            # 1.2 Trường hợp dữ liệu đầu tiên: thiết lập mean/var theo giá trị thực tế đo được
            self.mean = x
            self.var = x**2  # Initial variance estimate
            self.initialized = True
        else:
            # Online update using exponential moving averages
            # 1.3 Với các mẫu tiếp theo: cập nhật theo EWMA để thích nghi dần với tín hiệu mới
            delta = x - self.mean
            self.mean += self.alpha * delta           # Update mean
            self.var = (1 - self.alpha) * self.var + self.alpha * delta**2  # Update variance

    def prob(self, x):
        """
        Calculate the probability density of a data point under the current Gaussian model.
        
        This computes the Gaussian probability density function (PDF) value for a given
        input, which indicates how likely the input is under the current learned distribution.
        
        Args:
            x (float): Input value to evaluate
            
        Returns:
            float: Probability density value (not bounded to [0,1], can be > 1)
                  Higher values indicate the input is more typical of the learned distribution
        
        Mathematical Formula:
        PDF(x) = (1 / (σ√(2π))) * exp(-0.5 * ((x-μ)/σ)²)
        where μ = mean, σ = sqrt(variance)
        """
        # Calculate standard deviation from variance
        sigma = np.sqrt(self.var)
        
        # Compute Gaussian PDF
        # Note: This is the actual probability density, not a probability (can be > 1)
        # 1.4 Trả về mật độ Gaussian để biết x có phù hợp với nền hiện tại hay không
        return np.exp(-0.5*((x-self.mean)/sigma)**2) / (sigma*np.sqrt(2*np.pi))


class BackgroundModel(OnlineGaussianModel):
    """
    Background Audio Model for Voice Activity Detection
    
    This specialized model extends OnlineGaussianModel to specifically handle
    background audio characterization for speech detection applications. It
    automatically calculates the appropriate learning rate based on audio
    processing parameters.
    
    Purpose:
    - Learn the characteristics of background noise in real-time
    - Provide probability estimates for background vs speech classification
    - Adapt to changing acoustic environments (e.g., air conditioning, traffic)
    
    Use in VAD Pipeline:
    1. Continuously update with audio features during non-speech periods
    2. Use p_background() to evaluate if new audio is likely background noise
    3. Combine with other features for robust speech detection
    
    Attributes:
        Inherits all attributes from OnlineGaussianModel
        Learning rate is automatically calculated based on audio parameters
    """
    
    def __init__(self, rate: int, chunk_size: int, window_size_in_second: float):
        """
        Initialize background model with audio-specific parameters.
        
        The learning rate (alpha) is automatically calculated to ensure appropriate
        adaptation speed based on the audio processing characteristics.
        
        Args:
            rate (int): Audio sampling rate (Hz, e.g., 16000 for 16kHz audio)
            chunk_size (int): Number of samples per processing chunk (e.g., 1024)
            window_size_in_second (float): Time window for adaptation (seconds)
                                         Larger windows = more stable background model
        
        Mathematical Relationship:
        alpha = chunk_size / (rate * window_size_in_second)
        
        This ensures that the model adapts over the specified time window,
        regardless of the specific audio processing parameters.
        
        Example:
        - rate=16000, chunk_size=1024, window_size=10.0
        - alpha = 1024 / (16000 * 10) = 0.0064
        - Model adapts over approximately 10 seconds of audio
        """
        # Calculate learning rate based on audio processing parameters
        # 2.1 Tự động tính alpha dựa trên tốc độ lấy mẫu và window yêu cầu để đảm bảo nhạy vừa đủ
        alpha = chunk_size / (rate * window_size_in_second)
        
        # Initialize parent class with calculated learning rate
        # 2.2 Gọi constructor lớp cha với alpha đã tính, giữ toàn bộ logic update của Gaussian online
        super().__init__(alpha)
   
    def p_background(self, x):
        """
        Probability (0–1) that x is background based on background model.
        - 1.0: very likely background (x well below mean)
        - 0.5: at mean (uncertain)
        - 0.0: very unlikely background (x well above mean)
        """
        sigma = np.sqrt(self.var) + 1e-8
        # one-sided z-score (positive means above mean)
        z = (x - self.mean) / sigma
        # map to [0,1] so that lower than mean → high probability of background,
        # higher than mean → low probability of background
        # 2.3 Biến đổi z-score qua sigmoid rồi đảo chiều để quy về xác suất background trực quan
        p_bg = 1.0 - expit(z)  # sigmoid, flipped
        return float(np.clip(p_bg, 0.0, 1.0))
