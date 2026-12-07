"""Configuration constants and calibrated acoustic thresholds for Voice Analyzer."""

# Analysis sample rate (Hz). 16 kHz covers 0-8 kHz speech formants cleanly and runs fast.
ANALYSIS_SAMPLE_RATE = 16000

# Default recording settings (for optional live microphone input)
DEFAULT_RECORD_SAMPLE_RATE = 44100
DEFAULT_RECORD_CHANNELS = 1
DEFAULT_RECORD_DURATION = 5.0
DEFAULT_AUDIO_DEVICE_INDEX = None  # None = system default microphone

# Frame & Hop settings (in seconds)
FRAME_DURATION_SEC = 0.025  # 25 ms window for loudness/frequency/MFCC
HOP_DURATION_SEC = 0.010    # 10 ms stride
PITCH_FRAME_DURATION_SEC = 0.050  # 50 ms window so 60 Hz fits >= 3 periods
PITCH_HOP_DURATION_SEC = 0.015    # 15 ms stride

# Voice Activity Detection (VAD) thresholds
VAD_ABS_SILENCE_DBFS = -68.0      # Below this dBFS is always treated as silence
VAD_NOISE_MARGIN_DB = 10.0        # Must exceed estimated noise floor by at least 10 dB
VAD_TOP_DB = 26.0                 # Active frames stay within 26 dB of peak speech frame
MIN_ACTIVE_SPEECH_SEC = 0.15      # Minimum speech needed for reliable pattern/pitch metrics

# Loudness classification thresholds (active speech mean dBFS)
LOUDNESS_BANDS_DBFS = [
    (-65.0, "Silent"),
    (-48.0, "Very Quiet (Whisper)"),
    (-36.0, "Soft (Quiet)"),
    (-22.0, "Normal (Conversational)"),
    (-12.0, "Loud"),
    (0.1,   "Very Loud (Shouting)"),
]

# Pitch (Fundamental Frequency F0) bounds & thresholds
PITCH_FMIN_HZ = 60.0
PITCH_FMAX_HZ = 450.0
YIN_THRESHOLD = 0.15
YIN_FALLBACK_APERIODICITY = 0.35

PITCH_REGISTER_BANDS_HZ = [
    (120.0, "Deep / Low (Bass-Baritone range)"),
    (165.0, "Medium-Low (Baritone-Tenor range)"),
    (210.0, "Medium (Tenor-Alto range)"),
    (260.0, "Medium-High (Alto-Mezzo range)"),
    (1000.0, "High (Soprano range)"),
]

# Spectral / Frequency bands (Hz)
FREQUENCY_BANDS_HZ = {
    "sub_vocal_lt_85hz": (0.0, 85.0),
    "fundamental_85_300hz": (85.0, 300.0),
    "low_mid_300_1000hz": (300.0, 1000.0),
    "upper_mid_1000_3000hz": (1000.0, 3000.0),
    "presence_3000_6000hz": (3000.0, 6000.0),
    "brilliance_gt_6000hz": (6000.0, 24000.0),
}

# Telephony / band-limited speech threshold (mirroring high-frequency cutoff detection)
HIGH_FREQ_CUTOFF_HZ = 7500.0
HIGH_FREQ_MIN_ENERGY_RATIO = 0.002

# Voice pattern & MFCC extraction settings
N_MELS = 40
N_MFCC = 13
MIN_BURST_DURATION_SEC = 0.08
MIN_PAUSE_DURATION_SEC = 0.12
