from pathlib import Path

# Lokasi direktori
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output"
SCREENSHOT_DIR = OUTPUT_DIR / "screenshots"

# Model deteksi
MODEL_NAME = "yolo26n.pt"
MODEL_PATH = MODELS_DIR / MODEL_NAME

# Nama model yang ditampilkan pada panel informasi
MODEL_DISPLAY_NAME = MODEL_PATH.stem.upper()

# Parameter inferensi
CONFIDENCE_THRESHOLD = 0.50     # rentang diizinkan: 0.10 - 0.95
IOU_THRESHOLD = 0.45            # rentang diizinkan: 0.30 - 0.70
INPUT_SIZE = 416                # pilihan: 320 / 416 / 640
MAX_DETECTIONS = 50             # rentang diizinkan: 1 - 300
DEVICE = "cpu"                  # "cpu" atau "cuda:0"

# Rentang validasi
CONFIDENCE_RANGE = (0.10, 0.95)
IOU_RANGE = (0.30, 0.70)
INPUT_SIZE_CHOICES = (320, 416, 640)
MAX_DETECTIONS_RANGE = (1, 300)

# Langkah penyesuaian ambang keyakinan via tombol + / -
CONFIDENCE_STEP = 0.05

# Pembatasan deteksi pada subhimpunan kelas tertentu.
# None  = seluruh 80 kelas COCO diaktifkan (baku).
# Contoh: [0, 39, 67] untuk person, bottle, dan cell phone saja.
CLASS_FILTER = None

# Akuisisi video
CAMERA_INDEX = 0                # rentang diizinkan: 0 - 4
FRAME_WIDTH = 1200               # rentang diizinkan: 320 - 1280
FRAME_HEIGHT = 720              # rentang diizinkan: 240 - 720
CAMERA_FPS = 30                 # laju bingkai yang diminta ke driver kamera
CAMERA_WARMUP_SECONDS = 2.0     # batas waktu tunggu bingkai pertama
MAX_CONSECUTIVE_READ_FAILURES = 30  # toleransi kegagalan baca beruntun

# Pencerminan horizontal agar tampilan menyerupai cermin.
MIRROR_HORIZONTAL = True

# Tampilan dan anotasi
WINDOW_NAME = "RTOD - Real-Time Object Detection"

BOX_THICKNESS = 2               # ketebalan garis kotak pembatas (piksel)
FONT_SCALE = 0.5                # skala fon label deteksi
FONT_THICKNESS = 1
LABEL_TEXT_COLOR = (255, 255, 255)      # putih, BGR
LABEL_PADDING = 4               # padding latar label (piksel)

HUD_ENABLED = True              # kondisi awal panel informasi
HUD_HEIGHT = 28                 # tinggi panel informasi (piksel)
HUD_BG_COLOR = (0, 0, 0)
HUD_TEXT_COLOR = (0, 255, 0)
HUD_ALPHA = 0.6                 # transparansi latar panel
HUD_FONT_SCALE = 0.5

HELP_LINE_ENABLED = True
HELP_TEXT = "[Q] Keluar  [S] Simpan Tangkapan  [H] Panel Info  [P] Jeda  [+/-] Confidence"
HELP_FONT_SCALE = 0.45
HELP_TEXT_COLOR = (200, 200, 200)

# Jumlah bingkai yang dirata-ratakan pada perhitungan FPS
FPS_AVERAGE_WINDOW = 30

# Pintasan papan ketik
KEY_QUIT = ("q", "Q", "\x1b")  
KEY_SCREENSHOT = ("s", "S")
KEY_TOGGLE_HUD = ("h", "H")
KEY_PAUSE = ("p", "P")
KEY_CONF_UP = ("+", "=")
KEY_CONF_DOWN = ("-", "_")

# Waktu tunggu cv2.waitKey dalam milidetik.
WAIT_KEY_DELAY_MS = 1

# Tangkapan layar
SCREENSHOT_PREFIX = "rtod"
SCREENSHOT_EXTENSION = ".jpg"
SCREENSHOT_JPEG_QUALITY = 95

# Validasi
def _embedded_input_size(model_name: str):
    for size in INPUT_SIZE_CHOICES:
        if f"_{size}." in model_name or f"_{size}_" in model_name:
            return size
    return None


def validate() -> None:
    errors = []

    lo, hi = CONFIDENCE_RANGE
    if not lo <= CONFIDENCE_THRESHOLD <= hi:
        errors.append(f"CONFIDENCE_THRESHOLD harus berada pada rentang {lo}-{hi}")

    lo, hi = IOU_RANGE
    if not lo <= IOU_THRESHOLD <= hi:
        errors.append(f"IOU_THRESHOLD harus berada pada rentang {lo}-{hi}")

    if INPUT_SIZE not in INPUT_SIZE_CHOICES:
        errors.append(f"INPUT_SIZE harus salah satu dari {INPUT_SIZE_CHOICES}")

    lo, hi = MAX_DETECTIONS_RANGE
    if not lo <= MAX_DETECTIONS <= hi:
        errors.append(f"MAX_DETECTIONS harus berada pada rentang {lo}-{hi}")

    if not 0 <= CAMERA_INDEX <= 4:
        errors.append("CAMERA_INDEX harus berada pada rentang 0-4")

    if not 320 <= FRAME_WIDTH <= 1280:
        errors.append("FRAME_WIDTH harus berada pada rentang 320-1280")

    if not 240 <= FRAME_HEIGHT <= 720:
        errors.append("FRAME_HEIGHT harus berada pada rentang 240-720")

    if DEVICE != "cpu" and not DEVICE.startswith("cuda"):
        errors.append("DEVICE harus bernilai 'cpu' atau 'cuda:<n>'")

    embedded_size = _embedded_input_size(MODEL_NAME)
    if embedded_size is not None and embedded_size != INPUT_SIZE:
        errors.append(
            f"MODEL_NAME '{MODEL_NAME}' diekspor untuk input_size {embedded_size}, "
            f"tetapi INPUT_SIZE bernilai {INPUT_SIZE}. Samakan keduanya."
        )

    if errors:
        raise ValueError(
            "Konfigurasi tidak valid pada config.py:\n  - " + "\n  - ".join(errors)
        )
