"""Central configuration for AdverCAP."""

import os
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_dotenv() -> None:
    """Load key=value pairs from a local .env file if present."""
    env_path = os.path.join(BASE_DIR, ".env")
    if not os.path.isfile(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, val)


_load_dotenv()

DB_PATH = os.environ.get("ADVERCAP_DB_PATH", os.path.join(BASE_DIR, "database.db"))
DATABASE_URL = os.environ.get("DATABASE_URL", "")
CHARTS_DIR = os.path.join(BASE_DIR, "static", "charts")

# ApiService constants (matches Class Diagram)
TTL = 60        # Challenge expiry in seconds (strict 60s single-use TTL)
RATE = 30       # Max requests per window
WINDOW = 60     # Rate-limit window in seconds

# CaptchaTools & MI-FGSM constants
CAPTCHA_W = 240
CAPTCHA_H = 80
TOKEN_LEN = 5
CHARSET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
DEFAULT_EPSILON = 0.045
MI_FGSM_STEPS = 10
MI_FGSM_DECAY = 1.0
EOT_SAMPLES = 2
EPS_SCHEDULE = [0.045, 0.055, 0.065]
BENCHMARK_EPSILONS = [0.0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]
BENCHMARK_SAMPLES = 50
ANIMATED_CAPTCHA = os.environ.get("ADVERCAP_ANIMATED", "true").lower() in ("1", "true", "yes")
OCR_CFG = "--psm 7 -c tessedit_char_whitelist=ABCDEFGHJKLMNPQRSTUVWXYZ23456789"

# Default seeded demo site so /gate works immediately out of the box
DEMO_SITE_KEY = "advercap_demo_site_key"
DEMO_SECRET_KEY = "advercap_demo_secret_key"
DEMO_SITE_NAME = "AdverCAP Demo Customer Site"
DEMO_SITE_DOMAIN = "localhost,127.0.0.1"

# Default seeded portal accounts (customer: Demo + Register; admin: Demo + Register + Analytics)
DEFAULT_CUSTOMER_USER = os.environ.get("ADVERCAP_CUSTOMER_USER", "customer")
DEFAULT_CUSTOMER_PASS = os.environ.get("ADVERCAP_CUSTOMER_PASS", "customer123")
DEFAULT_CUSTOMER_EMAIL = os.environ.get("ADVERCAP_CUSTOMER_EMAIL", "customer@advercap.local")
DEFAULT_ADMIN_USER = os.environ.get("ADVERCAP_ADMIN_USER", "admin")
DEFAULT_ADMIN_PASS = os.environ.get("ADVERCAP_ADMIN_PASS", "admin123")
DEFAULT_ADMIN_EMAIL = os.environ.get("ADVERCAP_ADMIN_EMAIL", "admin@advercap.local")

# SMTP settings for sending customer signup confirmation emails
SMTP_HOST = os.environ.get("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
SMTP_USER = os.environ.get("SMTP_USER", "")
SMTP_PASS = os.environ.get("SMTP_PASS", "")
SMTP_FROM = os.environ.get("SMTP_FROM", SMTP_USER or "noreply@advercap.local")
SMTP_USE_TLS = os.environ.get("SMTP_USE_TLS", "true").lower() in ("1", "true", "yes")


def find_tesseract_cmd() -> str | None:
    """Locate tesseract executable on PATH or common Windows install paths."""
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and os.path.isfile(env_cmd):
        return env_cmd

    on_path = shutil.which("tesseract")
    if on_path:
        return on_path

    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Tesseract-OCR", "tesseract.exe"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None
