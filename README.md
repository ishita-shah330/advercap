# AdverCAP — Adversarial CAPTCHA Generator for AI-Based Bot Defense

Web-based CAPTCHA generation, verification, and analytics platform using **PyTorch FGSM** adversarial perturbations (`ResNet18` + `CrossEntropyLoss`) and **Tesseract OCR** bot simulation.

## Project Structure

- `config.py` — Constants (`TTL=60`, `RATE=30/60s`, `EPS_SCHEDULE`, `CHARSET`, CAPTCHA size, Tesseract detection)
- `database.py` — `Database` class managing SQLite/PostgreSQL `sites`, `challenges`, `experiments`, `users`, and `email_logs` tables + SHA-256 hashing
- `captcha_tools.py` — `CaptchaTools` for token generation, luminance-equalized rendering, 3-frame WebP stroke splitting, OpenCV preprocessing, and Tesseract OCR testing
- `engine.py` — `AdverCapEngine` implementing `ResNet18` MI-FGSM + EoT perturbation and the adaptive OCR check loop
- `app.py` — Flask `ApiService` (`/api/generate`, `/api/verify`, `/api/siteverify`, `/api/health`) and `WebApp` (`/gate`, `/register`, `/analytics`, `/database`)
- `evaluate.py` — CLI/UI batch benchmark generating Pandas metrics and Matplotlib/Seaborn charts
- `static/widget.js` — Embeddable native JavaScript `AdverCapWidget` (`load()`, `refresh()`)
- `templates/` — HTML5/CSS3 frontend templates

## Setup & Run

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Install **Tesseract OCR** binary (Windows default path: `C:\Program Files\Tesseract-OCR\tesseract.exe`).
3. Start the Flask server:
   ```bash
   python app.py
   ```
4. Open in your browser (`http://127.0.0.1:5000/login`):
   - **Customer Sign Up** (`/signup`): Full customer registration with confirmation email delivery
   - **Customer Login** (`customer` / `customer123`, or any newly signed-up customer): Demo Customer Gate (`/gate`) & Site Registration (`/register`)
   - **Admin Login** (`admin` / `admin123`): All 3 pages including Analytics & Benchmark (`/analytics`)
5. *(Optional for real inbox emails)* Copy `.env.example` to `.env` and fill in your Gmail address and 16-character Gmail App Password (`SMTP_USER`, `SMTP_PASS`).

## How Other Websites Integrate AdverCAP

1. **Register Website:** Website owner visits `/register`, submits their website name and allowed domain(s), and receives a public `site_key` and private `secret_key`.
2. **Embed Widget (Frontend):** Add `<div class="advercap-widget" data-site-key="YOUR_SITE_KEY"></div>` inside any `<form>` and load `<script src="http://YOUR_ADVERCAP_HOST:5000/static/widget.js" defer></script>`. On submit, `widget.js` sends `site_key`, `challenge_id`, and `answer` to `/api/verify` and attaches a short-lived signed `advercap_verification_token`.
3. **Verify Submission (Backend):** On form POST, the customer's server reads `advercap_verification_token`, sends a `POST` request with its private `secret_key` to `/api/siteverify`, and checks `response.json()["success"] == True` before allowing the action.
