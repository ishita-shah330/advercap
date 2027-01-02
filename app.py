"""Flask backend for AdverCAP (ApiService + WebApp matching Class Diagram)."""

from __future__ import annotations

import base64
from collections import defaultdict, deque
import csv
from functools import wraps
import hashlib
import hmac
import io
import json
import os
import secrets
import threading
import time
from typing import Any
from urllib.parse import urlparse
import zipfile

from flask import Flask, Response, jsonify, redirect, render_template, request, send_from_directory, session, url_for
import pandas as pd
from werkzeug.middleware.proxy_fix import ProxyFix

from captcha_tools import CaptchaTools
import config
from database import Database
from engine import AdverCapEngine
from evaluate import generate_charts, run_benchmark
from mailer import send_welcome_email, smtp_configured


class ApiService:
    """Rate-limited, origin-checked REST API for CAPTCHA generation and verification."""

    TTL: int = config.TTL
    RATE: int = config.RATE
    WINDOW: int = config.WINDOW

    def __init__(self, db: Database, engine: AdverCapEngine, signing_key: str | None = None) -> None:
        self.db = db
        self.engine = engine
        self.signing_key = (signing_key or secrets.token_hex(24)).encode("utf-8")
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._consumed_tokens: dict[str, float] = {}
        self._token_lock = threading.Lock()

    def _limited(self, key: str) -> bool:
        """Sliding-window rate limiter returning True when `key` exceeds RATE in WINDOW."""
        now = time.time()
        bucket = self._hits[key]
        cutoff = now - self.WINDOW
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.RATE:
            return True
        bucket.append(now)
        return False

    @staticmethod
    def _extract_request_host() -> str | None:
        """Extract hostname from Origin or Referer header if present."""
        header_url = request.headers.get("Origin") or request.headers.get("Referer")
        if not header_url:
            return None
        parsed = urlparse(header_url)
        return (parsed.hostname or "").lower() or None

    def _origin_ok(self, domain_spec: str, is_demo: bool = False) -> bool:
        """Verify request origin against comma-separated allowed domains."""
        allowed = [d.strip().lower() for d in domain_spec.split(",") if d.strip()]
        if not allowed or "*" in allowed:
            return True

        req_host = self._extract_request_host()
        if req_host is None:
            # Same-host direct call or server-side call without browser Origin header
            return True

        if is_demo:
            server_host = (urlparse(request.host_url).hostname or "").lower()
            if server_host and req_host == server_host:
                return True

        for domain in allowed:
            clean = domain.removeprefix("http://").removeprefix("https://").split(":")[0]
            if req_host == clean or req_host.endswith(f".{clean}"):
                return True
        return False

    @staticmethod
    def _encode_png_data_url(img) -> str:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    def generate(self):
        """Issue an adversarial CAPTCHA challenge after origin, site, and rate checks."""
        payload = request.get_json(silent=True) or {}
        site_key = (
            payload.get("site_key")
            or request.args.get("site_key")
            or request.form.get("site_key")
            or ""
        ).strip()

        if not site_key:
            return jsonify({"ok": False, "error": "missing_site_key"}), 400

        client_ip = request.remote_addr or "unknown"
        if self._limited(f"gen:{client_ip}:{site_key}"):
            return jsonify({"ok": False, "error": "rate_limit_exceeded"}), 429

        site = self.db.get_site(site_key)
        if not site:
            return jsonify({"ok": False, "error": "invalid_site_key"}), 404

        if not self._origin_ok(site["domain"], is_demo=(site_key == config.DEMO_SITE_KEY)):
            return jsonify({"ok": False, "error": "origin_not_allowed"}), 403

        self.db.prune_expired_challenges(time.time())

        try:
            gen = self.engine.generate()
        except RuntimeError as exc:
            return jsonify({"ok": False, "error": "ocr_unavailable", "detail": str(exc)}), 503

        challenge_id = secrets.token_urlsafe(16)
        expires = time.time() + self.TTL

        self.db.save_challenge(
            challenge_id=challenge_id,
            token=gen["token"],
            site_key=site_key,
            epsilon=gen["epsilon"],
            ocr_output=gen["ocr_output"],
            blinded=gen["blinded"],
            expires=expires,
        )

        image_data_url = self.engine.tools.encode_image_data_url(
            gen["image"],
            frames=gen.get("frames"),
        )

        return jsonify(
            {
                "ok": True,
                "challenge_id": challenge_id,
                "image": image_data_url,
                "expires_in": self.TTL,
                "epsilon": gen["epsilon"],
                "bot_blinded": bool(gen["blinded"]),
            }
        )

    def _sign_verification_token(
        self,
        site_key: str,
        challenge_id: str,
        epsilon: float,
        bot_blinded: bool,
    ) -> str:
        """Create a short-lived (60s) HMAC-SHA256 verification_token for server /api/siteverify."""
        payload = {
            "jti": secrets.token_urlsafe(12),
            "site_key": site_key,
            "challenge_id": challenge_id,
            "epsilon": float(epsilon),
            "bot_blinded": bool(bot_blinded),
            "exp": time.time() + self.TTL,
        }
        raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        body_b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
        sig = hmac.new(self.signing_key, body_b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{body_b64}.{sig}"

    def _decode_verification_token(self, token: str) -> tuple[dict[str, Any] | None, str | None]:
        """Verify HMAC signature, expiry, and single-use consumption of a verification_token."""
        if not token or "." not in token:
            return None, "invalid_verification_token"
        body_b64, sig = token.rsplit(".", 1)
        expected_sig = hmac.new(self.signing_key, body_b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None, "invalid_verification_token"

        padded = body_b64 + "=" * (-len(body_b64) % 4)
        try:
            payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        except Exception:
            return None, "invalid_verification_token"

        now = time.time()
        if now > float(payload.get("exp", 0.0)):
            return None, "verification_token_expired"

        jti = payload.get("jti", "")
        with self._token_lock:
            stale = [k for k, exp_ts in self._consumed_tokens.items() if exp_ts < now]
            for k in stale:
                del self._consumed_tokens[k]
            if not jti or jti in self._consumed_tokens:
                return None, "verification_token_already_used"
            self._consumed_tokens[jti] = float(payload["exp"])

        return payload, None

    def verify_payload(self, site_key: str, challenge_id: str, answer: str) -> tuple[dict[str, Any], int]:
        """Frontend verification using only public site_key, challenge_id, and answer."""
        if not site_key or not challenge_id:
            return {"ok": False, "success": False, "error": "missing_site_key_or_challenge"}, 400

        site = self.db.get_site(site_key)
        if not site:
            return {"ok": False, "success": False, "error": "invalid_site_key"}, 404

        if not self._origin_ok(site["domain"], is_demo=(site_key == config.DEMO_SITE_KEY)):
            return {"ok": False, "success": False, "error": "origin_not_allowed"}, 403

        row, err = self.db.consume_challenge_by_site(challenge_id=challenge_id, site_key=site_key)
        if err == "challenge_not_found_or_used":
            return {"ok": False, "success": False, "error": err}, 404
        if err == "site_key_mismatch":
            return {"ok": False, "success": False, "error": err}, 403

        now = time.time()
        expired = now > float(row["expires"])
        clean_answer = (answer or "").strip().upper()
        human_ok = (not expired) and bool(clean_answer) and (
            self.db.sha(clean_answer) == row["answer_hash"]
        )

        logged_token = clean_answer if human_ok else f"id:{challenge_id[:10]}"
        self.db.log_experiment(
            token=logged_token,
            epsilon=float(row["epsilon"]),
            ocr_output=row["ocr_output"],
            bot_blinded=int(row["blinded"]),
            human_ok=int(human_ok),
            site_key=row["site_key"],
        )

        resp: dict[str, Any] = {
            "ok": True,
            "success": human_ok,
            "expired": expired,
            "epsilon": float(row["epsilon"]),
            "bot_blinded": bool(row["blinded"]),
        }
        if human_ok:
            resp["verification_token"] = self._sign_verification_token(
                site_key=site_key,
                challenge_id=challenge_id,
                epsilon=float(row["epsilon"]),
                bot_blinded=bool(row["blinded"]),
            )
            resp["expires_in"] = self.TTL
        return resp, 200

    def verify(self):
        """Frontend endpoint verifying challenge_id + answer with public site_key (no secret_key)."""
        payload = request.get_json(silent=True) or request.form
        site_key = (payload.get("site_key") or "").strip()
        challenge_id = (payload.get("challenge_id") or "").strip()
        answer = (payload.get("answer") or "").strip()

        client_ip = request.remote_addr or "unknown"
        if self._limited(f"ver:{client_ip}"):
            return jsonify({"ok": False, "success": False, "error": "rate_limit_exceeded"}), 429

        body, status = self.verify_payload(site_key=site_key, challenge_id=challenge_id, answer=answer)
        return jsonify(body), status

    def siteverify_payload(self, secret_key: str, verification_token: str) -> tuple[dict[str, Any], int]:
        """Server-to-server verification of signed verification_token using private secret_key."""
        if not secret_key or not verification_token:
            return {"ok": False, "success": False, "error": "missing_secret_or_verification_token"}, 400

        payload, err = self._decode_verification_token(verification_token)
        if err or not payload:
            return {"ok": False, "success": False, "error": err or "invalid_verification_token"}, 400

        site = self.db.get_site(payload["site_key"])
        if not site or self.db.sha(secret_key) != site["secret_hash"]:
            return {"ok": False, "success": False, "error": "invalid_secret_key"}, 401

        return {
            "ok": True,
            "success": True,
            "site_key": payload["site_key"],
            "challenge_id": payload["challenge_id"],
            "epsilon": payload["epsilon"],
            "bot_blinded": payload["bot_blinded"],
        }, 200

    def siteverify(self):
        """Server-to-server endpoint called by customer backends with secret_key + verification_token."""
        payload = request.get_json(silent=True) or request.form
        secret_key = (payload.get("secret_key") or "").strip()
        verification_token = (payload.get("verification_token") or "").strip()

        client_ip = request.remote_addr or "unknown"
        if self._limited(f"sver:{client_ip}"):
            return jsonify({"ok": False, "success": False, "error": "rate_limit_exceeded"}), 429

        body, status = self.siteverify_payload(
            secret_key=secret_key,
            verification_token=verification_token,
        )
        return jsonify(body), status

    def health(self):
        """Service health and OCR availability check."""
        return jsonify(
            {
                "status": "ok",
                "tesseract_available": self.engine.tools.tesseract_available,
                "device": str(self.engine.device),
                "ttl": self.TTL,
                "rate_limit": f"{self.RATE}/{self.WINDOW}s",
            }
        )


class WebApp:
    """Flask web portal hosting the demo gate, owner registration, and analytics."""

    def __init__(self, pretrained: bool = True, db_path: str | None = None) -> None:
        self.app = Flask(__name__)
        self.app.wsgi_app = ProxyFix(self.app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)
        self.secret_key = os.environ.get("FLASK_SECRET_KEY", secrets.token_hex(24))
        self.app.secret_key = self.secret_key

        self.db = Database(db_path=db_path)
        self.db.init_db(seed_demo=True)

        self.tools = CaptchaTools()
        self.engine = AdverCapEngine(pretrained=pretrained, tools=self.tools)
        self.api = ApiService(db=self.db, engine=self.engine, signing_key=self.secret_key)
        self._bench_lock = threading.Lock()
        self._bench_state: dict[str, Any] = {
            "running": False,
            "completed": 0,
            "total": 0,
            "message": "",
            "error": "",
        }

        self._register_routes()

    def _register_routes(self) -> None:
        app = self.app

        @app.context_processor
        def inject_user():
            username = session.get("username")
            role = session.get("role")
            current_user = {"username": username, "role": role} if username and role else None
            return {"current_user": current_user}

        def require_roles(*allowed_roles: str):
            def decorator(fn):
                @wraps(fn)
                def wrapper(*args, **kwargs):
                    role = session.get("role")
                    if not role:
                        return redirect(url_for("login", next=request.path))
                    if role not in allowed_roles:
                        return render_template("forbidden.html"), 403
                    return fn(*args, **kwargs)
                return wrapper
            return decorator

        @app.after_request
        def add_cors_headers(response):
            if request.path.startswith("/api/"):
                origin = request.headers.get("Origin")
                response.headers["Access-Control-Allow-Origin"] = origin or "*"
                response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
                response.headers["Access-Control-Allow-Headers"] = "Content-Type"
                response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            elif request.path == "/static/widget.js":
                origin = request.headers.get("Origin")
                response.headers["Access-Control-Allow-Origin"] = origin or "*"
                response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
            return response

        @app.route("/api/generate", methods=["GET", "POST", "OPTIONS"])
        def api_generate():
            if request.method == "OPTIONS":
                return ("", 204)
            return self.api.generate()

        @app.route("/api/verify", methods=["POST", "OPTIONS"])
        def api_verify():
            if request.method == "OPTIONS":
                return ("", 204)
            return self.api.verify()

        @app.route("/api/siteverify", methods=["POST", "OPTIONS"])
        def api_siteverify():
            if request.method == "OPTIONS":
                return ("", 204)
            return self.api.siteverify()

        @app.route("/api/health", methods=["GET"])
        def api_health():
            return self.api.health()

        @app.route("/login", methods=["GET", "POST"])
        def login():
            return self.login()

        @app.route("/signup", methods=["GET", "POST"])
        def signup():
            return self.signup()

        @app.route("/logout", methods=["GET", "POST"])
        def logout():
            return self.logout()

        @app.route("/", methods=["GET", "POST"])
        @app.route("/gate", methods=["GET", "POST"])
        @require_roles("customer", "admin")
        def gate():
            return self.gate()

        @app.route("/register", methods=["GET", "POST"])
        @require_roles("customer", "admin")
        def register():
            return self.register()

        @app.route("/analytics", methods=["GET", "POST"])
        @require_roles("admin")
        def analytics():
            return self.analytics()

        @app.route("/analytics/benchmark-status", methods=["GET"])
        @require_roles("admin")
        def benchmark_status():
            with self._bench_lock:
                return jsonify(dict(self._bench_state))

        @app.route("/analytics/export/experiments.csv", methods=["GET"])
        @require_roles("admin")
        def export_experiments_csv():
            return self.export_experiments_csv()

        @app.route("/analytics/export/summary.csv", methods=["GET"])
        @require_roles("admin")
        def export_summary_csv():
            return self.export_summary_csv()

        @app.route("/analytics/export/chart/<filename>", methods=["GET"])
        @require_roles("admin")
        def export_chart(filename: str):
            return self.export_chart(filename)

        @app.route("/analytics/export/report_bundle.zip", methods=["GET"])
        @require_roles("admin")
        def export_report_bundle():
            return self.export_report_bundle()

        @app.route("/database", methods=["GET"])
        @require_roles("admin")
        def live_database():
            return self.live_database()

    @staticmethod
    def _safe_next_url(raw_next: str | None) -> str:
        """Allow only local relative paths for post-login redirect."""
        if raw_next and raw_next.startswith("/") and not raw_next.startswith("//"):
            return raw_next
        return url_for("gate")

    def login(self):
        """Portal login supporting Customer (Demo + Register) and Admin (all 3 pages)."""
        if session.get("role"):
            return redirect(url_for("gate"))

        error = None
        notice = session.pop("auth_notice", None)
        notice_kind = session.pop("auth_notice_kind", "success")
        next_url = request.args.get("next") or request.form.get("next") or ""
        if request.method == "POST":
            username = (request.form.get("username") or "").strip()
            password = request.form.get("password") or ""
            user = self.db.authenticate_user(username=username, password=password)
            if user:
                session.clear()
                session["username"] = user["username"]
                session["role"] = user["role"]
                target = self._safe_next_url(next_url)
                if user["role"] == "customer" and target.startswith("/analytics"):
                    target = url_for("gate")
                return redirect(target)
            error = "Invalid username/email or password."

        return render_template(
            "login.html",
            error=error,
            notice=notice,
            notice_kind=notice_kind,
            next_url=next_url,
        )

    def signup(self):
        """Customer self-registration with welcome/confirmation email delivery."""
        if session.get("role"):
            return redirect(url_for("gate"))

        error = None
        form_data = {"username": "", "email": ""}
        if request.method == "POST":
            username = (request.form.get("username") or "").strip()
            email = (request.form.get("email") or "").strip()
            password = request.form.get("password") or ""
            confirm = request.form.get("confirm_password") or ""
            form_data = {"username": username, "email": email}

            if len(username) < 3:
                error = "Username must be at least 3 characters."
            elif "@" not in email or "." not in email.split("@")[-1]:
                error = "Please enter a valid email address."
            elif len(password) < 6:
                error = "Password must be at least 6 characters."
            elif password != confirm:
                error = "Passwords do not match."
            else:
                try:
                    created = self.db.create_customer(
                        username=username,
                        email=email,
                        password=password,
                    )
                except ValueError as exc:
                    error = str(exc)
                else:
                    mail_res = send_welcome_email(
                        to_email=created["email"],
                        username=created["username"],
                        login_url=url_for("login", _external=True),
                        db=self.db,
                    )
                    session["auth_notice"] = mail_res["message"]
                    session["auth_notice_kind"] = (
                        "success" if mail_res["status"] != "failed" else "warning"
                    )
                    return redirect(url_for("login"))

        return render_template(
            "signup.html",
            error=error,
            form_data=form_data,
            smtp_ready=smtp_configured(),
        )

    def logout(self):
        """Clear active login session and return to login screen."""
        session.clear()
        return redirect(url_for("login"))

    def gate(self):
        """Demo customer signup page protected by the AdverCAP JS widget + server siteverify."""
        result = None
        submitted_user = ""
        if request.method == "POST":
            submitted_user = (request.form.get("username") or "").strip()
            verification_token = (request.form.get("advercap_verification_token") or "").strip()
            result, _ = self.api.siteverify_payload(
                secret_key=config.DEMO_SECRET_KEY,
                verification_token=verification_token,
            )

        return render_template(
            "gate.html",
            site_key=config.DEMO_SITE_KEY,
            result=result,
            submitted_user=submitted_user,
            tesseract_ok=self.tools.tesseract_available,
        )

    def register(self):
        """Website Owner portal to register domains and obtain integration snippets."""
        created_site = None
        error = None
        if request.method == "POST":
            name = (request.form.get("name") or "").strip()
            domain = (request.form.get("domain") or "").strip()
            if not name or not domain:
                error = "Both Website Name and Allowed Domain(s) are required."
            else:
                created_site = self.db.register_site(name=name, domain=domain)

        sites = self.db.list_sites()
        server_origin = request.host_url.rstrip("/")
        return render_template(
            "register.html",
            created_site=created_site,
            error=error,
            sites=sites,
            server_origin=server_origin,
        )

    @staticmethod
    def _build_analytics_frames(rows: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (raw_experiments_df, per_epsilon_summary_df) from experiment rows."""
        df = pd.DataFrame(rows)
        grouped = (
            df.groupby("epsilon", as_index=False)
            .agg(
                trials=("id", "count"),
                bot_failure_rate=("bot_blinded", lambda s: round(float(s.mean() * 100.0), 2)),
                human_validation_rate=("human_ok", lambda s: round(float(s.mean() * 100.0), 2)),
            )
            .sort_values("epsilon")
        )
        return df, grouped

    @staticmethod
    def _rows_to_csv_bytes(rows: list[dict[str, Any]], fieldnames: list[str]) -> bytes:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
        return buf.getvalue().encode("utf-8")

    def _start_benchmark_job(self, samples: int) -> bool:
        """Launch MI-FGSM + EoT benchmark in a background thread so HTTP never times out."""
        with self._bench_lock:
            if self._bench_state["running"]:
                return False
            total = samples * len(config.BENCHMARK_EPSILONS)
            self._bench_state.update(
                {
                    "running": True,
                    "completed": 0,
                    "total": total,
                    "message": f"Running {total} MI-FGSM + EoT trials ({samples}/ε)...",
                    "error": "",
                }
            )

        def _worker() -> None:
            def _progress(done: int, tot: int) -> None:
                with self._bench_lock:
                    self._bench_state["completed"] = done
                    self._bench_state["total"] = tot

            try:
                summary = run_benchmark(
                    samples_per_eps=samples,
                    epsilons=list(config.BENCHMARK_EPSILONS),
                    db=self.db,
                    engine=self.engine,
                    progress_cb=_progress,
                )
                with self._bench_lock:
                    self._bench_state.update(
                        {
                            "running": False,
                            "completed": summary["total_trials"],
                            "total": summary["total_trials"],
                            "message": (
                                f"Completed {summary['total_trials']} OCR benchmark trials across "
                                f"{len(summary['epsilons'])} epsilon values."
                            ),
                            "error": "",
                        }
                    )
            except Exception as exc:
                with self._bench_lock:
                    self._bench_state.update(
                        {
                            "running": False,
                            "error": str(exc),
                            "message": f"Benchmark error: {exc}",
                        }
                    )

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def analytics(self):
        """Analytics dashboard showing bot failure rate, human validation rate, and plots."""
        benchmark_msg = None
        if request.method == "POST" and request.form.get("action") == "run_benchmark":
            samples = int(request.form.get("samples") or config.BENCHMARK_SAMPLES)
            samples = max(1, min(samples, 100))
            if not self.tools.tesseract_available:
                benchmark_msg = "Benchmark error: Tesseract OCR executable not found."
            elif self._start_benchmark_job(samples):
                benchmark_msg = (
                    f"Started {samples * len(config.BENCHMARK_EPSILONS)} MI-FGSM + EoT trials "
                    f"({samples} per epsilon) in background..."
                )
            else:
                benchmark_msg = "A benchmark run is already in progress."

        rows = self.db.fetch_experiments(limit=2000)
        stats = {
            "total": len(rows),
            "bot_failure_rate": 0.0,
            "human_validation_rate": 0.0,
            "avg_epsilon": 0.0,
            "by_epsilon": [],
        }

        chart_files = []
        if rows:
            df, grouped = self._build_analytics_frames(rows)
            stats["bot_failure_rate"] = round(float(df["bot_blinded"].mean() * 100.0), 2)
            stats["human_validation_rate"] = round(float(df["human_ok"].mean() * 100.0), 2)
            stats["avg_epsilon"] = round(float(df["epsilon"].mean()), 4)
            stats["by_epsilon"] = grouped.to_dict(orient="records")
            chart_files = generate_charts(df, out_dir=config.CHARTS_DIR)

        with self._bench_lock:
            bench_state = dict(self._bench_state)

        return render_template(
            "analytics.html",
            stats=stats,
            recent_rows=rows[:20],
            email_logs=self.db.fetch_email_logs(limit=15),
            chart_files=chart_files,
            benchmark_msg=benchmark_msg or bench_state.get("message"),
            bench_state=bench_state,
            default_samples=config.BENCHMARK_SAMPLES,
            tesseract_ok=self.tools.tesseract_available,
        )

    def export_experiments_csv(self):
        """Download full experiments table as CSV."""
        rows = self.db.fetch_experiments(limit=5000)
        cols = ["id", "token", "epsilon", "ocr_output", "bot_blinded", "human_ok", "site_key", "ts"]
        data = self._rows_to_csv_bytes(rows, cols)
        return Response(
            data,
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=advercap_experiments.csv"},
        )

    def export_summary_csv(self):
        """Download per-epsilon summary metrics as CSV."""
        rows = self.db.fetch_experiments(limit=5000)
        cols = ["epsilon", "trials", "bot_failure_rate", "human_validation_rate"]
        summary_rows: list[dict[str, Any]] = []
        if rows:
            _, grouped = self._build_analytics_frames(rows)
            summary_rows = grouped.to_dict(orient="records")
        data = self._rows_to_csv_bytes(summary_rows, cols)
        return Response(
            data,
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=advercap_epsilon_summary.csv"},
        )

    def export_chart(self, filename: str):
        """Download an analytics chart PNG as an attachment."""
        allowed = {"security_vs_usability.png", "bot_failure_by_epsilon.png"}
        if filename not in allowed:
            return jsonify({"error": "chart_not_found"}), 404

        chart_path = os.path.join(config.CHARTS_DIR, filename)
        if not os.path.isfile(chart_path):
            rows = self.db.fetch_experiments(limit=2000)
            if not rows:
                return jsonify({"error": "no_experiment_data"}), 404
            df, _ = self._build_analytics_frames(rows)
            generate_charts(df, out_dir=config.CHARTS_DIR)

        return send_from_directory(
            config.CHARTS_DIR,
            filename,
            as_attachment=True,
            download_name=filename,
        )

    def export_report_bundle(self):
        """Download both CSV tables and generated PNG charts together in one ZIP."""
        rows = self.db.fetch_experiments(limit=5000)
        exp_cols = ["id", "token", "epsilon", "ocr_output", "bot_blinded", "human_ok", "site_key", "ts"]
        sum_cols = ["epsilon", "trials", "bot_failure_rate", "human_validation_rate"]

        summary_rows: list[dict[str, Any]] = []
        chart_files: list[str] = []
        if rows:
            df, grouped = self._build_analytics_frames(rows)
            summary_rows = grouped.to_dict(orient="records")
            chart_files = generate_charts(df, out_dir=config.CHARTS_DIR)

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("advercap_experiments.csv", self._rows_to_csv_bytes(rows, exp_cols))
            zf.writestr("advercap_epsilon_summary.csv", self._rows_to_csv_bytes(summary_rows, sum_cols))
            for fname in chart_files:
                fpath = os.path.join(config.CHARTS_DIR, fname)
                if os.path.isfile(fpath):
                    zf.write(fpath, arcname=fname)
        buf.seek(0)

        return Response(
            buf.getvalue(),
            mimetype="application/zip",
            headers={"Content-Disposition": "attachment; filename=advercap_report_bundle.zip"},
        )

    def live_database(self):
        """Admin-only live SQLite inspector showing all tables and rows in database.db."""
        snapshot = self.db.get_live_snapshot(row_limit=50)
        return render_template("database.html", snapshot=snapshot)


def create_app(pretrained: bool = True, db_path: str | None = None) -> Flask:
    """Application factory for running or testing AdverCAP."""
    return WebApp(pretrained=pretrained, db_path=db_path).app


if __name__ == "__main__":
    web_app = create_app(pretrained=True)
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "127.0.0.1")
    debug = os.environ.get("FLASK_DEBUG", "true").lower() in ("1", "true", "yes")
    web_app.run(host=host, port=port, debug=debug)
