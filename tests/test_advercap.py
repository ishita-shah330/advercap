"""Automated tests for AdverCAP core modules and Flask API."""

from __future__ import annotations

import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from database import Database
from app import WebApp


@pytest.fixture(scope="module")
def shared_webapp(tmp_path_factory):
    db_file = tmp_path_factory.mktemp("advercap") / "test_shared.db"
    webapp = WebApp(pretrained=False, db_path=str(db_file))
    webapp.app.config["TESTING"] = True
    return webapp


@pytest.fixture()
def webapp(shared_webapp):
    # Reset tables & rate limiter state cleanly for each test
    with shared_webapp.db._tx() as conn:
        conn.execute("DELETE FROM experiments")
        conn.execute("DELETE FROM challenges")
        conn.execute("DELETE FROM email_logs")
        conn.execute("DELETE FROM sites WHERE site_key != ?", (config.DEMO_SITE_KEY,))
        conn.execute(
            "DELETE FROM users WHERE username NOT IN (?, ?)",
            (config.DEFAULT_CUSTOMER_USER, config.DEFAULT_ADMIN_USER),
        )
    shared_webapp.api._hits.clear()
    shared_webapp.api.RATE = config.RATE
    return shared_webapp


def test_database_schema_and_pop(tmp_path):
    db_path = tmp_path / "unit.db"
    db = Database(db_path=str(db_path))
    db.init_db(seed_demo=True)

    demo = db.get_site(config.DEMO_SITE_KEY)
    assert demo is not None
    assert demo["secret_hash"] == db.sha(config.DEMO_SECRET_KEY)

    db.save_challenge(
        challenge_id="ch_1",
        token="AB23C",
        site_key=config.DEMO_SITE_KEY,
        epsilon=0.08,
        ocr_output="AB2BC",
        blinded=1,
        expires=time.time() + 120,
    )
    popped = db.pop_challenge("ch_1")
    assert popped is not None
    assert popped["answer_hash"] == db.sha("AB23C")
    # One-time use: second pop returns None
    assert db.pop_challenge("ch_1") is None


def test_fgsm_perturbation_changes_pixels(webapp):
    import numpy as np

    tools = webapp.tools
    base = tools.render("K7M4P")
    eps = config.DEFAULT_EPSILON
    adv = webapp.engine.mi_fgsm(base, eps, steps=10, decay=1.0, eot_samples=2)
    assert adv.size == (tools.W, tools.H)
    assert tools.psnr(base, adv) < 99.0

    # Verify MI-FGSM L-inf bound avoids full 0/255 saturation clipping
    diff = np.abs(np.asarray(adv, dtype=np.float32) - np.asarray(base, dtype=np.float32)) / 255.0
    assert float(diff.max()) <= eps + (1.5 / 255.0)


def test_animated_webp_stroke_split_and_luminance(webapp):
    import numpy as np

    tools = webapp.tools
    bg, fg_layer, _ = tools.render_layers("F47QK")
    # Background luminance stays in mid-tone equalized band rather than bright 245 white
    bg_arr = np.asarray(bg, dtype=np.float32)
    lum = 0.299 * bg_arr[..., 0] + 0.587 * bg_arr[..., 1] + 0.114 * bg_arr[..., 2]
    assert 95.0 <= float(lum.mean()) <= 155.0

    # Verify each of the 3 frames renders overlapping 2-of-3 phases (~66.7%) while union is 100%
    fg_alpha = np.asarray(fg_layer)[..., 3] > 20
    fg_total = int(fg_alpha.sum())
    assert fg_total > 0
    covered = np.zeros_like(fg_alpha, dtype=bool)
    for phase in range(3):
        hatched = tools._apply_diagonal_hatch(fg_layer, phase=phase)
        frame_alpha = np.asarray(hatched)[..., 3] > 20
        ratio = float(frame_alpha.sum()) / float(fg_total)
        assert 0.60 <= ratio <= 0.72
        covered |= frame_alpha
    assert int(covered.sum()) == fg_total

    comp = bg.convert("RGBA")
    comp.alpha_composite(tools._apply_diagonal_hatch(fg_layer, phase=0))
    base_img = comp.convert("RGB")
    adv_img = webapp.engine.mi_fgsm(base_img, config.DEFAULT_EPSILON, steps=4, eot_samples=1)
    frames = tools.build_animated_frames(bg, fg_layer, base_img, adv_img, num_frames=3)
    assert len(frames) == 3
    data_url = tools.encode_image_data_url(adv_img, frames=frames)
    assert data_url.startswith("data:image/webp;base64,")


def test_api_generate_and_verify_flow(webapp, monkeypatch):
    monkeypatch.setattr(webapp.tools, "ocr", lambda _img: "WRONG")
    monkeypatch.setattr(webapp.tools, "new_token", lambda n=5: "W9X4K")

    client = webapp.app.test_client()

    # 1. Health check
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.get_json()["status"] == "ok"

    # 2. Generate CAPTCHA (never exposes answer token, seed, or secret_key; 60s TTL)
    gen_res = client.post("/api/generate", json={"site_key": config.DEMO_SITE_KEY})
    assert gen_res.status_code == 200
    assert "no-store" in gen_res.headers.get("Cache-Control", "")
    gen_json = gen_res.get_json()
    assert gen_json["ok"] is True
    assert gen_json["expires_in"] == 60
    assert gen_json["image"].startswith(("data:image/webp;base64,", "data:image/png;base64,"))
    assert gen_json["bot_blinded"] is True
    assert "W9X4K" not in gen_res.get_data(as_text=True)
    assert config.DEMO_SECRET_KEY not in gen_res.get_data(as_text=True)
    challenge_id = gen_json["challenge_id"]

    # 3. Frontend /api/verify with wrong site_key is rejected without consuming challenge
    bad_site = client.post(
        "/api/verify",
        json={
            "site_key": "wrong_site",
            "challenge_id": challenge_id,
            "answer": "W9X4K",
        },
    )
    assert bad_site.status_code == 404

    # 4. Frontend /api/verify with public site_key + answer returns signed verification_token
    ver_res = client.post(
        "/api/verify",
        json={
            "site_key": config.DEMO_SITE_KEY,
            "challenge_id": challenge_id,
            "answer": "w9x4k",
        },
    )
    assert ver_res.status_code == 200
    ver_json = ver_res.get_json()
    assert ver_json["success"] is True
    v_token = ver_json["verification_token"]
    assert v_token
    assert config.DEMO_SECRET_KEY not in ver_res.get_data(as_text=True)

    # 5. Replay attack on /api/verify fails because challenge was deleted
    replay = client.post(
        "/api/verify",
        json={
            "site_key": config.DEMO_SITE_KEY,
            "challenge_id": challenge_id,
            "answer": "W9X4K",
        },
    )
    assert replay.status_code == 404

    # 6. Server-to-server /api/siteverify rejects wrong secret_key with 401
    # (Use a fresh challenge so we also verify single-use token replay protection)
    gen2 = client.post("/api/generate", json={"site_key": config.DEMO_SITE_KEY}).get_json()
    v2_token = client.post(
        "/api/verify",
        json={"site_key": config.DEMO_SITE_KEY, "challenge_id": gen2["challenge_id"], "answer": "W9X4K"},
    ).get_json()["verification_token"]

    bad_sec = client.post(
        "/api/siteverify",
        json={"secret_key": "wrong_secret", "verification_token": v2_token},
    )
    assert bad_sec.status_code == 401

    # 7. Valid /api/siteverify succeeds, and token replay is rejected
    sv_ok = client.post(
        "/api/siteverify",
        json={"secret_key": config.DEMO_SECRET_KEY, "verification_token": v_token},
    )
    assert sv_ok.status_code == 200
    assert sv_ok.get_json()["success"] is True
    sv_replay = client.post(
        "/api/siteverify",
        json={"secret_key": config.DEMO_SECRET_KEY, "verification_token": v_token},
    )
    assert sv_replay.status_code == 400

    # 8. Demo Gate HTML never exposes DEMO_SECRET_KEY and accepts valid verification_token
    _login(client, config.DEFAULT_CUSTOMER_USER, config.DEFAULT_CUSTOMER_PASS)
    gate_html = client.get("/gate").get_data(as_text=True)
    assert config.DEMO_SECRET_KEY not in gate_html

    gen3 = client.post("/api/generate", json={"site_key": config.DEMO_SITE_KEY}).get_json()
    v3_token = client.post(
        "/api/verify",
        json={"site_key": config.DEMO_SITE_KEY, "challenge_id": gen3["challenge_id"], "answer": "W9X4K"},
    ).get_json()["verification_token"]
    gate_post = client.post(
        "/gate",
        data={
            "username": "ishita_demo",
            "email": "ishita@example.com",
            "advercap_verification_token": v3_token,
        },
    )
    assert gate_post.status_code == 200
    assert b"Human Verified!" in gate_post.data

    # 9. Experiments were logged to SQLite
    exps = webapp.db.fetch_experiments()
    assert len(exps) == 3
    assert all(e["human_ok"] == 1 and e["bot_blinded"] == 1 for e in exps)


def _login(client, username: str, password: str):
    return client.post(
        "/login",
        data={"username": username, "password": password},
        follow_redirects=False,
    )


def test_origin_check_and_site_registration(webapp):
    client = webapp.app.test_client()
    assert _login(client, config.DEFAULT_CUSTOMER_USER, config.DEFAULT_CUSTOMER_PASS).status_code == 302

    # Register a site restricted to example.com
    reg = client.post(
        "/register",
        data={"name": "Example App", "domain": "example.com"},
    )
    assert reg.status_code == 200
    sites = webapp.db.list_sites()
    example_site = next(s for s in sites if s["name"] == "Example App")

    # Request from disallowed origin returns 403
    blocked = client.post(
        "/api/generate",
        json={"site_key": example_site["site_key"]},
        headers={"Origin": "https://evil.test"},
    )
    assert blocked.status_code == 403


def test_rate_limiter(webapp, monkeypatch):
    monkeypatch.setattr(webapp.tools, "ocr", lambda _img: "FOOLED")
    client = webapp.app.test_client()
    webapp.api.RATE = 2

    assert client.post("/api/generate", json={"site_key": config.DEMO_SITE_KEY}).status_code == 200
    assert client.post("/api/generate", json={"site_key": config.DEMO_SITE_KEY}).status_code == 200
    third = client.post("/api/generate", json={"site_key": config.DEMO_SITE_KEY})
    assert third.status_code == 429


def test_role_based_login_access(webapp):
    client = webapp.app.test_client()

    # Unauthenticated portal routes redirect to /login
    for path in ("/", "/gate", "/register", "/analytics"):
        resp = client.get(path)
        assert resp.status_code == 302
        assert "/login" in resp.headers["Location"]

    # Invalid login stays on /login with error message
    bad = client.post("/login", data={"username": "customer", "password": "wrong"})
    assert bad.status_code == 200
    assert b"Invalid username/email or password" in bad.data

    # Customer login: allowed /gate and /register, blocked on /analytics (403), analytics link hidden
    cust_login = _login(client, config.DEFAULT_CUSTOMER_USER, config.DEFAULT_CUSTOMER_PASS)
    assert cust_login.status_code == 302
    gate_resp = client.get("/gate")
    assert gate_resp.status_code == 200
    assert b"Register Site" in gate_resp.data
    assert b"/analytics" not in gate_resp.data
    assert client.get("/register").status_code == 200
    assert client.get("/analytics").status_code == 403
    assert client.get("/database").status_code == 403

    # Logout clears session
    assert client.get("/logout").status_code == 302
    assert client.get("/gate").status_code == 302

    # Admin login: allowed all pages (/gate, /register, /analytics, /database)
    admin_login = _login(client, config.DEFAULT_ADMIN_USER, config.DEFAULT_ADMIN_PASS)
    assert admin_login.status_code == 302
    admin_gate = client.get("/gate")
    assert admin_gate.status_code == 200
    assert b"/analytics" in admin_gate.data
    assert b"/database" in admin_gate.data
    assert client.get("/register").status_code == 200
    assert client.get("/analytics").status_code == 200
    db_page = client.get("/database")
    assert db_page.status_code == 200
    for tbl in (b"sites", b"challenges", b"experiments", b"users", b"email_logs"):
        assert tbl in db_page.data


def test_customer_signup_and_email_delivery(webapp, monkeypatch):
    sent_messages = []

    class DummySMTP:
        def __init__(self, host, port, timeout=15):
            self.host = host
            self.port = port

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def starttls(self, context=None):
            pass

        def login(self, user, password):
            pass

        def send_message(self, msg):
            sent_messages.append(msg)

    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "bot@example.com")
    monkeypatch.setenv("SMTP_PASS", "app-secret")
    monkeypatch.setattr("smtplib.SMTP", DummySMTP)

    client = webapp.app.test_client()

    # Mismatched passwords rejected
    bad_pw = client.post(
        "/signup",
        data={
            "username": "newcust",
            "email": "newcust@example.com",
            "password": "secret123",
            "confirm_password": "different",
        },
    )
    assert bad_pw.status_code == 200
    assert b"Passwords do not match" in bad_pw.data

    # Valid signup creates customer account, sends email, logs to email_logs, redirects to /login
    ok = client.post(
        "/signup",
        data={
            "username": "newcust",
            "email": "NewCust@Example.com",
            "password": "secret123",
            "confirm_password": "secret123",
        },
        follow_redirects=True,
    )
    assert ok.status_code == 200
    assert b"Confirmation email sent to newcust@example.com" in ok.data
    assert len(sent_messages) == 1
    assert sent_messages[0]["To"] == "newcust@example.com"

    logs = webapp.db.fetch_email_logs()
    assert len(logs) == 1
    assert logs[0]["status"] == "sent"
    assert logs[0]["recipient"] == "newcust@example.com"

    # New customer can log in using their email address and sees Demo + Register (no Analytics)
    login_resp = _login(client, "newcust@example.com", "secret123")
    assert login_resp.status_code == 302
    assert client.get("/gate").status_code == 200
    assert client.get("/register").status_code == 200
    assert client.get("/analytics").status_code == 403


def test_analytics_csv_and_chart_exports(webapp):
    import io
    import zipfile

    webapp.db.log_experiment("AB12C", 0.0, "AB12C", 0, 1, config.DEMO_SITE_KEY)
    webapp.db.log_experiment("XY98Z", 0.12, "X7982", 1, 1, config.DEMO_SITE_KEY)

    client = webapp.app.test_client()

    # Customer cannot access exports (403)
    assert _login(client, config.DEFAULT_CUSTOMER_USER, config.DEFAULT_CUSTOMER_PASS).status_code == 302
    assert client.get("/analytics/export/experiments.csv").status_code == 403
    assert client.get("/analytics/export/summary.csv").status_code == 403
    assert client.get("/analytics/export/chart/security_vs_usability.png").status_code == 403
    assert client.get("/analytics/export/report_bundle.zip").status_code == 403
    client.get("/logout")

    # Admin can download CSVs, PNG charts, and ZIP bundle
    assert _login(client, config.DEFAULT_ADMIN_USER, config.DEFAULT_ADMIN_PASS).status_code == 302
    assert client.get("/analytics").status_code == 200

    exp_csv = client.get("/analytics/export/experiments.csv")
    assert exp_csv.status_code == 200
    assert "text/csv" in exp_csv.content_type
    assert b"AB12C" in exp_csv.data
    assert b"XY98Z" in exp_csv.data

    sum_csv = client.get("/analytics/export/summary.csv")
    assert sum_csv.status_code == 200
    assert b"epsilon,trials,bot_failure_rate,human_validation_rate" in sum_csv.data
    assert b"0.12,1,100.0,100.0" in sum_csv.data

    chart_png = client.get("/analytics/export/chart/security_vs_usability.png")
    assert chart_png.status_code == 200
    assert chart_png.data.startswith(b"\x89PNG")

    assert client.get("/analytics/export/chart/../../secret.txt").status_code == 404

    bundle = client.get("/analytics/export/report_bundle.zip")
    assert bundle.status_code == 200
    with zipfile.ZipFile(io.BytesIO(bundle.data)) as zf:
        names = set(zf.namelist())
        assert {
            "advercap_experiments.csv",
            "advercap_epsilon_summary.csv",
            "security_vs_usability.png",
            "bot_failure_by_epsilon.png",
        }.issubset(names)


def test_postgres_url_detection_and_placeholder_translation(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgres://user:secret@ep-demo.neon.tech/neondb?sslmode=require")
    pg_db = Database()
    assert pg_db.is_postgres is True
    assert pg_db.db_url.startswith("postgresql://")

    captured = []

    class FakeConn:
        def execute(self, sql, params=()):
            captured.append((sql, params))
            return None

    pg_db._exec(FakeConn(), "SELECT * FROM sites WHERE site_key = ? AND name = ?", ("k1", "n1"))
    assert captured == [("SELECT * FROM sites WHERE site_key = %s AND name = %s", ("k1", "n1"))]

    # Explicit db_path still uses isolated SQLite even when DATABASE_URL is set
    local_db = Database(db_path=str(tmp_path / "local.db"))
    assert local_db.is_postgres is False
    local_db.init_db(seed_demo=True)
    snap = local_db.get_live_snapshot()
    assert snap["engine"] == "SQLite 3"
    assert len(snap["tables"]) == 5


def test_benchmark_defaults_and_ttl_expiry(webapp, monkeypatch):
    assert config.TTL == 60
    assert config.DEFAULT_EPSILON == 0.045
    assert config.BENCHMARK_SAMPLES == 50
    assert config.BENCHMARK_EPSILONS == [0.0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]

    # Verify ambiguous look-alike glyphs are excluded from generated tokens
    for _ in range(40):
        tok = webapp.tools.new_token()
        assert len(tok) == config.TOKEN_LEN
        assert set(tok).issubset(set(config.CHARSET))
        assert set(tok).isdisjoint(set("0O1IL8B"))

    monkeypatch.setattr(webapp.tools, "ocr", lambda _img: "FOOLED")
    monkeypatch.setattr(webapp.tools, "new_token", lambda n=5: "K9P2M")

    # Save an already-expired challenge and ensure verify rejects and deletes it after 1 attempt
    webapp.db.save_challenge(
        challenge_id="expired_ch",
        token="K9P2M",
        site_key=config.DEMO_SITE_KEY,
        epsilon=0.045,
        ocr_output="FOOLED",
        blinded=1,
        expires=time.time() - 1.0,
    )
    client = webapp.app.test_client()
    exp_resp = client.post(
        "/api/verify",
        json={"site_key": config.DEMO_SITE_KEY, "challenge_id": "expired_ch", "answer": "K9P2M"},
    )
    assert exp_resp.status_code == 200
    exp_json = exp_resp.get_json()
    assert exp_json["success"] is False
    assert exp_json["expired"] is True
    assert "verification_token" not in exp_json
    # Second attempt is immediately invalidated
    assert (
        client.post(
            "/api/verify",
            json={"site_key": config.DEMO_SITE_KEY, "challenge_id": "expired_ch", "answer": "K9P2M"},
        ).status_code
        == 404
    )


def test_https_webhook_email_delivery(webapp, monkeypatch):
    posted = []

    def fake_post_json(url, payload, headers=None):
        posted.append((url, payload))
        return 200, '{"ok": true}'

    monkeypatch.setenv("EMAIL_WEBHOOK_URL", "https://script.google.com/macros/s/test/exec")
    monkeypatch.setenv("EMAIL_WEBHOOK_SECRET", "my_secret")
    monkeypatch.setattr("mailer._post_json", fake_post_json)

    client = webapp.app.test_client()
    ok = client.post(
        "/signup",
        data={
            "username": "webuser",
            "email": "webuser@example.com",
            "password": "secret123",
            "confirm_password": "secret123",
        },
        follow_redirects=True,
    )
    assert ok.status_code == 200
    assert b"Confirmation email sent to webuser@example.com" in ok.data
    assert len(posted) == 1
    assert posted[0][1]["to"] == "webuser@example.com"
    assert posted[0][1]["secret"] == "my_secret"
