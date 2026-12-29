"""Email delivery helper supporting HTTPS relays (for Render Free) and SMTP."""

from __future__ import annotations

from email.message import EmailMessage
from email.utils import parseaddr
import json
import os
import smtplib
import ssl
from typing import Any
from urllib import error as url_error
from urllib import request as url_request

import config
from database import Database


def smtp_configured() -> bool:
    """Return True when an HTTPS email relay (Webhook/Brevo) or SMTP credentials are set."""
    if os.environ.get("EMAIL_WEBHOOK_URL", "").strip():
        return True
    if os.environ.get("BREVO_API_KEY", "").strip():
        return True
    host = os.environ.get("SMTP_HOST", config.SMTP_HOST).strip()
    user = os.environ.get("SMTP_USER", config.SMTP_USER).strip()
    password = os.environ.get("SMTP_PASS", config.SMTP_PASS).strip()
    return bool(host and user and password)


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> tuple[int, str]:
    """Send an HTTPS JSON POST request using stdlib urllib (port 443)."""
    data = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = url_request.Request(url, data=data, headers=req_headers, method="POST")
    try:
        with url_request.urlopen(req, timeout=15) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except url_error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body[:200]}") from exc


def _send_via_webhook(
    webhook_url: str,
    to_email: str,
    subject: str,
    text_body: str,
    html_body: str,
) -> None:
    payload: dict[str, Any] = {
        "to": to_email,
        "subject": subject,
        "text": text_body,
        "html": html_body,
    }
    secret = os.environ.get("EMAIL_WEBHOOK_SECRET", "").strip()
    if secret:
        payload["secret"] = secret
    status, body = _post_json(webhook_url, payload)
    if status >= 400:
        raise RuntimeError(f"Webhook returned HTTP {status}: {body[:200]}")


def _send_via_brevo(
    api_key: str,
    sender: str,
    to_email: str,
    subject: str,
    text_body: str,
    html_body: str,
) -> None:
    sender_name, sender_email = parseaddr(sender)
    if not sender_email:
        sender_email = os.environ.get("SMTP_USER", config.SMTP_USER).strip()
    if not sender_email:
        raise RuntimeError("Set SMTP_FROM or SMTP_USER to your verified Brevo sender email.")

    payload = {
        "sender": {"name": sender_name or "AdverCAP Security", "email": sender_email},
        "to": [{"email": to_email}],
        "subject": subject,
        "textContent": text_body,
        "htmlContent": html_body,
    }
    _post_json(
        "https://api.brevo.com/v3/smtp/email",
        payload,
        headers={"api-key": api_key},
    )


def send_welcome_email(
    to_email: str,
    username: str,
    login_url: str,
    db: Database | None = None,
) -> dict[str, Any]:
    """Send a welcome/confirmation email via HTTPS relay or SMTP and log to SQLite."""
    webhook_url = os.environ.get("EMAIL_WEBHOOK_URL", "").strip()
    brevo_key = os.environ.get("BREVO_API_KEY", "").strip()

    host = os.environ.get("SMTP_HOST", config.SMTP_HOST).strip()
    port = int(os.environ.get("SMTP_PORT", str(config.SMTP_PORT)))
    user = os.environ.get("SMTP_USER", config.SMTP_USER).strip()
    password = os.environ.get("SMTP_PASS", config.SMTP_PASS).strip()
    sender = os.environ.get("SMTP_FROM", user or config.SMTP_FROM).strip()
    use_tls = os.environ.get("SMTP_USE_TLS", str(config.SMTP_USE_TLS)).lower() in ("1", "true", "yes")

    subject = "Welcome to AdverCAP — Your Customer Account is Ready"
    text_body = (
        f"Hello {username},\n\n"
        "Thank you for signing up for AdverCAP (Adversarial CAPTCHA Generator for AI-Based Bot Defense).\n\n"
        f"Account Details:\n"
        f"  Username: {username}\n"
        f"  Email:    {to_email}\n"
        f"  Role:     Customer (Demo Gate & Site Registration access)\n\n"
        f"You can now sign in at:\n  {login_url}\n\n"
        "Once signed in, go to 'Register Site & Integrate' to generate your site_key and secret_key.\n\n"
        "— AdverCAP Security Team"
    )
    html_body = f"""
    <html>
      <body style="font-family:Segoe UI,Arial,sans-serif;background:#0f172a;color:#f1f5f9;padding:24px;">
        <div style="max-width:560px;margin:0 auto;background:#1e293b;border:1px solid #334155;border-radius:10px;padding:24px;">
          <h2 style="margin-top:0;color:#38bdf8;">Welcome to AdverCAP, {username}!</h2>
          <p>Your <strong>Customer</strong> account has been created successfully.</p>
          <ul style="line-height:1.7;">
            <li><strong>Username:</strong> {username}</li>
            <li><strong>Email:</strong> {to_email}</li>
            <li><strong>Access:</strong> Demo Gate &amp; Register Site &amp; Integrate</li>
          </ul>
          <p style="margin:20px 0;">
            <a href="{login_url}" style="background:#38bdf8;color:#082f49;padding:10px 18px;border-radius:6px;text-decoration:none;font-weight:bold;">
              Sign In to AdverCAP
            </a>
          </p>
          <p style="color:#94a3b8;font-size:12px;">AdverCAP — Adversarial CAPTCHA Generator for AI-Based Bot Defense</p>
        </div>
      </body>
    </html>
    """

    if not (webhook_url or brevo_key or (host and user and password)):
        if db is not None:
            db.log_email(
                recipient=to_email,
                subject=subject,
                body=text_body,
                status="simulated",
                error="No EMAIL_WEBHOOK_URL, BREVO_API_KEY, or SMTP credentials configured",
            )
        return {
            "sent": False,
            "status": "simulated",
            "message": (
                f"Account created for {username}. Confirmation email logged in database "
                "(configure EMAIL_WEBHOOK_URL, BREVO_API_KEY, or SMTP credentials to deliver to real inboxes)."
            ),
        }

    try:
        if webhook_url:
            _send_via_webhook(webhook_url, to_email, subject, text_body, html_body)
        elif brevo_key:
            _send_via_brevo(brevo_key, sender, to_email, subject, text_body, html_body)
        else:
            msg = EmailMessage()
            msg["Subject"] = subject
            msg["From"] = sender
            msg["To"] = to_email
            msg.set_content(text_body)
            msg.add_alternative(html_body, subtype="html")

            context = ssl.create_default_context()
            if port == 465:
                with smtplib.SMTP_SSL(host, port, timeout=15, context=context) as server:
                    server.login(user, password)
                    server.send_message(msg)
            else:
                with smtplib.SMTP(host, port, timeout=15) as server:
                    if use_tls:
                        server.starttls(context=context)
                    server.login(user, password)
                    server.send_message(msg)

        if db is not None:
            db.log_email(recipient=to_email, subject=subject, body=text_body, status="sent")
        return {
            "sent": True,
            "status": "sent",
            "message": f"Confirmation email sent to {to_email}.",
        }
    except Exception as exc:
        if db is not None:
            db.log_email(
                recipient=to_email,
                subject=subject,
                body=text_body,
                status="failed",
                error=str(exc),
            )
        return {
            "sent": False,
            "status": "failed",
            "error": str(exc),
            "message": f"Account created, but email delivery failed ({exc}).",
        }
