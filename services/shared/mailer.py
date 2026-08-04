"""Outbound email for the platform (Phase 7 — account lifecycle).

Named mailer.py, NOT email.py: the services containers put
services/shared directly on PYTHONPATH, where email.py would shadow
the stdlib `email` package and crash smtplib itself on import
(ModuleNotFoundError: 'email' is not a package).

One honest module, env-driven:

  SMTP_HOST      — when unset, emails are NOT sent; the full message is
                   logged at INFO instead (dev/CI mode). No fake success:
                   send_email() returns False so callers know.
  SMTP_PORT      — default 587.
  SMTP_USERNAME / SMTP_PASSWORD — optional (unauthenticated relay if unset).
  SMTP_STARTTLS  — "true" (default) upgrades the connection; "false" for
                   already-TLS or plaintext relays (e.g. in-cluster).
  SMTP_FROM      — sender address; default no-reply@spectra-lab.local.
  APP_BASE_URL   — public URL of the web app, used by callers to build
                   links (e.g. https://lab.example.com). Default
                   http://localhost:3012 (the compose web container).

Sending is synchronous smtplib on purpose: the only senders are low-volume
account flows (password reset, invites). If email ever becomes high-volume
(report schedules, alert digests), move sends onto the celery queue.
"""

from __future__ import annotations

import logging
import os
import smtplib
from email.message import EmailMessage

logger = logging.getLogger(__name__)


def app_base_url() -> str:
    """Public base URL of the web app, no trailing slash."""
    return os.getenv("APP_BASE_URL", "http://localhost:3012").rstrip("/")


def email_enabled() -> bool:
    """True when a real SMTP relay is configured."""
    return bool(os.getenv("SMTP_HOST"))


def send_email(to: str, subject: str, body_text: str) -> bool:
    """Send a plain-text email. Returns True only on a real SMTP send.

    Without SMTP_HOST the message is logged (so dev flows are inspectable —
    the reset link appears in the lims service log) and False is returned.
    Failures raise: account flows must surface a 5xx rather than pretend
    the email went out.
    """
    if not email_enabled():
        # warning, not info: an email that could not be delivered (no SMTP
        # relay configured) deserves the louder level. In dev this is also
        # how the reset/invite link is read out of the service log.
        logger.warning(
            "EMAIL NOT SENT (SMTP_HOST unset)\nTo: %s\nSubject: %s\n%s",
            to,
            subject,
            body_text,
        )
        return False

    msg = EmailMessage()
    msg["From"] = os.getenv("SMTP_FROM", "no-reply@spectra-lab.local")
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(body_text)

    host = os.environ["SMTP_HOST"]
    port = int(os.getenv("SMTP_PORT", "587"))
    starttls = os.getenv("SMTP_STARTTLS", "true").lower() != "false"
    username = os.getenv("SMTP_USERNAME")
    password = os.getenv("SMTP_PASSWORD")

    with smtplib.SMTP(host, port, timeout=15) as smtp:
        if starttls:
            smtp.starttls()
        if username and password:
            smtp.login(username, password)
        smtp.send_message(msg)
    logger.info("email sent to %s: %s", to, subject)
    return True
