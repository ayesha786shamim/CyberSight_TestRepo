"""
Send transactional emails via SMTP (e.g. set-password link).
Uses config from settings (SMTP_HOST, SMTP_USER, etc.). If SMTP is not configured, logs the link instead.
"""
import logging
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from config import settings

logger = logging.getLogger(__name__)


def send_set_password_email(to_email: str, doctor_name: str, set_password_link: str) -> bool:
    """
    Send "Set your password" email to the doctor with the one-time link.
    Returns True if sent (or skipped because no SMTP), False on send failure.
    """
    subject = "Set your CyberSight password"
    body_text = (
        f"Hello {doctor_name or 'there'},\n\n"
        "Your CyberSight clinician account has been created. "
        "Please set your password by clicking the link below (valid for 12 hours):\n\n"
        f"{set_password_link}\n\n"
        "If you did not expect this email, you can ignore it.\n\n"
        "— CyberSight"
    )
    body_html = (
        f"<p>Hello {doctor_name or 'there'},</p>"
        "<p>Your CyberSight clinician account has been created. "
        "Please set your password by clicking the link below (valid for 12 hours):</p>"
        f'<p><a href="{set_password_link}">{set_password_link}</a></p>'
        "<p>If you did not expect this email, you can ignore it.</p>"
        "<p>— CyberSight</p>"
    )

    if not (settings.SMTP_HOST and settings.SMTP_USER):
        logger.warning(
            "SMTP not configured (SMTP_HOST/SMTP_USER). Set-password link (log only): %s",
            set_password_link,
        )
        return True

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = settings.SMTP_FROM_EMAIL
        msg["To"] = to_email
        msg.attach(MIMEText(body_text, "plain"))
        msg.attach(MIMEText(body_html, "html"))

        with smtplib.SMTP(settings.SMTP_HOST, settings.SMTP_PORT) as server:
            server.starttls()
            if settings.SMTP_USER and settings.SMTP_PASSWORD:
                server.login(settings.SMTP_USER, settings.SMTP_PASSWORD)
            server.sendmail(settings.SMTP_FROM_EMAIL, [to_email], msg.as_string())
        logger.info("Set-password email sent to %s", to_email)
        return True
    except Exception as e:
        logger.exception("Failed to send set-password email to %s: %s", to_email, e)
        return False
