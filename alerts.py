"""
Automatic flood-detection alerting for Dual-Axis GeoFormer.

After the model runs forward on a (pre, post) image pair, this module:

1. Computes the flooded-pixel percentage from the model's logits.
2. Compares it against a configurable warning threshold.
3. If exceeded, dispatches a warning through one or more channels:
   - log file append (always available, no setup needed)
   - webhook HTTP POST (e.g. Slack, Discord, Teams, or a custom endpoint)
   - SMTP email

All configuration is via environment variables so no code changes are needed
to turn alerting on or off. The module uses only the Python standard library,
so it works in any environment where the project already runs.

Environment variables:
    FLOOD_WARNING_THRESHOLD   Flood percentage that triggers a warning (default 5.0)
    FLOOD_ALERT_LOG           Path to a log file to append warnings to (default: flood_alerts.log)
    FLOOD_ALERT_WEBHOOK_URL   URL to POST warning JSON to (optional)
    FLOOD_ALERT_EMAIL_FROM    Sender email address for SMTP (optional)
    FLOOD_ALERT_EMAIL_TO      Recipient email address(es), comma-separated (optional)
    FLOOD_ALERT_SMTP_HOST     SMTP host (optional)
    FLOOD_ALERT_SMTP_PORT     SMTP port (default 587)
    FLOOD_ALERT_SMTP_USER     SMTP username (optional)
    FLOOD_ALERT_SMTP_PASS     SMTP password (optional)
    FLOOD_ALERT_SMTP_TLS      Use STARTTLS (default true)

Usage:
    from alerts import check_flood_and_alert
    result = check_flood_and_alert(logits, source="serve.py /predict")
    # result = {"flood_detected": bool, "flood_percentage": float, "severity": str, "warning": str or None}
"""

from __future__ import annotations

import json
import os
import smtplib
import urllib.error
import urllib.request
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

CLASS_NAMES = ["background", "building", "road", "flooded"]
FLOOD_CLASS_INDEX = 3  # index of the "flooded" class in the 4-class output

DEFAULT_THRESHOLD = 5.0
DEFAULT_LOG_PATH = "flood_alerts.log"

# Severity bands: (lower bound inclusive, label)
SEVERITY_BANDS = [
    (50.0, "high"),
    (20.0, "medium"),
    (5.0, "low"),
    (0.0, "none"),
]


def compute_flood_score(logits: torch.Tensor) -> dict[str, Any]:
    """
    Compute flood detection metrics from model logits.

    Args:
        logits: (B, C, H, W) or (C, H, W) tensor of raw class logits.
                Class 3 (index 3) is "flooded".

    Returns:
        dict with:
            - flood_percentage: float, percent of pixels predicted as flooded
            - flood_pixel_count: int
            - total_pixel_count: int
            - class_fractions: dict mapping class name -> fraction (0..1)
    """
    if logits.dim() == 3:
        logits = logits.unsqueeze(0)  # (C, H, W) -> (1, C, H, W)
    pred = logits.argmax(dim=1)  # (B, H, W) class indices
    total = pred.numel()
    flood_count = int((pred == FLOOD_CLASS_INDEX).sum().item())
    flood_percentage = (flood_count / total * 100.0) if total > 0 else 0.0

    class_fractions = {}
    for c in range(logits.size(1)):
        class_fractions[CLASS_NAMES[c]] = float((pred == c).sum().item()) / total if total > 0 else 0.0

    return {
        "flood_percentage": round(flood_percentage, 4),
        "flood_pixel_count": flood_count,
        "total_pixel_count": total,
        "class_fractions": {k: round(v, 6) for k, v in class_fractions.items()},
    }


def severity_for_percentage(percentage: float, threshold: float = DEFAULT_THRESHOLD) -> str:
    """Return a severity label for a flood percentage."""
    if percentage < threshold:
        return "none"
    for lower, label in SEVERITY_BANDS:
        if percentage >= lower:
            return label
    return "none"


def build_warning_message(
    flood_percentage: float,
    threshold: float,
    severity: str,
    source: str = "unknown",
) -> str | None:
    """Build a human-readable warning string, or None if no warning is needed."""
    if severity == "none":
        return None
    return (
        f"FLOOD WARNING: {flood_percentage}% of the area shows flood evidence "
        f"(threshold: {threshold}%, severity: {severity}). Source: {source}."
    )


def _log_alert(message: str, log_path: str | Path) -> None:
    """Append a warning line to a log file (with timestamp)."""
    from datetime import datetime, timezone

    path = Path(log_path)
    timestamp = datetime.now(timezone.utc).isoformat()
    line = f"[{timestamp}] {message}\n"
    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
    except OSError:
        # Logging must never crash the caller. Silently skip if we can't write.
        pass


def _webhook_alert(message: str, payload: dict[str, Any], webhook_url: str) -> None:
    """POST the warning payload to a webhook URL. Best-effort; never raises."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310 - user-configured URL
            resp.read()
    except Exception:
        # Best-effort alerting: a webhook failure must not break the main flow.
        pass


def _email_alert(
    message: str,
    payload: dict[str, Any],
    *,
    smtp_host: str,
    smtp_port: int,
    smtp_user: str | None,
    smtp_pass: str | None,
    email_from: str,
    email_to: str,
    use_tls: bool,
) -> None:
    """Send the warning via SMTP email. Best-effort; never raises."""
    try:
        msg = EmailMessage()
        msg["Subject"] = "Dual-Axis GeoFormer Flood Warning"
        msg["From"] = email_from
        msg["To"] = email_to
        body = (
            f"{message}\n\n"
            f"Details:\n"
            f"  flood_percentage: {payload['flood_percentage']}%\n"
            f"  severity: {payload['severity']}\n"
            f"  source: {payload.get('source', 'unknown')}\n"
            f"  class_fractions: {payload['class_fractions']}\n"
        )
        msg.set_content(body)

        with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
            if use_tls:
                server.starttls()
            if smtp_user and smtp_pass:
                server.login(smtp_user, smtp_pass)
            server.send_message(msg)
    except Exception:
        # Best-effort alerting: an email failure must not break the main flow.
        pass


def check_flood_and_alert(
    logits: torch.Tensor,
    *,
    threshold: float | None = None,
    source: str = "unknown",
    log_path: str | Path = DEFAULT_LOG_PATH,
    enable_log: bool = True,
    enable_webhook: bool = False,
    enable_email: bool = False,
) -> dict[str, Any]:
    """
    Compute flood score from logits and, if above threshold, dispatch alerts.

    This is the main entry point. Call it after a forward pass, e.g.:

        result = check_flood_and_alert(out["logits"], source="serve.py /predict")
        if result["flood_detected"]:
            print(result["warning"])

    Args:
        logits: (B, C, H, W) or (C, H, W) model output logits.
        threshold: Flood percentage threshold. Defaults to FLOOD_WARNING_THRESHOLD env var,
            then 5.0.
        source: A short string identifying where the call came from (for the warning message).
        log_path: Path to the alert log file. Defaults to FLOOD_ALERT_LOG env var, then
            "flood_alerts.log".
        enable_log: Append warnings to the log file (default True).
        enable_webhook: POST to FLOOD_ALERT_WEBHOOK_URL if set (default False).
        enable_email: Send email if SMTP env vars are set (default False).

    Returns:
        dict with flood_percentage, flood_detected, severity, warning (str or None),
        class_fractions, and the raw score dict.
    """
    if threshold is None:
        threshold = float(os.environ.get("FLOOD_WARNING_THRESHOLD", DEFAULT_THRESHOLD))

    score = compute_flood_score(logits)
    flood_percentage = score["flood_percentage"]
    severity = severity_for_percentage(flood_percentage, threshold)
    flood_detected = severity != "none"
    warning = build_warning_message(flood_percentage, threshold, severity, source) if flood_detected else None

    result: dict[str, Any] = {
        "flood_percentage": flood_percentage,
        "flood_detected": flood_detected,
        "severity": severity,
        "warning": warning,
        "class_fractions": score["class_fractions"],
        "score": score,
        "source": source,
        "threshold": threshold,
    }

    if not flood_detected:
        return result

    # ---- Dispatch alerts (best-effort, never raises) ----
    payload = {
        "flood_percentage": flood_percentage,
        "severity": severity,
        "warning": warning,
        "source": source,
        "class_fractions": score["class_fractions"],
        "threshold": threshold,
    }

    if enable_log:
        _log_alert(warning or "", log_path)

    if enable_webhook:
        webhook_url = os.environ.get("FLOOD_ALERT_WEBHOOK_URL")
        if webhook_url:
            _webhook_alert(warning or "", payload, webhook_url)

    if enable_email:
        smtp_host = os.environ.get("FLOOD_ALERT_SMTP_HOST")
        if smtp_host:
            _email_alert(
                warning or "",
                payload,
                smtp_host=smtp_host,
                smtp_port=int(os.environ.get("FLOOD_ALERT_SMTP_PORT", "587")),
                smtp_user=os.environ.get("FLOOD_ALERT_SMTP_USER"),
                smtp_pass=os.environ.get("FLOOD_ALERT_SMTP_PASS"),
                email_from=os.environ.get("FLOOD_ALERT_EMAIL_FROM", "geoformer-alerts@example.com"),
                email_to=os.environ.get("FLOOD_ALERT_EMAIL_TO", "operator@example.com"),
                use_tls=os.environ.get("FLOOD_ALERT_SMTP_TLS", "true").lower() == "true",
            )

    return result


if __name__ == "__main__":
    # Quick smoke test with random logits.
    import torch

    logits = torch.randn(1, 4, 64, 64)
    result = check_flood_and_alert(logits, source="smoke test")
    print(json.dumps(result, indent=2))