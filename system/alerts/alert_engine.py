"""
System Alerts — Early-warning engine.

Evaluates D16 inference output per (station, horizon) and emits alert events on
band escalation. Implements per-station state persistence and cooldown so the
same station isn't re-alerted within the cooldown window unless the band
escalates further.

Alert levels (from risk band):
  low        -> no alert
  moderate   -> watch
  high       -> warning
  very_high  -> high

Cooldown: default 24 h; bypassed on escalation to a worse band.

Approval workflow:
  - All alerts create a DRAFT record
  - watch: auto-approved if configured
  - warning/high: require duty officer approval
  - Approved alerts are dispatched via configured channels
  - All actions logged to immutable audit log

Usage:
    python system/alerts/run_alerts.py --date 2024-07-15 --horizon 24h
    python system/alerts/run_alerts.py --date 2024-07-15 --all-horizons
"""
from __future__ import annotations

import csv
import logging

from system.utils.logging_config import get_logger

logger = get_logger("alerts")
import hashlib
import json
import os
import smtplib
import sys
import time
import urllib.request
from datetime import date, datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from system.api.inference import predict_all_stations, model_info
from system.config.model_config import RISK_BANDS, THRESHOLDS, HORIZONS

ROOT = Path(os.getenv("AABHAS_ROOT", Path(__file__).resolve().parents[2])).resolve()
SYSTEM = ROOT / "system"


def load_alert_config() -> dict:
    path = SYSTEM / "config" / "alert_config.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Alert level mapping (risk band -> alert level)
# ---------------------------------------------------------------------------

_BAND_TO_LEVEL = {
    "low": None,
    "moderate": "watch",
    "high": "warning",
    "very_high": "high",
}

_LEVEL_SEVERITY = {
    None: 0,
    "watch": 1,
    "warning": 2,
    "high": 3,
}


def band_to_alert_level(band: str) -> Optional[str]:
    return _BAND_TO_LEVEL.get(band)


def is_worse(level_a: Optional[str], level_b: Optional[str]) -> bool:
    """True if level_a is a worse (higher-severity) alert than level_b."""
    return _LEVEL_SEVERITY.get(level_a, 0) > _LEVEL_SEVERITY.get(level_b, 0)


# ---------------------------------------------------------------------------
# Station state persistence
# ---------------------------------------------------------------------------

class AlertState:
    """Per-station alert state: last band, last alert level, last alert date."""

    def __init__(self, path: Path):
        self.path = path
        self._state: dict = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self._state = {}
            return
        try:
            self._state = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            self._state = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._state, indent=2), encoding="utf-8")

    def get(self, station_id: int, horizon: str) -> dict:
        key = str(station_id)
        return self._state.get(key, {}).get(horizon, {})

    def update(
        self,
        station_id: int,
        horizon: str,
        band: str,
        alert_level: Optional[str],
        alerted_at: str,
    ) -> None:
        key = str(station_id)
        if key not in self._state:
            self._state[key] = {}
        self._state[key][horizon] = {
            "band": band,
            "alert_level": alert_level,
            "last_alert_at": alerted_at if alert_level else None,
        }


# ---------------------------------------------------------------------------
# Alert evaluation
# ---------------------------------------------------------------------------

def _cooldown_expired(
    last_alert_at: Optional[str],
    cooldown_hours: float,
    now: datetime,
) -> bool:
    """True when a previous alert exists and the cooldown window has passed."""
    if not last_alert_at:
        return False
    try:
        last_dt = datetime.fromisoformat(last_alert_at)
    except ValueError:
        return False
    if last_dt.tzinfo is None:
        last_dt = last_dt.replace(tzinfo=timezone.utc)
    return now - last_dt >= timedelta(hours=cooldown_hours)


def evaluate_alerts(
    predictions: pd.DataFrame,
    state: AlertState,
    config: dict,
    target_date: date,
    now: Optional[datetime] = None,
) -> list[dict]:
    """Compare each prediction to previous state and emit alert events.

    Returns a list of alert event dicts.

    Rules:
      * first detection of a non-low band always alerts;
      * escalation to a worse band alerts immediately when
        ``escalation_bypass_cooldown`` is true, otherwise only after cooldown;
      * an unchanged non-low band re-fires only once the cooldown has expired;
      * a return to ``low`` never alerts and clears the pending level.
    """
    cooldown_hours = config["cooldown"]["cooldown_hours"]
    escalation_bypass = config["cooldown"]["escalation_bypass_cooldown"]
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now_utc = now.isoformat()

    alerts: list[dict] = []

    for _, row in predictions.iterrows():
        sid = int(row["station_id"])
        horizon = row["horizon"]
        band = row["band"]
        prob = float(row["probability"])
        alert_level = band_to_alert_level(band)

        prev = state.get(sid, horizon)
        prev_band = prev.get("band")
        prev_level = band_to_alert_level(prev_band) if prev_band else None
        last_alert_at = prev.get("last_alert_at")

        should_alert = False
        suppressed_escalation = False
        reason = ""

        if alert_level is None:
            # Band resolved to low — no alert, clear any pending level.
            state.update(sid, horizon, band, None, None)
            continue

        if prev_level is None:
            # First-ever evaluation for this station+horizon.
            should_alert = True
            reason = "initial_detection"
        elif is_worse(alert_level, prev_level):
            # Escalation to a worse band. With the bypass enabled an escalation
            # ignores the cooldown; otherwise it still waits out the window.
            if escalation_bypass or _cooldown_expired(last_alert_at, cooldown_hours, now):
                should_alert = True
                reason = "escalation"
            else:
                # Hold the previous band so the pending escalation is not
                # silently downgraded into a routine cooldown re-fire.
                suppressed_escalation = True
        elif _cooldown_expired(last_alert_at, cooldown_hours, now):
            # Same (or lower) non-low band, cooldown elapsed -> re-fire.
            should_alert = True
            reason = "cooldown_expired"

        if should_alert:
            alert_event = {
                "station_id": sid,
                "date": target_date.isoformat(),
                "horizon": horizon,
                "risk_band": band,
                "probability": prob,
                "previous_band": prev_band,
                "alert_level": alert_level,
                "triggered_at": now_utc,
                "reason": reason,
            }
            alerts.append(alert_event)
            state.update(sid, horizon, band, alert_level, now_utc)
        elif suppressed_escalation:
            # Keep the previous band/level until the escalation is emitted.
            state.update(sid, horizon, prev_band, prev_level, last_alert_at)
        else:
            # No alert — still update band state, but never fabricate a
            # last_alert_at that did not happen.
            state.update(sid, horizon, band, alert_level, last_alert_at)

    return alerts


def write_alert_log(alerts: list[dict], log_path: Path) -> None:
    """Append alert events to the CSV log."""
    if not alerts:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    fieldnames = [
        "station_id", "date", "horizon", "risk_band", "probability",
        "previous_band", "alert_level", "triggered_at", "reason",
    ]
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for a in alerts:
            writer.writerow(a)


# ---------------------------------------------------------------------------
# Audit log (immutable append-only)
# ---------------------------------------------------------------------------

def write_audit_log(event: dict, audit_path: Path) -> None:
    """Write an immutable audit log entry (JSONL)."""
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    # Add integrity hash
    entry = event.copy()
    entry["logged_at"] = datetime.now(timezone.utc).isoformat()
    # Create hash chain: each entry hashes the previous entry's hash + current content
    prev_hash = ""
    if audit_path.exists():
        try:
            with open(audit_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                if lines:
                    last_entry = json.loads(lines[-1])
                    prev_hash = last_entry.get("hash", "")
        except Exception:
            pass
    content = json.dumps(entry, sort_keys=True) + prev_hash
    entry["hash"] = hashlib.sha256(content.encode()).hexdigest()[:16]
    entry["prev_hash"] = prev_hash[:16] if prev_hash else None
    with open(audit_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    store = _active_db_store()
    if store is not None:
        try:
            store.append_audit(entry)
        except Exception as exc:
            logger.warning("Audit DB mirror failed: %s", exc)


# ---------------------------------------------------------------------------
# Delivery adapters
# ---------------------------------------------------------------------------

def _get_secret(secret_name: str) -> str:
    """Retrieve secret from environment or Secret Manager (GCP)."""
    # First try environment variable
    env_val = os.getenv(secret_name.upper().replace("-", "_"))
    if env_val:
        return env_val
    # Try GCP Secret Manager
    try:
        from google.cloud import secretmanager
        project_id = os.getenv("GCP_PROJECT_ID")
        if project_id:
            client = secretmanager.SecretManagerServiceClient()
            name = f"projects/{project_id}/secrets/{secret_name}/versions/latest"
            response = client.access_secret_version(request={"name": name})
            return response.payload.data.decode("UTF-8")
    except Exception:
        pass
    return ""


# Use centralized secrets module
try:
    from system.utils.secrets import get_secret as _get_secret_module
    def _get_secret(secret_name: str) -> str:
        return _get_secret_module(secret_name) or ""
except ImportError:
    pass  # Use local implementation above


def send_email(alert: dict, config: dict) -> tuple[bool, str]:
    """Send alert via SMTP email."""
    email_cfg = config["notification"].get("email", {})
    if not email_cfg.get("enabled", True):
        return False, "email disabled"
    
    smtp_host = email_cfg.get("smtp_host")
    smtp_port = email_cfg.get("smtp_port", 587)
    username = email_cfg.get("username")
    password = _get_secret(email_cfg.get("password_secret", "smtp-password"))
    from_addr = email_cfg.get("from_address")
    to_addrs = email_cfg.get("to_addresses", [])
    use_tls = email_cfg.get("use_tls", True)
    
    if not all([smtp_host, username, password, from_addr, to_addrs]):
        return False, "email config incomplete"
    
    try:
        msg = EmailMessage()
        msg["Subject"] = f"[Aabhas Flood Alert] {alert['alert_level'].upper()} - Station {alert['station_id']} ({alert['horizon']})"
        msg["From"] = from_addr
        msg["To"] = ", ".join(to_addrs)
        
        body = f"""Aabhas Flood Early-Warning System

Alert Level: {alert['alert_level'].upper()}
Station ID: {alert['station_id']}
Forecast Horizon: {alert['horizon']}
Risk Band: {alert['risk_band']}
Probability: {alert['probability']:.4f}
Previous Band: {alert['previous_band'] or 'N/A'}
Trigger Reason: {alert['reason']}
Triggered At: {alert['triggered_at']}
Date: {alert['date']}

This is an automated alert from the Aabhas flood prediction system.
Research prototype — not an official warning service. FFWC advisories take precedence.

https://aabhas-flood-predictor.onrender.com
"""
        msg.set_content(body)
        
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            if use_tls:
                server.starttls()
            server.login(username, password)
            server.send_message(msg)
        return True, "sent"
    except Exception as e:
        return False, f"email error: {e}"


def send_webhook(alert: dict, config: dict) -> tuple[bool, str]:
    """Send alert via HTTP webhook."""
    webhook_cfg = config["notification"].get("webhook", {})
    url = webhook_cfg.get("url")
    secret = _get_secret(webhook_cfg.get("secret", "webhook-secret"))
    timeout = webhook_cfg.get("timeout_seconds", 10)
    
    if not url:
        return False, "webhook url not configured"
    
    try:
        payload = {
            "alert": alert,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source": "aabhas-flood-predictor"
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "X-Aabhas-Signature": hashlib.sha256((secret + data.decode()).encode()).hexdigest() if secret else ""
            },
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if 200 <= resp.status < 300:
                return True, f"webhook delivered (HTTP {resp.status})"
            return False, f"webhook HTTP {resp.status}"
    except Exception as e:
        return False, f"webhook error: {e}"


def send_telegram(alert: dict, config: dict) -> tuple[bool, str]:
    """Send alert via Telegram Bot API (zero-cost mobile delivery)."""
    tg_cfg = config.get("notification", {}).get("telegram", {})
    if tg_cfg and tg_cfg.get("enabled") is False and not os.getenv("TELEGRAM_BOT_TOKEN"):
        return False, "telegram disabled"

    bot_token = (
        os.getenv("TELEGRAM_BOT_TOKEN")
        or _get_secret(tg_cfg.get("bot_token_secret", "telegram-bot-token"))
    )
    chat_id = os.getenv("TELEGRAM_CHAT_ID") or tg_cfg.get("chat_id", "")
    timeout = tg_cfg.get("timeout_seconds", 10)

    if not bot_token or not chat_id:
        return False, "telegram config incomplete"

    text = (
        f"[Aabhas Flood Signal] {alert['alert_level'].upper()}\n"
        f"Station: {alert['station_id']} | Date: {alert['date']} | Horizon: {alert['horizon']}\n"
        f"Risk band: {alert['risk_band']} ({alert['probability'] * 100:.1f}%)\n"
        f"Trigger: {alert['reason']}\n\n"
        "Decision support only — not an official warning. FFWC advisories take precedence."
    )
    payload = json.dumps({"chat_id": chat_id, "text": text}).encode("utf-8")
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    try:
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if 200 <= resp.status < 300:
                return True, f"telegram delivered (HTTP {resp.status})"
            return False, f"telegram HTTP {resp.status}"
    except Exception as exc:
        return False, f"telegram error: {exc}"


def dispatch_alert(alert: dict, config: dict) -> dict:
    """Dispatch alert via all enabled channels. Returns delivery results."""
    results = {}
    channels = config["notification"].get("channels", [])
    
    if "email" in channels:
        ok, msg = send_email(alert, config)
        results["email"] = {"success": ok, "message": msg}
    
    if "webhook" in channels:
        ok, msg = send_webhook(alert, config)
        results["webhook"] = {"success": ok, "message": msg}

    if "telegram" in channels:
        ok, msg = send_telegram(alert, config)
        results["telegram"] = {"success": ok, "message": msg}
    
    # Dashboard is handled via API polling / websocket (not implemented here)
    if "dashboard" in channels:
        results["dashboard"] = {"success": True, "message": "available via /alerts API"}
    
    return results


# ---------------------------------------------------------------------------
# Approval workflow
# ---------------------------------------------------------------------------

DRAFT_DIR = ROOT / "system" / "data" / "processed" / "alerts_draft"
APPROVED_DIR = ROOT / "system" / "data" / "processed" / "alerts_approved"
_DEFAULT_DRAFT_DIR = DRAFT_DIR
DEFAULT_AUDIT_LOG = "system/logs/alert_audit.jsonl"
_DB_STORE = None


def _active_db_store():
    """Return DB store in production or when using default alert directories."""
    global _DB_STORE
    use_pg = bool(os.getenv("DATABASE_URL", "").strip())
    if not use_pg and DRAFT_DIR != _DEFAULT_DRAFT_DIR:
        return None
    if _DB_STORE is None or (use_pg and not _DB_STORE.is_postgres):
        try:
            from system.alerts.store import AlertDBStore

            _DB_STORE = AlertDBStore()
        except Exception as exc:
            logger.warning("AlertDBStore unavailable: %s", exc)
            return None
    return _DB_STORE


def _mirror_record(alert: dict) -> None:
    store = _active_db_store()
    if store is not None:
        try:
            store.upsert_record(alert)
        except Exception as exc:
            logger.warning("Alert DB upsert failed: %s", exc)


def _audit_path(config: dict) -> Path:
    return ROOT / config.get("state", {}).get("audit_log", DEFAULT_AUDIT_LOG)


def _store_approved(draft_id: str, alert: dict) -> None:
    """Persist the final alert record and remove its draft file.

    Dispatched and approved-but-not-dispatched alerts both live in
    APPROVED_DIR; the ``status`` field distinguishes them so /alerts/feed can
    filter on ``approved`` or ``dispatched``.
    """
    APPROVED_DIR.mkdir(parents=True, exist_ok=True)
    (APPROVED_DIR / f"{draft_id}.json").write_text(
        json.dumps(alert, indent=2), encoding="utf-8"
    )
    draft_path = DRAFT_DIR / f"{draft_id}.json"
    if draft_path.exists():
        draft_path.unlink()
    _mirror_record(alert)


def _dispatch_and_store(alert: dict, draft_id: str, config: dict) -> dict:
    """Dispatch an approved alert and record the delivery result.

    ``dispatched`` means at least one configured channel accepted the alert;
    ``dispatch_failed`` keeps the record visible for retry/audit instead of
    pretending delivery succeeded.
    """
    delivery = dispatch_alert(alert, config)
    alert["delivery"] = delivery
    alert["dispatched_at"] = datetime.now(timezone.utc).isoformat()
    alert["status"] = (
        "dispatched"
        if any(result.get("success") for result in delivery.values())
        else "dispatch_failed"
    )
    write_audit_log(
        {
            "action": (
                "alert_dispatched"
                if alert["status"] == "dispatched"
                else "alert_dispatch_failed"
            ),
            "draft_id": draft_id,
            "alert": alert,
            "delivery": delivery,
        },
        _audit_path(config),
    )
    return alert


def create_draft(alert: dict, config: dict) -> str:
    """Create an alert record, auto-approving watch alerts when configured.

    Alerts that require approval are written to ``DRAFT_DIR``. Alerts that are
    auto-approved (or when approval is disabled entirely) are persisted directly
    to ``APPROVED_DIR`` and dispatched immediately if notifications are enabled.
    """
    DRAFT_DIR.mkdir(parents=True, exist_ok=True)
    draft_id = f"{alert['station_id']}_{alert['horizon']}_{alert['date']}_{int(time.time())}"
    alert["draft_id"] = draft_id
    alert["created_at"] = datetime.now(timezone.utc).isoformat()

    auto_approve = config["approval"].get("auto_approve_watch", False)
    requires_approval = config["approval"].get("required", True)

    if not requires_approval or (auto_approve and alert["alert_level"] == "watch"):
        alert["status"] = "approved"
        alert["approved_at"] = datetime.now(timezone.utc).isoformat()
        alert["approved_by"] = "auto"
        write_audit_log(
            {
                "action": "alert_approved",
                "draft_id": draft_id,
                "approved_by": "auto",
                "alert": alert,
            },
            _audit_path(config),
        )
        if config.get("notification", {}).get("enabled", False):
            _dispatch_and_store(alert, draft_id, config)
        _store_approved(draft_id, alert)
        return draft_id

    alert["status"] = "draft"
    (DRAFT_DIR / f"{draft_id}.json").write_text(
        json.dumps(alert, indent=2), encoding="utf-8"
    )
    _mirror_record(alert)
    return draft_id


def _load_draft(draft_id: str) -> tuple[Optional[dict], Optional[str]]:
    """Load a draft alert from disk or DB and validate it is in draft state."""
    draft_path = DRAFT_DIR / f"{draft_id}.json"
    alert = None
    if draft_path.exists():
        alert = json.loads(draft_path.read_text(encoding="utf-8"))
    else:
        store = _active_db_store()
        if store is not None:
            alert = store.get_record(draft_id)
    if alert is None:
        return None, "draft not found"
    if alert.get("status") != "draft":
        return None, f"alert not in draft state: {alert.get('status')}"
    return alert, None


def reject_alert(
    draft_id: str,
    reviewer: str,
    reason: str = "",
    config: dict | None = None,
) -> tuple[bool, str]:
    """Reject/dismiss a draft alert and record it in the immutable audit trail."""
    alert, err = _load_draft(draft_id)
    if err or alert is None:
        return False, err or "draft not found"

    if config is None:
        config = load_alert_config()

    alert["status"] = "rejected"
    alert["rejected_at"] = datetime.now(timezone.utc).isoformat()
    alert["rejected_by"] = reviewer
    if reason:
        alert["rejection_reason"] = reason

    write_audit_log(
        {
            "action": "alert_rejected",
            "draft_id": draft_id,
            "rejected_by": reviewer,
            "reason": reason,
            "alert": alert,
        },
        _audit_path(config),
    )
    _store_approved(draft_id, alert)
    return True, "rejected"


def approve_alert(
    draft_id: str, approver: str, config: dict | None = None
) -> tuple[bool, str]:
    """Approve a draft alert and move it to the approved directory.

    When notifications are enabled the approved alert is dispatched immediately
    and its final status becomes ``dispatched`` or ``dispatch_failed``;
    otherwise it is stored as ``approved`` for a later dispatch attempt.
    """
    alert, err = _load_draft(draft_id)
    if err or alert is None:
        return False, err or "draft not found"

    if config is None:
        config = load_alert_config()

    alert["status"] = "approved"
    alert["approved_at"] = datetime.now(timezone.utc).isoformat()
    alert["approved_by"] = approver
    write_audit_log(
        {
            "action": "alert_approved",
            "draft_id": draft_id,
            "approved_by": approver,
            "alert": alert,
        },
        _audit_path(config),
    )

    if config.get("notification", {}).get("enabled", False):
        _dispatch_and_store(alert, draft_id, config)

    _store_approved(draft_id, alert)
    return True, alert["status"]


def get_pending_approvals() -> list[dict]:
    """Get all alerts awaiting approval."""
    if not DRAFT_DIR.exists():
        return []
    drafts = []
    for f in DRAFT_DIR.glob("*.json"):
        try:
            alert = json.loads(f.read_text(encoding="utf-8"))
            if alert.get("status") == "draft":
                drafts.append(alert)
        except Exception:
            pass
    return sorted(drafts, key=lambda x: x.get("created_at", ""))


# ---------------------------------------------------------------------------
# Notification dispatch (replaces stub)
# ---------------------------------------------------------------------------

def notify_alerts(alerts: list[dict], config: dict) -> None:
    """Create alert records and dispatch auto-approved alerts.

    Drafts wait for a duty officer. Auto-approved alerts (for example watch
    alerts when ``auto_approve_watch`` is enabled) are dispatched immediately
    when notifications are enabled and are always persisted to disk.
    """
    for alert in alerts:
        create_draft(alert, config)


def notify_stub(alerts: list[dict], config: dict) -> None:
    """Legacy stub - kept for backward compatibility."""
    if not config["notification"]["enabled"]:
        return
    for a in alerts:
        logger.info("Alert notification", extra={
            "alert_level": a['alert_level'].upper(),
            "station_id": a['station_id'],
            "horizon": a['horizon'],
            "risk_band": a['risk_band'],
            "probability": a['probability'],
        })


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_alerts(
    target_date: date | str,
    horizons: list[str] | None = None,
    write_log: bool = True,
) -> list[dict]:
    """Run alert evaluation for a given date and horizon(s)."""
    if isinstance(target_date, str):
        target_date = date.fromisoformat(target_date)

    config = load_alert_config()
    horizons = horizons or config["horizons"]

    state_path = ROOT / config["state"]["state_file"]
    log_path = ROOT / config["state"]["alert_log"]
    audit_path = ROOT / config["state"].get("audit_log", "system/logs/alert_audit.jsonl")
    state = AlertState(state_path)

    all_alerts: list[dict] = []

    for horizon in horizons:
        if horizon not in HORIZONS:
            logger.warning("Unknown horizon", extra={"horizon": horizon})
            continue
        try:
            preds = predict_all_stations(target_date, horizon)
        except FileNotFoundError as exc:
            logger.warning("No features for date/horizon", extra={"date": str(target_date), "horizon": horizon, "error": str(exc)})
            continue

        alerts = evaluate_alerts(preds, state, config, target_date)
        all_alerts.extend(alerts)

    state.save()

    if write_log:
        write_alert_log(all_alerts, log_path)

    # Process through approval workflow and dispatch
    notify_alerts(all_alerts, config)

    # Write audit log for evaluation
    for alert in all_alerts:
        audit_entry = {
            "action": "alert_evaluated",
            "alert": alert,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        }
        write_audit_log(audit_entry, audit_path)

    return all_alerts


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Run flood alert evaluation")
    ap.add_argument("--date", required=True, help="Target date (YYYY-MM-DD)")
    ap.add_argument(
        "--horizon",
        choices=HORIZONS,
        default=None,
        help="Single horizon (default: all)",
    )
    ap.add_argument(
        "--all-horizons",
        action="store_true",
        help="Evaluate all horizons",
    )
    ap.add_argument(
        "--no-log",
        action="store_true",
        help="Do not write alert log CSV",
    )
    args = ap.parse_args()

    target_date = date.fromisoformat(args.date)
    horizons = [args.horizon] if args.horizon else None

    alerts = run_alerts(target_date, horizons=horizons, write_log=not args.no_log)

    logger.info("Alert evaluation complete", extra={
        "date": args.date,
        "horizons": horizons or "all",
        "alerts_emitted": len(alerts),
    })
    for a in alerts:
        logger.info("Alert emitted", extra={
            "alert_level": a['alert_level'].upper(),
            "station_id": a['station_id'],
            "horizon": a['horizon'],
            "risk_band": a['risk_band'],
            "probability": round(a['probability'], 4),
            "reason": a['reason'],
        })


if __name__ == "__main__":
    main()
