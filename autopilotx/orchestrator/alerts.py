"""Alerting system with webhook integration."""
import asyncio
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable
from enum import Enum
import json
from ..utils.logger import get_logger

logger = get_logger("alerts")


class AlertSeverity(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class AlertState(Enum):
    PENDING = "pending"
    FIRING = "firing"
    RESOLVED = "resolved"


@dataclass
class Alert:
    """Represents a system alert."""
    name: str
    severity: AlertSeverity
    message: str
    state: AlertState = AlertState.PENDING
    created_at: float = field(default_factory=time.time)
    resolved_at: Optional[float] = None
    labels: Dict[str, str] = field(default_factory=dict)
    annotations: Dict[str, str] = field(default_factory=dict)


@dataclass
class AlertRule:
    """Defines when to trigger an alert."""
    name: str
    condition: Callable
    severity: AlertSeverity
    message_template: str
    cooldown_seconds: int = 300
    last_fired: float = 0.0


class AlertManager:
    """Manages alerts and notifications."""
    
    def __init__(self, webhook_url: Optional[str] = None):
        self.webhook_url = webhook_url
        self._rules: Dict[str, AlertRule] = {}
        self._active_alerts: Dict[str, Alert] = {}
        self._history: List[Alert] = []
        self._callbacks: List[Callable] = []
    
    def add_rule(self, rule: AlertRule):
        """Add an alert rule."""
        self._rules[rule.name] = rule
    
    def on_alert(self, callback: Callable):
        """Register alert callback."""
        self._callbacks.append(callback)
    
    async def evaluate(self, metrics: Dict[str, float]):
        """Evaluate all rules against current metrics."""
        for name, rule in self._rules.items():
            try:
                if rule.condition(metrics):
                    if time.time() - rule.last_fired >= rule.cooldown_seconds:
                        await self._fire_alert(rule, metrics)
                else:
                    if name in self._active_alerts:
                        await self._resolve_alert(name)
            except Exception as e:
                logger.error(f"Error evaluating rule {name}: {e}")
    
    async def _fire_alert(self, rule: AlertRule, metrics: Dict):
        """Fire an alert."""
        alert = Alert(
            name=rule.name,
            severity=rule.severity,
            message=rule.message_template.format(**metrics),
            state=AlertState.FIRING
        )
        
        self._active_alerts[rule.name] = alert
        self._history.append(alert)
        rule.last_fired = time.time()
        
        logger.warning(f"ALERT [{alert.severity.value}] {alert.name}: {alert.message}")
        
        # Send notifications
        for callback in self._callbacks:
            try:
                await callback(alert)
            except Exception as e:
                logger.error(f"Alert callback error: {e}")
        
        if self.webhook_url:
            await self._send_webhook(alert)
    
    async def _resolve_alert(self, name: str):
        """Resolve an active alert."""
        if name in self._active_alerts:
            alert = self._active_alerts[name]
            alert.state = AlertState.RESOLVED
            alert.resolved_at = time.time()
            del self._active_alerts[name]
            logger.info(f"Alert resolved: {name}")
    
    async def _send_webhook(self, alert: Alert):
        """Send alert to webhook."""
        payload = {
            "alert": alert.name,
            "severity": alert.severity.value,
            "message": alert.message,
            "state": alert.state.value,
            "timestamp": alert.created_at
        }
        try:
            import aiohttp
            async with aiohttp.ClientSession() as session:
                await session.post(self.webhook_url, json=payload)
        except Exception as e:
            logger.error(f"Webhook failed: {e}")
    
    @property
    def active_count(self) -> int:
        return len(self._active_alerts)
    
    @property
    def summary(self) -> Dict:
        return {
            "active": len(self._active_alerts),
            "total_fired": len(self._history),
            "active_alerts": [
                {"name": a.name, "severity": a.severity.value, "message": a.message}
                for a in self._active_alerts.values()
            ]
        }
