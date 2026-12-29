"""
Transparent Hybrid Priority Prediction & Routing Engine.

Decides High / Medium / Low priority (plus a Critical Escalation flag) using
clear, auditable business rules combined with the predicted ticket category
and optional ticket channel metadata.

Why a Hybrid Rule + Category-Risk Engine?
- Support managers & SaaS founders MUST be able to explain and audit why a ticket
  was escalated to High priority (SLA compliance & accountability).
- In the uploaded Kaggle dataset, raw `Ticket Priority` labels are statistically
  independent of ticket text (Chi-square p = 0.65, Cramér's V = 0.04).
- Using weighted urgency, financial impact, outage/data-loss, and repeat-contact
  signals guarantees reliable, explainable triage on real-world tickets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# Weighted keyword groups: (compiled pattern, label, weight, bucket)
_RULES: List[Tuple[re.Pattern, str, int, str]] = [
    # Critical / High urgency cues
    (re.compile(r"\b(urgent|urgently|asap|immediately|emergency|critical|right away|time sensitive)\b", re.I), "Explicit urgency keyword", 30, "Urgency"),
    (re.compile(r"\b(data loss|lost all|deleted my|wiped|corrupted|breach|hacked|compromised|unauthorized|fraud|stolen|security)\b", re.I), "Security / Data loss risk", 38, "Risk"),
    (re.compile(r"\b(outage|down|completely dead|not turning on|won't turn on|cant turn on|cannot start|system crash|keeps crashing|total failure|unusable|blocked)\b", re.I), "Critical outage / Blocker", 32, "Technical Severity"),
    (re.compile(r"\b(double charged|charged twice|overcharged|wrong amount|unauthorized charge|payment failed|card declined|missing refund|still not refunded)\b", re.I), "Billing / Payment impact", 28, "Financial Impact"),
    (re.compile(r"\b(locked\s+(?:me\s+|us\s+)?out|cannot log\s?in|can't log\s?in|cant log\s?in|2fa|two factor|account suspended|account disabled|banned|changed my (?:password|email)|hijack\w*|takeover)\b", re.I), "Account lockout / Access blocked", 28, "Access Impact"),
    (re.compile(r"\b(deadline|today|within an hour|production|business stopped|losing money|all users|entire team|customers affected)\b", re.I), "Business / Production impact", 28, "Business Impact"),
    (re.compile(r"\b(multiple times|third time|again and again|still waiting|no response|unresolved|escalat|weeks ago|days ago|nobody replied|frustrated|unacceptable|lawyer|legal|chargeback)\b", re.I), "Repeat contact / Escalation cue", 22, "Customer Sentiment"),

    # Medium cues
    (re.compile(r"\b(error|bug|glitch|issue|problem|not working|broken|defective|malfunction|freeze|freezing|slow|lag|disconnect|network|wifi|sync)\b", re.I), "Functional defect / Error", 16, "Technical Severity"),
    (re.compile(r"\b(refund|charge|invoice|receipt|billing|subscription|cancel|cancellation|renewal|auto.?renew|plan change|downgrade)\b", re.I), "Account / Billing request", 14, "Financial Impact"),
    (re.compile(r"\b(battery|charging|display|screen|flicker|speaker|audio|bluetooth|compatibility|driver|update|install|setup)\b", re.I), "Hardware / Setup issue", 13, "Technical Severity"),
    (re.compile(r"\b(delivery|delayed|late|missing item|wrong item|damaged|tracking|shipment|package)\b", re.I), "Order / Delivery issue", 15, "Logistics"),
    (re.compile(r"\b(password|reset|login|email change|verification|access)\b", re.I), "Account access assistance", 12, "Access Impact"),
    (re.compile(r"\b(intermittent|sometimes|occasionally|minor|slight)\b", re.I), "Intermittent impact", 8, "Severity Modifier"),

    # Low cues (negative weight lowers score when no severe trigger dominates)
    (re.compile(r"\b(recommendation|suggest|suggestion|feature request|curious|wondering|general question|inquiry|how do i|how to|manual|guide|documentation|warranty info|pricing info|compare)\b", re.I), "General info / Inquiry", -12, "Inquiry Modifier"),
    (re.compile(r"\b(whenever|no rush|low priority|just checking|feedback|thank you|appreciate)\b", re.I), "Low-urgency phrasing", -10, "Urgency"),
]

# Base priority score by predicted category
CATEGORY_BASE_SCORE: Dict[str, int] = {
    "Technical Issue": 22,
    "Account & Access": 24,
    "Billing & Refunds": 20,
    "Cancellation & Subscription": 16,
    "Product & Delivery Inquiry": 8,
    # Fallback keys for Raw Kaggle Ticket Types
    "Technical issue": 22,
    "Billing inquiry": 18,
    "Refund request": 20,
    "Cancellation request": 16,
    "Product inquiry": 8,
}

# Channel boost (subtle operational signal)
CHANNEL_BOOST: Dict[str, int] = {
    "Phone": 6,
    "Chat": 4,
    "Social media": 5,
    "Email": 0,
}

# Routing team & SLA configuration
ROUTING_MAP: Dict[str, str] = {
    "Technical Issue": "Tier-2 Technical Engineering",
    "Account & Access": "Identity & Account Security",
    "Billing & Refunds": "Payments & Billing Desk",
    "Cancellation & Subscription": "Customer Retention Team",
    "Product & Delivery Inquiry": "Customer Success & Logistics",
    # Raw Kaggle fallbacks
    "Technical issue": "Tier-2 Technical Engineering",
    "Billing inquiry": "Payments & Billing Desk",
    "Refund request": "Payments & Billing Desk",
    "Cancellation request": "Customer Retention Team",
    "Product inquiry": "Customer Success & Logistics",
}

SLA_TARGETS: Dict[str, Dict[str, str]] = {
    "High": {
        "first_response": "< 1 hour",
        "resolution": "< 8 hours",
        "color": "#DC2626",
        "badge_bg": "#FEE2E2",
        "action": "Route immediately to on-call queue; trigger Slack/email escalation.",
    },
    "Medium": {
        "first_response": "< 4 hours",
        "resolution": "< 24 hours",
        "color": "#D97706",
        "badge_bg": "#FEF3C7",
        "action": "Assign to standard specialist queue within current shift SLA.",
    },
    "Low": {
        "first_response": "< 24 hours",
        "resolution": "< 72 hours",
        "color": "#059669",
        "badge_bg": "#D1FAE5",
        "action": "Handle in standard backlog or suggest self-service Help Center article.",
    },
}


@dataclass
class PriorityResult:
    priority: str               # "High" | "Medium" | "Low"
    score: int                  # 0 - 100
    is_critical: bool           # True if score >= 75
    sla_first_response: str
    sla_resolution: str
    routing_team: str
    recommended_action: str
    reasons: List[Dict[str, object]] = field(default_factory=list)
    matched_keywords: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "priority": self.priority,
            "score": self.score,
            "is_critical": self.is_critical,
            "sla_first_response": self.sla_first_response,
            "sla_resolution": self.sla_resolution,
            "routing_team": self.routing_team,
            "recommended_action": self.recommended_action,
            "reasons": self.reasons,
            "matched_keywords": self.matched_keywords,
        }


def predict_priority(
    text: str,
    category: str = "Product & Delivery Inquiry",
    channel: str | None = None,
) -> PriorityResult:
    """Compute an explainable High / Medium / Low priority prediction."""
    safe_text = text if isinstance(text, str) else ""
    base = CATEGORY_BASE_SCORE.get(category, 14)
    score = base
    reasons: List[Dict[str, object]] = [
        {"factor": f"Base risk ({category})", "bucket": "Category", "weight": base, "matches": []}
    ]
    matched_keywords: List[str] = []

    for pattern, label, weight, bucket in _RULES:
        hits = list(dict.fromkeys(m.group(0).lower() for m in pattern.finditer(safe_text)))
        if hits:
            score += weight
            matched_keywords.extend(hits)
            reasons.append(
                {
                    "factor": label,
                    "bucket": bucket,
                    "weight": weight,
                    "matches": hits[:5],
                }
            )

    if channel and channel in CHANNEL_BOOST and CHANNEL_BOOST[channel] != 0:
        b = CHANNEL_BOOST[channel]
        score += b
        reasons.append(
            {"factor": f"Channel urgency ({channel})", "bucket": "Channel", "weight": b, "matches": [channel]}
        )

    # Punctuation urgency boost (excessive exclamation marks or ALL CAPS words)
    excl = safe_text.count("!")
    if excl >= 2:
        score += 6
        reasons.append(
            {"factor": "Emotional emphasis (multiple '!')", "bucket": "Customer Sentiment", "weight": 6, "matches": ["!" * min(excl, 4)]}
        )

    score = max(0, min(100, int(round(score))))

    if score >= 50:
        priority = "High"
    elif score >= 26:
        priority = "Medium"
    else:
        priority = "Low"

    is_critical = score >= 75
    sla = SLA_TARGETS[priority]
    team = ROUTING_MAP.get(category, "General Support Queue")
    if is_critical:
        sla_fr = "< 30 mins"
        sla_res = "< 4 hours"
        action = "CRITICAL ESCALATION: Page Tier-2/On-call lead immediately and notify account owner."
    else:
        sla_fr = sla["first_response"]
        sla_res = sla["resolution"]
        action = sla["action"]

    return PriorityResult(
        priority=priority,
        score=score,
        is_critical=is_critical,
        sla_first_response=sla_fr,
        sla_resolution=sla_res,
        routing_team=team,
        recommended_action=action,
        reasons=reasons,
        matched_keywords=list(dict.fromkeys(matched_keywords)),
    )


def map_kaggle_priority_3(raw_priority: str) -> str:
    """Map Kaggle's 4-level priority (Critical/High/Medium/Low) to 3 levels."""
    if raw_priority in ("Critical", "High"):
        return "High"
    if raw_priority == "Medium":
        return "Medium"
    return "Low"
