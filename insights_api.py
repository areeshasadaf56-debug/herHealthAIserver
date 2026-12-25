"""
insights_api.py

POST /insights -- "Saheli noticed": a short weekly read of the patterns
the app found in her own logs, written warmly in English or Urdu.

PRIVACY: the app works out the patterns on the phone and sends only a
small numeric/label summary (cycle lengths, which symptoms cluster in
which phase, mood counts). No diary text, chat history, name or email is
sent, and nothing is stored here. Requires a valid session like /chat,
and Premium (402 with code "premium_required" otherwise).

The model never diagnoses. It may set see_doctor=true with a short
reason when the summary shows something commonly worth a check-up
(e.g. cycles under 21 or over 35 days, very heavy or long periods).
"""

import json
import logging

from flask import Blueprint, jsonify, request

from auth_utils import json_body, require_auth
from premium import require_premium
import chat_api

insights_bp = Blueprint("insights", __name__)
log = logging.getLogger(__name__)

MAX_PATTERNS = 12
MAX_SUMMARY_CHARS = 4000

SYSTEM_PROMPT = """You are Saheli, the caring companion inside Wellness Saheli, a women's health app.
You receive a short summary of patterns the app found in ONE user's own cycle, symptom and mood logs.
Write her weekly "Saheli noticed" card.

Rules:
- Return ONLY a JSON object: {"headline": str, "insights": [{"title": str, "body": str}], "see_doctor": bool, "see_doctor_reason": str or null}.
- 2 to 4 insights. Each title at most 6 words. Each body 1 to 2 short sentences, warm and specific to the numbers given, with one small practical tip where it fits.
- Only talk about patterns that are in the summary. Never invent data. If there is little data, say so kindly and suggest what to log.
- You are not a doctor. Never diagnose or name a condition she "has". No medicines or doses.
- Set see_doctor to true only for: cycles shorter than 21 or longer than 35 days, cycle length varying by more than 9 days, periods longer than 7 days, frequent heavy flow, or no period for over 60 days. Then give one gentle sentence in see_doctor_reason.
- Headline: one friendly line, at most 10 words.
"""


def _language_line(language):
    if language == "ur":
        return (
            "\nWrite every string in natural, warm Urdu (اردو) script. "
            "Keep the JSON keys in English."
        )
    return "\nWrite in simple, warm English."


def _parse(content):
    """Pulls the JSON object out of the model reply, tolerating code
    fences or stray text around it."""
    text = (content or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    raw_items = data.get("insights")
    if not isinstance(raw_items, list):
        return None
    items = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        body = str(item.get("body") or "").strip()
        if title and body:
            items.append({"title": title[:80], "body": body[:400]})
    if not items:
        return None
    reason = data.get("see_doctor_reason")
    return {
        "headline": str(data.get("headline") or "").strip()[:120],
        "insights": items[:4],
        "see_doctor": chat_api.ai_flag(data.get("see_doctor")),
        "see_doctor_reason": str(reason).strip()[:300] if reason else None,
    }


@insights_bp.route("/insights", methods=["POST", "OPTIONS"])
@require_auth
@require_premium
def insights():
    """
    Body: {
        "language": "en" | "ur",
        "summary": {
            "days_covered": 90,
            "logged_days": 41,
            "cycle_lengths": [28, 31, 27],
            "period_lengths": [5, 6, 5],
            "current_cycle_day": 12, "current_phase": "Follicular",
            "patterns": ["Headache: 6 of 8 logs in the luteal phase", ...],
            "moods": {"Tired": 9, "Happy": 4},
            "flow": {"Heavy": 4, "Medium": 7}
        }
    }
    Returns: {"headline", "insights": [{"title", "body"}], "see_doctor", "see_doctor_reason"}
    """
    if request.method == "OPTIONS":
        return "", 204

    body = json_body()
    summary = body.get("summary")
    if not isinstance(summary, dict):
        return jsonify({"detail": "summary is required"}), 422
    language = body.get("language", "en")

    patterns = summary.get("patterns")
    if isinstance(patterns, list):
        summary["patterns"] = [str(p)[:200] for p in patterns[:MAX_PATTERNS]]
    summary_json = json.dumps(summary, ensure_ascii=False)
    if len(summary_json) > MAX_SUMMARY_CHARS:
        return jsonify({"detail": "summary is too large"}), 413

    try:
        client = chat_api._get_client()
    except RuntimeError:
        log.exception("insights: the AI is not configured")
        return jsonify({"detail": "Saheli couldn't look at your patterns just now. Please try again later."}), 503

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT + _language_line(language)},
        {"role": "user", "content": "Her summary:\n" + summary_json},
    ]
    try:
        response = client.chat.completions.create(
            model=chat_api.MODEL_NAME,
            max_tokens=700,
            response_format={"type": "json_object"},
            messages=messages,
        )
        content = response.choices[0].message.content
    except Exception:
        log.exception("insights: AI call failed")
        return jsonify({"detail": "Saheli couldn't look at your patterns just now. Please try again later."}), 502

    parsed = _parse(content)
    if parsed is None:
        log.warning("insights: unusable model reply")
        return jsonify({"detail": "Saheli couldn't look at your patterns just now. Please try again later."}), 502
    return jsonify(parsed)
