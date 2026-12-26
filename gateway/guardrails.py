"""Guardrails: PII redaction (English + Hindi Devanagari), blocked topics, and JSON-schema validation."""

import json
import re
from typing import Any, Optional


class PolicyViolationError(Exception):
    def __init__(self, message: str, topic: Optional[str] = None):
        super().__init__(message)
        self.message = message
        self.topic = topic


# Regex patterns for Indian & standard PII
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
AADHAAR_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
PHONE_RE = re.compile(r"(?:(?:\+91[\s-]?|0)?[6-9]\d{9}\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b)")

# Bonus: Hindi Devanagari digits & PII context patterns
DEVANAGARI_AADHAAR_RE = re.compile(r"[०-९]{4}[\s-]?[०-९]{4}[\s-]?[०-९]{4}")
DEVANAGARI_PHONE_RE = re.compile(r"(?:\+९१[\s-]?)?[६-९][०-९]{9}")
HINDI_CONTEXT_PII_RE = re.compile(
    r"(?:आधार|पैन|फ़ोन|फोन|मोबाइल)\s*(?:नंबर|संख्या|कार्ड)?\s*[:：\-]?\s*([A-Z0-9०-९\-\s]{6,18})"
)


def redact_pii(text: str) -> tuple[str, int]:
    """Redacts phone, email, Aadhaar, PAN, and Hindi Devanagari PII from text."""
    if not text:
        return text, 0
    count = 0

    def _sub(pattern: re.Pattern[str], repl: str, s: str) -> str:
        nonlocal count
        s, n = pattern.subn(repl, s)
        count += n
        return s

    out = text
    out = _sub(EMAIL_RE, "[REDACTED_EMAIL]", out)
    out = _sub(PAN_RE, "[REDACTED_PAN]", out)
    out = _sub(AADHAAR_RE, "[REDACTED_AADHAAR]", out)
    out = _sub(PHONE_RE, "[REDACTED_PHONE]", out)
    out = _sub(DEVANAGARI_AADHAAR_RE, "[REDACTED_HINDI_AADHAAR]", out)
    out = _sub(DEVANAGARI_PHONE_RE, "[REDACTED_HINDI_PHONE]", out)
    out = _sub(HINDI_CONTEXT_PII_RE, "[REDACTED_HINDI_PII]", out)
    return out, count


def redact_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    total_redactions = 0
    cleaned: list[dict[str, Any]] = []
    for m in messages:
        copy_m = dict(m)
        if isinstance(copy_m.get("content"), str):
            redacted, n = redact_pii(copy_m["content"])
            copy_m["content"] = redacted
            total_redactions += n
        cleaned.append(copy_m)
    return cleaned, total_redactions


def check_blocked_topics(messages: list[dict[str, Any]], blocked_topics: list[str]) -> None:
    if not blocked_topics:
        return
    combined = " ".join(str(m.get("content") or "") for m in messages).lower()
    for topic in blocked_topics:
        t = topic.strip().lower()
        if t and t in combined:
            raise PolicyViolationError(f"Request blocked by policy: topic '{topic}' is prohibited.", topic=topic)


def validate_json_schema(data: Any, schema: dict[str, Any], path: str = "$") -> Optional[str]:
    """Lightweight recursive JSON Schema validator returning error string or None if valid."""
    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(data, dict):
            return f"{path}: expected object, got {type(data).__name__}"
        for req in schema.get("required", []):
            if req not in data:
                return f"{path}: missing required property '{req}'"
        props = schema.get("properties", {})
        for k, v in data.items():
            if k in props:
                err = validate_json_schema(v, props[k], f"{path}.{k}")
                if err:
                    return err
            elif schema.get("additionalProperties") is False:
                return f"{path}: additional property '{k}' not allowed"
    elif expected_type == "array":
        if not isinstance(data, list):
            return f"{path}: expected array, got {type(data).__name__}"
        if "items" in schema:
            for idx, item in enumerate(data):
                err = validate_json_schema(item, schema["items"], f"{path}[{idx}]")
                if err:
                    return err
    elif expected_type == "string":
        if not isinstance(data, str):
            return f"{path}: expected string, got {type(data).__name__}"
        if "minLength" in schema and len(data) < schema["minLength"]:
            return f"{path}: string shorter than minLength {schema['minLength']}"
    elif expected_type == "integer":
        if not isinstance(data, int) or isinstance(data, bool):
            return f"{path}: expected integer, got {type(data).__name__}"
    elif expected_type == "number":
        if not isinstance(data, (int, float)) or isinstance(data, bool):
            return f"{path}: expected number, got {type(data).__name__}"
    elif expected_type == "boolean":
        if not isinstance(data, bool):
            return f"{path}: expected boolean, got {type(data).__name__}"

    if "enum" in schema and data not in schema["enum"]:
        return f"{path}: value {data!r} not in enum {schema['enum']}"
    return None


def check_response_against_schema(content: Optional[str], response_format: Optional[dict[str, Any]]) -> Optional[str]:
    if not response_format or response_format.get("type") != "json_schema":
        return None
    schema = (response_format.get("json_schema") or {}).get("schema")
    if not schema:
        return None
    if not content:
        return "Empty response content; expected valid JSON"
    try:
        parsed = json.loads(content)
    except Exception as exc:
        return f"Invalid JSON: {exc}"
    return validate_json_schema(parsed, schema)
