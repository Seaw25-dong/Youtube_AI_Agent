"""Smart publish slot calculator for channel calendars (Phase 2 / Consolidated v1.1).

Prevents overlapping uploads by honoring channels.schedule_policy_json:
  - preferred_days: e.g., ["MON", "WED", "FRI"]
  - preferred_hours: e.g., ["19:00", "20:30"] (interpreted in device local timezone)
  - min_gap_hours: minimum hours required between any two scheduled videos (e.g., 18)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional

WEEKDAY_NAMES: tuple[str, ...] = (
    "MON",
    "TUE",
    "WED",
    "THU",
    "FRI",
    "SAT",
    "SUN",
)

DEFAULT_SCHEDULE_POLICY: dict[str, Any] = {
    "preferred_days": ["MON", "WED", "FRI", "SUN"],
    "preferred_hours": ["19:00"],
    "min_gap_hours": 18,
}


def parse_iso_utc(ts: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC datetime."""
    if not ts or not ts.strip():
        return None
    cleaned = ts.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def validate_slot_gap(
    candidate_utc: datetime,
    existing_slots_utc: list[datetime],
    min_gap_hours: int = 18,
) -> tuple[bool, Optional[str]]:
    """Verify candidate_utc maintains at least min_gap_hours from all existing slots."""
    if min_gap_hours <= 0:
        return True, None

    min_delta = timedelta(hours=min_gap_hours)
    for booked in existing_slots_utc:
        diff = abs(candidate_utc - booked)
        if diff < min_delta:
            diff_hours = diff.total_seconds() / 3600.0
            booked_str = booked.strftime("%Y-%m-%d %H:%M UTC")
            return (
                False,
                f"Xung đột khoảng cách lịch đăng: cách video lúc `{booked_str}` chỉ "
                f"`{diff_hours:.1f}h` (yêu cầu tối thiểu `{min_gap_hours}h`).",
            )
    return True, None


def calculate_next_slots(
    policy: Optional[dict[str, Any]],
    existing_slots_utc: list[datetime],
    *,
    count: int = 3,
    reference_now: Optional[datetime] = None,
) -> list[datetime]:
    """Calculate the next `count` conflict-free publish datetimes (returned in local tz)."""
    cfg = dict(DEFAULT_SCHEDULE_POLICY)
    if policy:
        if policy.get("preferred_days"):
            cfg["preferred_days"] = policy["preferred_days"]
        if policy.get("preferred_hours"):
            cfg["preferred_hours"] = policy["preferred_hours"]
        if policy.get("min_gap_hours") is not None:
            cfg["min_gap_hours"] = int(policy["min_gap_hours"])

    allowed_days = {str(d).upper() for d in cfg["preferred_days"]}
    if not allowed_days:
        allowed_days = set(DEFAULT_SCHEDULE_POLICY["preferred_days"])

    parsed_times: list[tuple[int, int]] = []
    for raw_hm in cfg["preferred_hours"]:
        parts = str(raw_hm).strip().split(":")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            h, m = int(parts[0]), int(parts[1])
            if 0 <= h <= 23 and 0 <= m <= 59:
                parsed_times.append((h, m))
    if not parsed_times:
        parsed_times = [(19, 0)]
    parsed_times.sort()

    min_gap = max(1, int(cfg.get("min_gap_hours", 18)))

    local_now = (reference_now or datetime.now().astimezone())
    local_tz = local_now.tzinfo or timezone.utc
    earliest_utc = local_now.astimezone(timezone.utc) + timedelta(minutes=15)

    booked_utc = list(existing_slots_utc)
    chosen_local: list[datetime] = []

    for day_offset in range(0, 60):
        day_date = (local_now + timedelta(days=day_offset)).date()
        weekday_code = WEEKDAY_NAMES[day_date.weekday()]
        if weekday_code not in allowed_days:
            continue

        for hour, minute in parsed_times:
            candidate_local = datetime(
                day_date.year,
                day_date.month,
                day_date.day,
                hour,
                minute,
                0,
                tzinfo=local_tz,
            )
            candidate_utc = candidate_local.astimezone(timezone.utc)
            if candidate_utc < earliest_utc:
                continue

            ok, _ = validate_slot_gap(candidate_utc, booked_utc, min_gap_hours=min_gap)
            if ok:
                chosen_local.append(candidate_local)
                booked_utc.append(candidate_utc)
                if len(chosen_local) >= count:
                    return chosen_local

    return chosen_local
