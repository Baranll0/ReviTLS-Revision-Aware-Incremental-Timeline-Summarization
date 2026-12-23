"""Resolve day-level date expressions in news text without a model.

Covers what newswire uses: "April 20, 2010", "20 April", "2010-04-20", "on Tuesday", "yesterday", "last Friday".
Expressions coarser than a day ("last month", "in 2009") are ignored.
"""

import re
from datetime import date, timedelta

_MONTHS = {m: i for i, m in enumerate(
    ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"), 1)}
_MONTHS |= {m[:3]: i for m, i in list(_MONTHS.items())} | {"sept": 9}
_DAYS = {d: i for i, d in enumerate(("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"))}
_M = r"(?P<{0}>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b\.?"
_DATE = re.compile(
    r"\b(?P<iso>(?:19|20)\d\d-\d\d-\d\d)\b"
    rf"|\b{_M.format('m1')} ?(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?\b(?! ?[:%]|,\d{{3}})(?: ?,? ?(?P<y1>(?:19|20)\d\d)\b)?"
    rf"|\b(?P<d2>\d{{1,2}})(?:st|nd|rd|th)? (?:of )?{_M.format('m2')}(?: ?,? ?(?P<y2>(?:19|20)\d\d)\b)?"
    r"|\b(?:(?P<rel>last|next|this|every|each) )?(?P<wd>Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b"
    r"|\b(?P<word>today|yesterday|tomorrow|tonight|last night)\b",
    re.IGNORECASE,
)
_FUTURE = re.compile(r"\b(?:will|would|next|until|by|expected|scheduled|plans?|due|set) (?:\w+ ){0,4}$", re.IGNORECASE)
_DENIED = re.compile(r"\b(?:not|rather than|instead of) (?:on )?$", re.IGNORECASE)
_OFFSET = {"today": 0, "tonight": 0, "yesterday": -1, "last night": -1, "tomorrow": 1}


def _make(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def explicit_dates(text: str, published: date) -> set[date]:
    """Days written as a calendar date; weekdays and "yesterday" are left out, as is "not 4 March"."""
    return {
        d for m in _DATE.finditer(text) if (m["iso"] or m["m1"] or m["m2"]) and not _DENIED.search(text[: m.start()])
        for d in resolve_dates(m.group(0), published)
    }


def resolve_dates(sentence: str, published: date) -> list[date]:
    """Distinct days named in ``sentence``, in order of mention, resolved against the publication day."""
    found: list[date] = []
    for m in _DATE.finditer(sentence):
        if _DENIED.search(sentence[: m.start()]):  # "held on 4 March, not 2 March"
            continue
        day: date | None = None
        if m["iso"]:
            y, mo, d = map(int, m["iso"].split("-"))
            day = _make(y, mo, d)
        elif m["m1"] or m["m2"]:
            name = (m["m1"] or m["m2"]).lower()
            if (m["m1"] or m["m2"])[0].islower():  # the verb "may 5", "march 2"
                continue
            mo, d, y = _MONTHS[name[:3]], int(m["d1"] or m["d2"]), m["y1"] or m["y2"]
            if y:
                day = _make(int(y), mo, d)
            else:  # no year: the closest occurrence, preferring the past
                options = [x for x in (_make(published.year + k, mo, d) for k in (-1, 0, 1)) if x]
                day = min(options, key=lambda x: abs((x - published).days) + (60 if x > published else 0), default=None)
        elif m["wd"]:
            if (m["rel"] or "").lower() in ("every", "each"):
                continue
            back = (published.weekday() - _DAYS[m["wd"].lower()]) % 7
            ahead = (m["rel"] or "").lower() == "next" or (back and _FUTURE.search(sentence[: m.start()]))
            day = published + timedelta(days=(7 - back)) if ahead else published - timedelta(days=back)
        elif m["word"]:
            day = published + timedelta(days=_OFFSET[m["word"].lower()])
        if day and day not in found:
            found.append(day)
    return found
