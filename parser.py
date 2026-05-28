"""Heuristic resume parser: PDF -> structured dict for the template.

Strategy:
  1. Read the PDF page by page with pdfplumber, capturing each line's text and
     dominant font size. The font size lets us identify headings reliably even
     when the wording varies between resumes.
  2. Walk the lines top-to-bottom. Lines that look like section headings split
     the document into blocks (contact / summary / education / experience /
     skills / projects / other).
  3. Parse the contact block separately (name, email, phone, links).
  4. For every other block, group its lines into "entries" — an entry starts
     on a line that contains a date range or a recognizable role/company
     pattern; subsequent indented / bullet lines belong to that entry.

The parser deliberately stays conservative: when something is ambiguous it
captures the raw text rather than guessing structure, so the template can
still render it.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pdfplumber


SECTION_KEYWORDS: dict[str, list[str]] = {
    "summary": ["summary", "about me", "about", "profile", "objective", "professional summary"],
    "education": ["education", "academic background", "academics", "qualifications"],
    "experience": [
        "experience",
        "work experience",
        "professional experience",
        "employment",
        "employment history",
        "work history",
        "career history",
    ],
    "skills": [
        "skills",
        "technical skills",
        "technologies",
        "tech stack",
        "core competencies",
        "competencies",
        "expertise",
    ],
    "projects": [
        "projects",
        "personal projects",
        "side projects",
        "selected projects",
        "notable projects",
        "portfolio",
    ],
    "certifications": ["certifications", "certificates", "licenses"],
    "awards": ["awards", "achievements", "honors", "recognition"],
    "publications": ["publications", "papers", "research"],
    "languages": ["languages"],
    "interests": ["interests", "hobbies"],
}

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(
    r"(?:\+?\d{1,3}[\s\-.]?)?(?:\(?\d{2,4}\)?[\s\-.]?)?\d{3}[\s\-.]?\d{3,4}"
)
URL_RE = re.compile(r"(?:https?://|www\.)[^\s,;]+|[A-Za-z0-9\-]+\.(?:com|io|dev|me|org|net|co)(?:/[^\s,;]*)?")
LINKEDIN_RE = re.compile(r"(?:linkedin\.com/in/|linkedin\.com/pub/)([A-Za-z0-9\-_/]+)", re.I)
GITHUB_RE = re.compile(r"github\.com/([A-Za-z0-9\-_]+)(?!/[A-Za-z])", re.I)

# Date patterns: "Jan 2023", "January 2023", "01/2023", "2023", plus ranges with – - — or "to"
MONTHS = (
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
)
YEAR = r"(?:19|20)\d{2}"
DATE_TOKEN = rf"(?:{MONTHS}\s*{YEAR}|\d{{1,2}}/{YEAR}|{YEAR})"
DATE_RANGE_RE = re.compile(
    rf"\b({DATE_TOKEN})\s*(?:[-–—]|to)\s*({DATE_TOKEN}|Present|present|Current|current|Now|now|Ongoing|ongoing)\b"
)
SINGLE_DATE_RE = re.compile(rf"\b{DATE_TOKEN}\b")

BULLET_CHARS = "•●◦‣⁃·○∙▪►▸-*"


@dataclass
class Line:
    text: str
    size: float  # dominant font size in points
    page: int
    y: float  # vertical position (top of line)


@dataclass
class Block:
    kind: str  # one of SECTION_KEYWORDS keys, "contact", or "other"
    heading: str
    lines: list[Line] = field(default_factory=list)


# ---------- PDF extraction ----------

def extract_lines(pdf_path: Path) -> list[Line]:
    """Return all non-empty lines with their dominant font size and position."""
    lines: list[Line] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_idx, page in enumerate(pdf.pages):
            words = page.extract_words(
                extra_attrs=["size"], use_text_flow=True, keep_blank_chars=False
            )
            if not words:
                continue
            # Group words into lines by their `top` coordinate (within 2pt).
            words.sort(key=lambda w: (round(float(w["top"]), 0), float(w["x0"])))
            current_top: float | None = None
            current: list[dict] = []
            for w in words:
                top = float(w["top"])
                if current_top is None or abs(top - current_top) <= 2.5:
                    current.append(w)
                    current_top = top if current_top is None else current_top
                else:
                    lines.append(_make_line(current, page_idx, current_top))
                    current = [w]
                    current_top = top
            if current:
                lines.append(_make_line(current, page_idx, current_top or 0.0))
    return [ln for ln in lines if ln.text.strip()]


def _make_line(words: list[dict], page: int, top: float) -> Line:
    text = " ".join(w["text"] for w in words).strip()
    sizes = [round(float(w.get("size", 0)), 1) for w in words if w.get("size")]
    size = Counter(sizes).most_common(1)[0][0] if sizes else 10.0
    return Line(text=text, size=size, page=page, y=top)


# ---------- section splitting ----------

def _classify_heading(text: str) -> str | None:
    t = re.sub(r"[^a-z\s]", "", text.lower()).strip()
    if not t or len(t) > 40:
        return None
    for kind, keywords in SECTION_KEYWORDS.items():
        for kw in keywords:
            if t == kw or t.startswith(kw + " ") or t.endswith(" " + kw) or t == kw + "s":
                return kind
    return None


def split_into_blocks(lines: list[Line]) -> list[Block]:
    """Split lines into blocks delimited by heading lines.

    A line is a heading if:
      - Its lowercased text matches a known section keyword, OR
      - Its font size is meaningfully larger than the body size AND it looks
        like a heading (short, mostly letters).
    """
    if not lines:
        return []

    body_size = Counter(ln.size for ln in lines).most_common(1)[0][0]

    blocks: list[Block] = [Block(kind="contact", heading="")]
    for ln in lines:
        classified = _classify_heading(ln.text)
        is_larger = ln.size >= body_size + 1.0
        looks_like_heading = (
            classified is not None
            or (
                is_larger
                and len(ln.text) <= 40
                and re.match(r"^[A-Za-z][A-Za-z &/\-]*$", ln.text)
            )
        )
        if looks_like_heading and classified:
            blocks.append(Block(kind=classified, heading=ln.text.strip()))
        elif looks_like_heading and len(blocks) > 1:
            # Unknown but heading-looking — start an "other" block.
            blocks.append(Block(kind="other", heading=ln.text.strip()))
        else:
            blocks[-1].lines.append(ln)
    return blocks


# ---------- contact parsing ----------

def parse_contact(block: Block, all_lines: list[Line]) -> dict[str, Any]:
    """Extract name + contact links. The name is the largest-font line near the top."""
    contact: dict[str, Any] = {
        "name": "",
        "title": "",
        "email": "",
        "phone": "",
        "linkedin": "",
        "github": "",
        "website": "",
        "location": "",
        "links": [],
    }
    top_lines = block.lines or all_lines[:8]

    if top_lines:
        # Name = largest font among the first ~6 lines, fallback to first line.
        head = top_lines[:6]
        biggest = max(head, key=lambda ln: ln.size)
        contact["name"] = biggest.text.strip()
        # Title is often the line immediately after the name if it's not contact info.
        try:
            idx = head.index(biggest)
            if idx + 1 < len(head):
                candidate = head[idx + 1].text.strip()
                if not EMAIL_RE.search(candidate) and not URL_RE.search(candidate):
                    contact["title"] = candidate
        except ValueError:
            pass

    blob = " ".join(ln.text for ln in top_lines)

    if m := EMAIL_RE.search(blob):
        contact["email"] = m.group(0)
    if m := PHONE_RE.search(blob.replace(contact["email"], "")):
        phone = m.group(0).strip()
        # Filter out things that look like years (e.g. "2023").
        if len(re.sub(r"\D", "", phone)) >= 7:
            contact["phone"] = phone
    if m := LINKEDIN_RE.search(blob):
        slug = m.group(1).rstrip("/")
        contact["linkedin"] = f"https://linkedin.com/in/{slug}"
    if m := GITHUB_RE.search(blob):
        contact["github"] = f"https://github.com/{m.group(1)}"

    # Strip emails before URL extraction so `name@gmail.com` doesn't surface
    # `gmail.com` as the personal website.
    blob_no_email = EMAIL_RE.sub(" ", blob)
    # Other URLs that aren't linkedin/github -> website / generic links.
    for u in URL_RE.findall(blob_no_email):
        if "linkedin" in u.lower() or "github" in u.lower():
            continue
        if u.endswith(".") or u.endswith(","):
            u = u[:-1]
        url = u if u.startswith("http") else f"https://{u.lstrip('www.')}"
        if not contact["website"]:
            contact["website"] = url
        else:
            contact["links"].append(url)

    return contact


# ---------- entry grouping inside non-contact sections ----------

def _line_is_bullet(text: str) -> bool:
    return bool(text) and text[0] in BULLET_CHARS


def _group_entries(lines: list[Line]) -> list[dict[str, Any]]:
    """State-machine grouping that handles wrapped (multi-line) bullets.

    Each returned entry is::

        {"headers": [str, ...], "bullets": [str, ...]}

    Entry boundaries fire on any of these signals (in priority order):
      1. A line whose font size exceeds the block's body size — i.e. the line
         is set larger / bolder than body text. This is the most reliable
         signal across resume layouts.
      2. After bullets, a non-bullet line with a date range (new role line).
      3. A dated line when the prior entry already contained a dated header
         (handles bullet-less sections like education).

    Without those signals we treat a non-bullet line as either an additional
    header line or — when bullets are already open — a continuation of the
    previous wrapped bullet.
    """
    entries: list[dict[str, Any]] = []
    cur_headers: list[str] = []
    cur_bullets: list[str] = []
    seen_bullet = False

    body_size = Counter(ln.size for ln in lines).most_common(1)[0][0] if lines else 10.0

    def flush() -> None:
        nonlocal cur_headers, cur_bullets, seen_bullet
        if cur_headers or cur_bullets:
            entries.append({"headers": cur_headers, "bullets": cur_bullets})
        cur_headers = []
        cur_bullets = []
        seen_bullet = False

    for ln in lines:
        text = ln.text.strip()
        if not text:
            continue
        if _line_is_bullet(text):
            cur_bullets.append(text.lstrip(BULLET_CHARS).strip())
            seen_bullet = True
            continue

        has_date_range = bool(DATE_RANGE_RE.search(text))
        is_larger_font = ln.size >= body_size + 0.5
        has_prior_content = bool(cur_headers or cur_bullets)
        prior_had_dated_header = any(DATE_RANGE_RE.search(h) for h in cur_headers)

        new_entry = has_prior_content and (
            is_larger_font
            or (seen_bullet and has_date_range)
            or (has_date_range and prior_had_dated_header)
        )

        if new_entry:
            flush()
            cur_headers.append(text)
            continue

        if seen_bullet:
            # Non-bullet line, no boundary signal: append to last bullet.
            if cur_bullets:
                cur_bullets[-1] = (cur_bullets[-1] + " " + text).strip()
            else:
                cur_headers.append(text)
        else:
            cur_headers.append(text)

    flush()
    return entries


def _parse_dates(text: str) -> tuple[str, str]:
    if m := DATE_RANGE_RE.search(text):
        return m.group(1), m.group(2)
    if m := SINGLE_DATE_RE.search(text):
        return m.group(0), ""
    return "", ""


def _strip_dates(text: str) -> str:
    out = DATE_RANGE_RE.sub("", text)
    out = SINGLE_DATE_RE.sub("", out)
    return re.sub(r"\s{2,}", " ", out).strip(" |,-–—·•")


def _split_header(header_text: str) -> tuple[str, str]:
    """Split a header line into (primary, secondary) at common separators."""
    cleaned = _strip_dates(header_text)
    for sep in ["|", "—", "–", " - ", "·", ",  ", " at ", " @ "]:
        if sep in cleaned:
            parts = [p.strip() for p in cleaned.split(sep, 1)]
            return parts[0], parts[1] if len(parts) > 1 else ""
    return cleaned, ""


def _all_dates(texts: list[str]) -> tuple[str, str]:
    for t in texts:
        s, e = _parse_dates(t)
        if s:
            return s, e
    return "", ""


def parse_experience_block(block: Block) -> list[dict[str, Any]]:
    """Each entry typically has a "Company | Location  ...  Date" line and a
    "Role" line under it, followed by bullets. We assign the dated line to
    company and the undated line to role."""
    out: list[dict[str, Any]] = []
    for entry in _group_entries(block.lines):
        headers = entry["headers"]
        bullets = entry["bullets"]
        if not headers and not bullets:
            continue
        start, end = _all_dates(headers)

        dated_idx = next(
            (i for i, h in enumerate(headers) if DATE_RANGE_RE.search(h) or SINGLE_DATE_RE.search(h)),
            None,
        )
        if dated_idx is not None:
            company = _strip_dates(headers[dated_idx])
            other = [h for i, h in enumerate(headers) if i != dated_idx]
            role = " · ".join(other) if other else ""
        else:
            # No date in any header — fall back to first=role, rest=company.
            role = headers[0] if headers else ""
            company = " · ".join(headers[1:])
        out.append(
            {
                "role": role,
                "company": company,
                "start": start,
                "end": end,
                "bullets": bullets,
            }
        )
    return out


def parse_education_block(block: Block) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for entry in _group_entries(block.lines):
        headers = entry["headers"]
        bullets = entry["bullets"]
        if not headers and not bullets:
            continue
        start, end = _all_dates(headers)

        dated_idx = next(
            (i for i, h in enumerate(headers) if DATE_RANGE_RE.search(h) or SINGLE_DATE_RE.search(h)),
            None,
        )
        if dated_idx is not None:
            institution = _strip_dates(headers[dated_idx])
            others = [h for i, h in enumerate(headers) if i != dated_idx]
            degree = " · ".join(others)
        else:
            institution = headers[0] if headers else ""
            degree = " · ".join(headers[1:])
        out.append(
            {
                "institution": institution,
                "degree": degree,
                "start": start,
                "end": end,
                "details": bullets,
            }
        )
    return out


def parse_projects_block(block: Block) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for entry in _group_entries(block.lines):
        headers = entry["headers"]
        bullets = entry["bullets"]
        if not headers and not bullets:
            continue
        title_line = headers[0] if headers else ""
        name, tech = _split_header(title_line)
        # Any further header lines become description text.
        extra_desc = " ".join(headers[1:]).strip()
        description = extra_desc
        if not description and bullets:
            description, *bullets = bullets

        joined = " ".join([title_line, extra_desc] + bullets)
        links: list[str] = []
        for u in URL_RE.findall(joined):
            if u.endswith(".") or u.endswith(","):
                u = u[:-1]
            url = u if u.startswith("http") else f"https://{u}"
            if url not in links:
                links.append(url)
        out.append(
            {
                "name": name,
                "tech": tech,
                "description": description,
                "bullets": bullets,
                "links": links,
            }
        )
    return out


# Common skill-category labels. Many resumes set these in bold without a colon,
# so they arrive concatenated with the first item ("Languages Java"). We
# recover the grouping by stripping known labels off the front of items.
SKILL_LABELS = [
    "Programming Languages",
    "Languages",
    "Web Development",
    "Web",
    "Frontend",
    "Backend",
    "Frameworks",
    "Libraries",
    "Frameworks and Libraries",
    "Cloud and DevOps",
    "Cloud",
    "DevOps",
    "Infrastructure",
    "Tools",
    "Tools and Platforms",
    "Technologies",
    "Databases",
    "Database",
    "Operating Systems",
    "Concepts",
    "Soft Skills",
    "Other",
]


def _regroup_skills(items: list[str]) -> list[dict[str, Any]]:
    """Split a flat skills list into groups whenever an item begins with a
    known category label (e.g. 'Languages Java' -> group 'Languages' starts)."""
    sorted_labels = sorted(SKILL_LABELS, key=len, reverse=True)
    groups: list[dict[str, Any]] = []
    current_label = "Skills"
    current_items: list[str] = []
    for raw in items:
        item = raw.strip().rstrip(".,")
        matched = None
        for label in sorted_labels:
            if item.lower() == label.lower():
                matched = (label, "")
                break
            prefix = label.lower() + " "
            if item.lower().startswith(prefix):
                matched = (label, item[len(label) + 1 :].strip())
                break
        if matched:
            if current_items:
                groups.append({"label": current_label, "items": current_items})
            current_label, first = matched
            current_items = [first] if first else []
        else:
            if item:
                current_items.append(item)
    if current_items:
        groups.append({"label": current_label, "items": current_items})
    return groups


def parse_skills_block(block: Block) -> list[dict[str, Any]]:
    """Parse skills as either a flat list or category groups.

    If lines look like "Languages: Python, Go, JS" we keep that grouping.
    Otherwise we flatten everything and try to recover groups from known
    category labels appearing inline (`Languages Java, Kotlin, ...`).
    """
    groups: list[dict[str, Any]] = []
    flat: list[str] = []
    for ln in block.lines:
        text = ln.text.strip().lstrip(BULLET_CHARS).strip()
        if not text:
            continue
        if ":" in text and len(text.split(":", 1)[0]) <= 30:
            label, items = text.split(":", 1)
            tokens = [t.strip().rstrip(".,") for t in re.split(r"[,;/|]", items) if t.strip()]
            if tokens:
                groups.append({"label": label.strip(), "items": tokens})
            continue
        flat.extend(t.strip() for t in re.split(r"[,;/|·•]", text) if t.strip())
    if flat:
        groups.extend(_regroup_skills(flat))
    return groups


def parse_generic_block(block: Block) -> list[str]:
    return [
        ln.text.strip().lstrip(BULLET_CHARS).strip()
        for ln in block.lines
        if ln.text.strip()
    ]


# ---------- top-level ----------

def parse_resume(pdf_path: Path) -> dict[str, Any]:
    lines = extract_lines(pdf_path)
    blocks = split_into_blocks(lines)

    data: dict[str, Any] = {
        "contact": {},
        "summary": "",
        "experience": [],
        "education": [],
        "projects": [],
        "skills": [],
        "other": [],
    }

    for block in blocks:
        if block.kind == "contact":
            data["contact"] = parse_contact(block, lines)
        elif block.kind == "summary":
            data["summary"] = " ".join(ln.text.strip() for ln in block.lines)
        elif block.kind == "experience":
            data["experience"].extend(parse_experience_block(block))
        elif block.kind == "education":
            data["education"].extend(parse_education_block(block))
        elif block.kind == "projects":
            data["projects"].extend(parse_projects_block(block))
        elif block.kind == "skills":
            data["skills"].extend(parse_skills_block(block))
        else:
            items = parse_generic_block(block)
            if items:
                data["other"].append({"heading": block.heading, "items": items})

    return data
