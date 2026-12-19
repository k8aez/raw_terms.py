#!/usr/bin/env python3
"""
raw_terms.py - Production candidate-ingestion CLI for Handokoro.

Zero-dependency (Python stdlib only), keep-alive paste normalizer supporting:
  - Ollama / Markdown lists (headings, bolded terms, numbered/bulleted lists, fences)
  - NotebookLM / Gemini pastes (citation numbers, orphan numbers, continuation fragments,
    unheaded section titles)
  - ANSI / bracketed-paste noise from SSH / tmux / screen
  - Multi-script citation stripping (Latin, Cyrillic, Greek, Hebrew, Arabic, CJK)
  - Optional --config JSON (global + per-domain canonical_map and denylist)
  - Optional opt-in shaping: --max-per-letter, --no-az-run, --diff-log, --split-slashes
  - Audit logging (--jsonl) and built-in --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PEDAGOGY_HEADINGS = (
    "learning",
    "pedagogical",
    "study",
    "textbook",
    "review",
    "used for",
    "summary",
    "references",
    "sources",
)

# Matches ANSI CSI/OSC sequences including bracketed paste markers (\x1b[200~MULTI_SPACE_RE = re.compile(r"\s+")
ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-?]*[ -/]*[@-~])")
BULLET_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+(.*)$")
HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.*)$")
BOLD_COLON_RE = re.compile(r"^\*\*(.+?)\*\*\s*:")
BOLD_ONLY_RE = re.compile(r"^\*\*(.+?)\*\*")
INLINE_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
BALANCED_PAREN_RE = re.compile(r"\s*\([^()]*\)")
UNCLOSED_PAREN_RE = re.compile(r"\s*\([^)]*$")
MULTI_SPACE_RE = re.compile(r"\s+")
CITATION_TAIL_RE = re.compile(r"(?<=[\w\)\]])\d{1,3}(?=$|\s)")
ORPHAN_NUM_RE = re.compile(r"^\d{1,3}$")
CONTINUATION_RE = re.compile(r"^(?:\(|and\s+|or\s+)", re.I)
FOOTER_INTRO_RE = re.compile(
    r"^(?:this list|these terms|you can use this|drawn from your sources)\b.*:\s*$",
    re.I,
)
SLASH_SPLIT_RE = re.compile(r"\s+/\s+|(?<=[^\W\d_])/(?=[^\W\d_])")
VS_SPLIT_RE = re.compile(r"\s+\bvs\.?\b\s+", re.I)
SENTENCE_VERBS_RE = re.compile(r"\b(?:is|are|was|were|be|been|being|can|may|should)\b", re.I)

# Known fixed pairs that --split-slashes should NOT break apart by default
PROTECTED_SLASH_PAIRS = {
    "u-verb / ru-verb",
    "u-verb/ru-verb",
    "linear time view / monochronic vs. cyclical time view",
}


@dataclass
class DomainConfig:
    canonical_map: dict[str, str] = field(default_factory=dict)
    deny_exact: set[str] = field(default_factory=set)
    deny_regex: list[re.Pattern[str]] = field(default_factory=list)


@dataclass
class PipelineConfig:
    global_cfg: DomainConfig = field(default_factory=DomainConfig)
    domains: dict[str, DomainConfig] = field(default_factory=dict)


@dataclass
class DiffStats:
    raw_bullets: int = 0
    extracted_candidates: int = 0
    canonicalized: int = 0
    dropped_orphan: int = 0
    dropped_fragment: int = 0
    dropped_pedagogy: int = 0
    dropped_denylist: int = 0
    dropped_duplicate: int = 0
    dropped_length: int = 0
    dropped_letter_cap: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "raw_bullets": self.raw_bullets,
            "extracted_candidates": self.extracted_candidates,
            "canonicalized": self.canonicalized,
            "dropped_orphan": self.dropped_orphan,
            "dropped_fragment": self.dropped_fragment,
            "dropped_pedagogy": self.dropped_pedagogy,
            "dropped_denylist": self.dropped_denylist,
            "dropped_duplicate": self.dropped_duplicate,
            "dropped_length": self.dropped_length,
            "dropped_letter_cap": self.dropped_letter_cap,
        }


def _compile_domain_cfg(raw: dict[str, Any] | None) -> DomainConfig:
    if not raw:
        return DomainConfig()
    canon = {
        str(k).casefold(): str(v).strip()
        for k, v in (raw.get("canonical_map") or {}).items()
        if str(k).strip() and str(v).strip()
    }
    deny_raw = raw.get("denylist") or []
    deny_exact: set[str] = set()
    deny_regex: list[re.Pattern[str]] = []
    for entry in deny_raw:
        s = str(entry).strip()
        if not s:
            continue
        if s.startswith("re:") and len(s) > 3:
            try:
                deny_regex.append(re.compile(s[3:], re.I))
            except re.error:
                deny_exact.add(s.casefold())
        else:
            deny_exact.add(s.casefold())
    return DomainConfig(canonical_map=canon, deny_exact=deny_exact, deny_regex=deny_regex)


def load_config(path: str | None) -> PipelineConfig:
    if not path:
        return PipelineConfig()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    global_cfg = _compile_domain_cfg(data)
    domains: dict[str, DomainConfig] = {}
    for dom_name, dom_obj in (data.get("domains") or {}).items():
        if isinstance(dom_obj, dict):
            domains[str(dom_name).casefold()] = _compile_domain_cfg(dom_obj)
    return PipelineConfig(global_cfg=global_cfg, domains=domains)


def strip_ansi_noise(text: str) -> str:
    cleaned = ANSI_ESCAPE_RE.sub("", text)
    cleaned = cleaned.replace("[200~", "").replace("[201~", "")
    return cleaned.replace("\r\n", "\n").replace("\r", "\n")


def fold_diacritics(text: str) -> str:
    norm = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")


def initial_letter_key(term: str) -> str:
    folded = fold_diacritics(term).strip().upper()
    for ch in folded:
        if ch.isalpha():
            return ch
    return "#"


def is_pedagogy_text(text: str) -> bool:
    cleaned = MULTI_SPACE_RE.sub(" ", re.sub(r"[*_`#~-]+", " ", text)).strip().lower()
    return any(token in cleaned for token in PEDAGOGY_HEADINGS)


def looks_like_unheaded_section(line: str, next_line: str | None) -> bool:
    if not next_line or not BULLET_RE.match(next_line):
        return False
    if line.endswith((".", "!", "?", ";", ",")):
        return False
    if len(line.split()) > 8:
        return False
    return True


def strip_citations_and_parens(text: str) -> str:
    s = text.strip()
    prev = None
    while prev != s:
        prev = s
        s = BALANCED_PAREN_RE.sub("", s)
    s = UNCLOSED_PAREN_RE.sub("", s)
    s = CITATION_TAIL_RE.sub("", s)
    return s.strip()


def is_plain_list_paste(lines: list[str]) -> bool:
    non_empty = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("```")]
    if len(non_empty) < 3:
        return False
    if any(BULLET_RE.match(ln) or HEADING_RE.match(ln) for ln in non_empty):
        return False
    candidates = [
        strip_citations_and_parens(ln)
        for ln in non_empty
        if not FOOTER_INTRO_RE.match(ln)
    ]
    term_like = sum(
        1
        for c in candidates
        if c and len(c.split()) <= 6 and not c.endswith((".", "!", "?", "।"))
    )
    return (term_like / max(len(candidates), 1)) >= 0.65


def _looks_like_short_code_pair(text: str) -> bool:
    parts = text.split("/")
    return len(parts) == 2 and all(1 <= len(p.strip()) <= 3 and p.strip().isalnum() for p in parts)


def extract_candidates_from_line(
    body: str,
    split_slashes: bool,
    stats: DiffStats,
    is_bullet: bool = True,
) -> list[str]:
    text = body.strip()
    if not text:
        return []

    if ORPHAN_NUM_RE.match(text):
        if is_bullet:
            stats.dropped_orphan += 1
        return []

    if CONTINUATION_RE.match(text):
        if is_bullet:
            stats.dropped_fragment += 1
        return []

    m = BOLD_COLON_RE.match(text) or BOLD_ONLY_RE.match(text)
    if m:
        raw_term = m.group(1)
    else:
        parts = re.split(r"\s*(?:\*\*:|:\s+|\s+[–—-]\s+)", text, maxsplit=1)
        raw_term = parts[0]
        inline = INLINE_BOLD_RE.search(raw_term)
        if inline and len(re.sub(r"\*+", "", raw_term).strip()) > 40:
            raw_term = inline.group(1)

    cleaned = strip_citations_and_parens(raw_term)
    cleaned = re.sub(r"[*_`~]+", "", cleaned)
    cleaned = MULTI_SPACE_RE.sub(" ", cleaned).strip(" \t\r\n:;-–—.,")

    if not cleaned:
        return []
    if ORPHAN_NUM_RE.match(cleaned):
        stats.dropped_orphan += 1
        return []

    lower_cleaned = cleaned.casefold()
    should_split = (
        split_slashes
        and "/" in cleaned
        and lower_cleaned not in PROTECTED_SLASH_PAIRS
        and not _looks_like_short_code_pair(cleaned)
    )
    chunks = SLASH_SPLIT_RE.split(cleaned) if should_split else [cleaned]

    out: list[str] = []
    for chunk in chunks:
        c = MULTI_SPACE_RE.sub(" ", chunk).strip(" \t\r\n:;-–—.,")
        if len(c) < 2 or re.fullmatch(r"[\d.]+", c):
            stats.dropped_length += 1
            continue
        words = c.split()
        is_vs = bool(VS_SPLIT_RE.search(c))
        if c.endswith((".", "!", "?")) or len(words) > 7 or (not is_vs and len(words) > 5):
            stats.dropped_length += 1
            continue
        if not is_vs and len(words) >= 4 and SENTENCE_VERBS_RE.search(c):
            stats.dropped_length += 1
            continue
        out.append(c)

    return out


def _is_denied(term: str, cfg: DomainConfig) -> bool:
    key = term.casefold()
    if key in cfg.deny_exact:
        return True
    return any(pat.search(term) for pat in cfg.deny_regex)


def _canonicalize(term: str, cfg: DomainConfig) -> tuple[str, bool]:
    key = term.casefold()
    if key in cfg.canonical_map:
        return cfg.canonical_map[key], True
    folded_key = fold_diacritics(key)
    if folded_key in cfg.canonical_map:
        return cfg.canonical_map[folded_key], True
    return term, False


def apply_letter_cap(terms: list[str], max_per_letter: int, stats: DiffStats) -> list[str]:
    if max_per_letter <= 0:
        return terms
    counts: dict[str, int] = {}
    out: list[str] = []
    for term in terms:
        bucket = initial_letter_key(term)
        used = counts.get(bucket, 0)
        if used >= max_per_letter:
            stats.dropped_letter_cap += 1
            continue
        counts[bucket] = used + 1
        out.append(term)
    return out


def break_az_runs(terms: list[str]) -> list[str]:
    """Deterministically interleave terms to break consecutive same-letter or A->Z runs."""
    if len(terms) <= 2:
        return list(terms)

    remaining = list(terms)
    result: list[str] = []

    def is_az_step(prev_letter: str, next_letter: str) -> bool:
        if len(prev_letter) == 1 and len(next_letter) == 1 and prev_letter.isalpha() and next_letter.isalpha():
            return ord(next_letter) - ord(prev_letter) == 1
        return False

    while remaining:
        prev_term = result[-1] if result else None
        prev_letter = initial_letter_key(prev_term) if prev_term else ""

        pick_idx = 0
        for idx, cand in enumerate(remaining):
            cand_letter = initial_letter_key(cand)
            if not prev_term:
                pick_idx = idx
                break
            if cand_letter != prev_letter and not is_az_step(prev_letter, cand_letter):
                pick_idx = idx
                break
        result.append(remaining.pop(pick_idx))

    return result


def extract_raw_terms(
    markdown_text: str,
    *,
    split_slashes: bool = False,
    config: PipelineConfig | None = None,
    domain: str | None = None,
    max_per_letter: int = 0,
    no_az_run: bool = False,
    stats: DiffStats | None = None,
) -> list[str]:
    st = stats if stats is not None else DiffStats()
    cfg_pipeline = config if config is not None else PipelineConfig()
    dom_key = domain.casefold() if domain else None
    dom_cfg = cfg_pipeline.domains.get(dom_key) if dom_key else None

    normalized_text = strip_ansi_noise(markdown_text)
    lines = normalized_text.splitlines()
    plain_mode = is_plain_list_paste(lines)

    candidates: list[str] = []
    skip_section = False
    in_fence = False

    for i, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue

        next_line = lines[i + 1].strip() if i + 1 < len(lines) else None

        heading_match = HEADING_RE.match(line)
        if heading_match:
            skip_section = is_pedagogy_text(heading_match.group(1))
            continue

        if FOOTER_INTRO_RE.match(line):
            skip_section = True
            continue

        if not plain_mode and looks_like_unheaded_section(line, next_line):
            skip_section = is_pedagogy_text(line)
            continue

        if skip_section:
            st.dropped_pedagogy += 1
            continue

        bullet_match = BULLET_RE.match(line)
        if bullet_match:
            st.raw_bullets += 1
            candidates.extend(
                extract_candidates_from_line(
                    bullet_match.group(1),
                    split_slashes=split_slashes,
                    stats=st,
                    is_bullet=True,
                )
            )
        elif plain_mode:
            st.raw_bullets += 1
            candidates.extend(
                extract_candidates_from_line(
                    line,
                    split_slashes=split_slashes,
                    stats=st,
                    is_bullet=False,
                )
            )

    st.extracted_candidates = len(candidates)

    terms: list[str] = []
    seen: set[str] = set()

    for cand in candidates:
        term = cand
        changed = False
        if dom_cfg:
            term, c1 = _canonicalize(term, dom_cfg)
            changed = changed or c1
        term, c2 = _canonicalize(term, cfg_pipeline.global_cfg)
        changed = changed or c2
        if changed:
            st.canonicalized += 1

        if _is_denied(term, cfg_pipeline.global_cfg) or (dom_cfg and _is_denied(term, dom_cfg)):
            st.dropped_denylist += 1
            continue

        key = term.casefold()
        if key in seen:
            st.dropped_duplicate += 1
            continue
        seen.add(key)
        terms.append(term)

    if max_per_letter > 0:
        terms = apply_letter_cap(terms, max_per_letter=max_per_letter, stats=st)

    if no_az_run:
        terms = break_az_runs(terms)

    return terms


def copy_clipboard(text: str) -> str | None:
    commands = (
        ("pbcopy", ["pbcopy"]),
        ("xclip", ["xclip", "-selection", "clipboard"]),
        ("wl-copy", ["wl-copy"]),
        ("clip", ["clip"]),
    )
    for name, cmd in commands:
        try:
            proc = subprocess.run(
                cmd,
                input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0:
                return name
        except (FileNotFoundError, subprocess.SubprocessError, OSError):
            continue
    return None


def append_jsonl(path: str, terms: list[str], raw_blob: str, stats: DiffStats, domain: str | None) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "domain": domain,
        "count": len(terms),
        "terms": terms,
        "stats": stats.to_dict(),
        "raw_sha256": hashlib.sha256(raw_blob.encode("utf-8")).hexdigest()[:16],
        "raw_chars": len(raw_blob),
    }
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_paste_block(sentinel: str | None) -> str | None:
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            return None if not lines else "\n".join(lines)
        except KeyboardInterrupt:
            raise

        cleaned_line = strip_ansi_noise(line).strip()
        if sentinel is not None and cleaned_line == sentinel:
            return "\n".join(lines)

        lines.append(line)


def run_self_test() -> int:
    sample_cfg = PipelineConfig(
        global_cfg=DomainConfig(deny_exact={"relleno", "future tense"}),
        domains={
            "japanese": DomainConfig(
                canonical_map={"teirei-go": "Teineigo", "kenjou-go": "Kenjogo"},
                deny_exact={"prepositional phrase"},
            ),
            "spanish": DomainConfig(
                canonical_map={"advverbio": "Adverbio", "tricotongo": "Triptongo"},
                deny_exact={"haber/ayudar", "tildes prohibidas", "tildes obligatorias"},
            ),
        },
    )

    cases: list[tuple[str, str, dict[str, Any], list[str]]] = [
        (
            "spanish",
            "- **Sustantivo**: noun\n- Advverbio\n- Tricotongo\n- Género Gramatical (Grammatical Gender\n- Relleno\n- Haber/Ayudar\n- Ser/Estar\n",
            {"split_slashes": True},
            ["Sustantivo", "Adverbio", "Triptongo", "Género Gramatical", "Ser", "Estar"],
        ),
        (
            "hebrew",
            "### שורש ובניין\n- בניין קל (Pa'al)1\n- בניין נפעל\n- סמיכות1\n- 2\n-  (כולל משקל)3\n### Study Notes\n- Flashcards\n",
            {},
            ["בניין קל", "בניין נפעל", "סמיכות"],
        ),
        (
            "greek",
            "- **Πτώση**: case\n- **Υποτακτική** (Subjunctive\n- Αόριστος1\n- Μετοχή / Επιρρηματική μετοχή\n- Summary\n- **Review**: skip\n",
            {"split_slashes": True},
            ["Πτώση", "Υποτακτική", "Αόριστος", "Μετοχή", "Επιρρηματική μετοχή"],
        ),
        (
            "french",
            "- **Subjonctif présent**\n- Accord du participe passé1\n- Liaison\n- Élision (drop of vowel\n- Pedagogical Notes\n- Drill 1\n",
            {},
            ["Subjonctif présent", "Accord du participe passé", "Liaison", "Élision"],
        ),
        (
            "german",
            "- **Kasus**: case\n- Trennbares Verb1\n- Nebensatz\n- Übung (Exercise)\n- 4\n",
            {},
            ["Kasus", "Trennbares Verb", "Nebensatz", "Übung"],
        ),
        (
            "english",
            "- **Participle clause**: non-finite\n- Future Tense\n- Appositive\n- Subjunctive mood\n- This list can be used for:\n- Classroom worksheets\n",
            {},
            ["Participle clause", "Appositive", "Subjunctive mood"],
        ),
        (
            "japanese",
            "\x1b[200~- **SOV Order**: word order\n- **Te-Form**\n- **Teirei-go**\n- **Kenjou-go**\n- Prepositional Phrase\n- Learning & Pedagogical Terms\n- 辞書形1\x1b[201~",
            {},
            ["SOV Order", "Te-Form", "Teineigo", "Kenjogo", "辞書形"],
        ),
        (
            "latin",
            "- **Ablativus absolutus**\n- Gerundivum1\n- Oratio obliqua\n- Supinum (supine\n- Sources\n- Lewis & Short\n",
            {},
            ["Ablativus absolutus", "Gerundivum", "Oratio obliqua", "Supinum"],
        ),
        (
            "portuguese",
            "- **Pretérito imperfeito**\n- Crase1\n- Não/Sim\n- Colocação pronominal (clitics\n- References\n- Cunha & Cintra\n",
            {"split_slashes": True},
            ["Pretérito imperfeito", "Crase", "Não", "Sim", "Colocação pronominal"],
        ),
    ]

    for domain, paste, kwargs, expected in cases:
        got = extract_raw_terms(paste, config=sample_cfg, domain=domain, **kwargs)
        assert got == expected, f"{domain} mismatch: got={got} expected={expected}"

    capped = extract_raw_terms("- Alpha\n- Agile\n- Beta\n- Aura", max_per_letter=1)
    assert capped == ["Alpha", "Beta"], f"Letter cap mismatch: {capped}"

    plain_out = extract_raw_terms("Adjetivo\nÁrbol\nAdverbio\nVerbo", no_az_run=True)
    assert plain_out == ["Adjetivo", "Verbo", "Árbol"], f"no-az-run mismatch: {plain_out}"

    code_pair = extract_raw_terms("- S/N\n- I/O", split_slashes=True)
    assert code_pair == ["S/N", "I/O"], f"Code pair mismatch: {code_pair}"

    print(f"OK: all {len(cases) + 3} self-tests passed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Handokoro candidate-ingestion CLI.")
    parser.add_argument("--sentinel", default=None, help="Optional end-of-paste line (e.g. END).")
    parser.add_argument("--no-clip", action="store_true", help="Disable automatic clipboard copy.")
    parser.add_argument("--split-slashes", action="store_true", help="Split slash pairs into candidates.")
    parser.add_argument("--jsonl", default=None, help="Append batch audit records to JSONL.")
    parser.add_argument("--config", default=None, help="Path to JSON canonical_map/denylist config.")
    parser.add_argument("--domain", default=None, help="Domain key in --config (e.g. spanish, japanese).")
    parser.add_argument("--max-per-letter", type=int, default=0, help="Cap terms per folded initial letter.")
    parser.add_argument("--no-az-run", action="store_true", help="Reorder to break A->Z / same-letter runs.")
    parser.add_argument("--diff-log", action="store_true", help="Print extraction/drop summary to stderr.")
    parser.add_argument("--debug-sample", action="store_true", help="Print escaped head of paste to stderr.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in regression tests and exit.")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    try:
        config = load_config(args.config)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[error] Failed to load config {args.config!r}: {exc}", file=sys.stderr)
        return 2

    mode_hint = (
        f"end with a line containing {args.sentinel!r}"
        if args.sentinel
        else "press Ctrl+D (or Ctrl+Z then Enter on Windows)"
    )

    while True:
        print(f"\n=== Paste output, then {mode_hint} (Ctrl+C to quit) ===", flush=True)
        try:
            blob = read_paste_block(args.sentinel)
        except KeyboardInterrupt:
            print("\nExiting.", flush=True)
            return 0

        if blob is None:
            print("\nEOF received; exiting.", flush=True)
            return 0

        if args.debug_sample:
            print(f"[debug] {blob[:240]!r}", file=sys.stderr, flush=True)

        if not blob.strip():
            print("[skip] Empty paste.", flush=True)
            continue

        stats = DiffStats()
        terms = extract_raw_terms(
            blob,
            split_slashes=args.split_slashes,
            config=config,
            domain=args.domain,
            max_per_letter=args.max_per_letter,
            no_az_run=args.no_az_run,
            stats=stats,
        )

        if args.diff_log:
            s = stats.to_dict()
            print(
                "[diff] "
                f"bullets={s['raw_bullets']} out={len(terms)} canon={s['canonicalized']} "
                f"drop(orphan={s['dropped_orphan']}, frag={s['dropped_fragment']}, "
                f"ped={s['dropped_pedagogy']}, deny={s['dropped_denylist']}, "
                f"dup={s['dropped_duplicate']}, len={s['dropped_length']}, cap={s['dropped_letter_cap']})",
                file=sys.stderr,
                flush=True,
            )

        if not terms:
            print("[warn] 0 terms extracted.", flush=True)
            continue

        short_ratio = sum(1 for t in terms if len(t) <= 2) / len(terms)
        if short_ratio > 0.35:
            print(
                f"[warn] High short-term ratio ({short_ratio:.0%}); check raw formatting.",
                file=sys.stderr,
                flush=True,
            )

        if args.jsonl:
            append_jsonl(args.jsonl, terms, blob, stats, args.domain)

        output = "\n".join(terms)
        clip_used = None if args.no_clip else copy_clipboard(output)
        status = f"copied via {clip_used}" if clip_used else "clipboard unavailable"

        print(f"\n--- Raw ({len(terms)} lines, {status}) ---", flush=True)
        print(output, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
