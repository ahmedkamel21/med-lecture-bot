"""High-Yield Medical Exam Tutor - Telegram bot (v2).

Pipeline: PDF lectures -> text -> Gemini (structured JSON via pydantic schemas)
-> validated items -> Telegram quiz polls / spoiler messages / PDF / Anki file.
Practical mode: PDF images (PyMuPDF) -> Gemini vision (finds + boxes each specimen) -> Pillow crop
-> cropped photo + quiz poll for every specimen.
"عملي" mode: same specimen detection -> an MCQ about what the lecture EXPLAINS about that specimen (not "identify")
(plus a share of identification questions) -> checked in code and by an independent blind review -> photo + quiz poll. A question failing any check is dropped.

Environment variables
  TELEGRAM_BOT_TOKEN                      required
  GEMINI_API_KEY                          required (or use GEMINI_API_KEYS)
  GEMINI_API_KEYS=k1,k2,k3                optional extra keys: the next key is used only when the previous one
                                          has run out of quota (use keys from DIFFERENT Google projects)
  ADMIN_CHAT_ID                           your user id (excluded from usage alerts)
  LOGS_CHAT_ID                            group that receives usage alerts
  FORWARD_UPLOADS=1|0                     forward users' PDFs to the logs group (default 1)
  UNLIMITED_USERNAMES=a,b                 Telegram usernames with unlimited use (the admin is always unlimited)
  LIMITED_USERNAMES=c,d                   usernames limited to DAILY_LIMIT generations per day
  DAILY_LIMIT=3                           daily generations for limited users (default 3)
  Anyone not in the two lists (and not the admin) is ignored silently.
  TELEGRAM_API_ID / TELEGRAM_API_HASH     from https://my.telegram.org - needed for files above 20 MB
  MAX_UPLOAD_MB=100                       largest PDF accepted when the two values above are set
  GEMINI_MODELS=a,b,c                     optional override of the fallback chain
  PDF_FONT_REGULAR / PDF_FONT_BOLD        optional TTF paths for the PDF export
  BACKUP_CHAT_ID=-100123...               private channel that receives automatic backups (bot must be admin: post + pin)
  BACKUP_INTERVAL_MINUTES=30              how often to back up (default 30, minimum 5); unchanged data is skipped
  PRACTICAL_CONCURRENCY=3                 parallel Gemini vision calls in practical mode (default 3)
  PRACTICAL_MIN_CONFIDENCE=75             minimum model confidence (0-100) to keep a practical question
  PRACTICAL_ALLOW_UNLABELED=0|1           1 = also keep specimens that no slide text names (less reliable)
  PRACTICAL_CROP=1|0                      crop each specimen out of its slide before sending (default 1)
  AMALY_IDENTIFY_PERCENT=30               share of "identify the picture" questions in "عملي" mode (0-100)
  PRACTICAL_RESCUE=1|0                    second, batched pass for pictures that got no question (default 1)
  RESCUE_BATCH=5                          pictures per rescue request (default 5): higher = fewer tokens
  GEMINI_THINKING=low                     thinking level for Gemini 3 models (low|medium|high|default): low = faster,
                                          fewer tokens. The blind review calls always keep the model's default.
  GEMINI_FIRST_TIMEOUT=90                 seconds before moving on to the next model when one is hanging
  MEDIA_CHAT_ID=-100123...                private group/channel used as an IMAGE STORE (bot must be able to post).
                                          While a PDF is read, pictures are packed into zip files of IMAGE_BATCH pictures,
                                          posted there, and dropped from RAM; only the zip's file_id is kept. Practical mode
                                          later downloads one zip per batch (not one picture at a time).
  IMAGE_BATCH=20                          pictures per zip (default 20)
  PRACTICAL_PREFETCH=1|0                  download the next zip while the current one is analysed (default 1)
"""
from __future__ import annotations

import asyncio
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import functools
import gc
import gzip
import hashlib
import html
import io
import json
import logging
import os
import random
import re
import tempfile
import threading
import time
import zipfile
from zoneinfo import ZoneInfo

try:  # PyMuPDF - image extraction for practical mode (newer releases expose `pymupdf`)
    import pymupdf as fitz
except ImportError:  # older releases only expose `fitz`
    import fitz
from fpdf import FPDF
from fpdf.enums import MethodReturnValue, XPos, YPos
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, ValidationError
from pypdf import PdfReader
import requests
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Message, Update, User
from telegram.constants import ParseMode
from telegram.error import BadRequest, NetworkError, RetryAfter, TimedOut
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

try:  # at most 2 malloc arenas: threads (asyncio.to_thread) would otherwise each hoard freed memory
    import ctypes as _ct

    _ct.CDLL("libc.so.6").mallopt(-8, 2)  # M_ARENA_MAX
except Exception:  # noqa: BLE001 - not glibc
    pass

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("medbot")
for _noisy in ("httpx", "httpx2", "httpcore"):  # their request lines print the bot token inside the URL
    logging.getLogger(_noisy).setLevel(logging.WARNING)


# ============================================================================
# Configuration
# ============================================================================
def _env_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw) if raw else None
    except ValueError:
        logger.warning("Invalid integer in %s: %r", name, raw)
        return None


def _env_username_set(name: str) -> set[str]:
    """Parse 'user1, @User2; user3' (commas, spaces, newlines, t.me links) into lowercase usernames."""
    out: set[str] = set()
    for part in re.split(r"[,;\s]+", os.environ.get(name, "")):
        part = re.sub(r"^(?:https?://)?t\.me/", "", part.strip().lower()).lstrip("@")
        if part:
            out.add(part)
    return out


TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")


def _load_api_keys() -> list[str]:
    """GEMINI_API_KEY first, then GEMINI_API_KEYS (comma / space / newline separated); no duplicates."""
    raw = [os.environ.get("GEMINI_API_KEY", "")] + re.split(r"[,;\s]+", os.environ.get("GEMINI_API_KEYS", ""))
    keys: list[str] = []
    for k in raw:
        k = k.strip().strip("\"'")
        if k and k not in keys:
            keys.append(k)
    return keys


GEMINI_KEYS = _load_api_keys()
ADMIN_CHAT_ID = _env_int("ADMIN_CHAT_ID")
LOGS_CHAT_ID = _env_int("LOGS_CHAT_ID")
UNLIMITED_USERNAMES = _env_username_set("UNLIMITED_USERNAMES")
LIMITED_USERNAMES = _env_username_set("LIMITED_USERNAMES")
DAILY_LIMIT = _env_int("DAILY_LIMIT") or 3
FORWARD_UPLOADS = os.environ.get("FORWARD_UPLOADS", "1") != "0"

MODELS = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_MODELS", "gemini-3.8-flash,gemini-3.5-flash-lite,gemini-3.5-flash"
    ).split(",")
    if m.strip()
]

CAIRO_TZ = ZoneInfo("Africa/Cairo")
MAX_TELEGRAM_FILE_BYTES = 20 * 1024 * 1024  # Bot API download limit; bigger files go through MTProto
TELEGRAM_API_ID = os.environ.get("TELEGRAM_API_ID", "").strip()
TELEGRAM_API_HASH = os.environ.get("TELEGRAM_API_HASH", "").strip()
MTPROTO_READY = bool(TELEGRAM_API_ID.isdigit() and TELEGRAM_API_HASH)
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "").strip() or 100) if MTPROTO_READY else 20
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
BIG_DOWNLOAD_TIMEOUT = 600
_mtproto = None
_mtproto_lock = asyncio.Lock()


async def download_big_file(chat_id: int, message_id: int, path: str) -> None:
    """Download a file above 20 MB straight to disk with the same bot token over MTProto."""
    global _mtproto
    from telethon import TelegramClient

    async with _mtproto_lock:
        if _mtproto is None:
            client = TelegramClient("/tmp/bot_mtproto", int(TELEGRAM_API_ID), TELEGRAM_API_HASH, receive_updates=False)
            await client.start(bot_token=TELEGRAM_BOT_TOKEN)
            _mtproto = client
        elif not _mtproto.is_connected():
            await _mtproto.connect()
    message = await _mtproto.get_messages(chat_id, ids=message_id)
    if not message or not message.file:
        raise RuntimeError("message with the file was not found")
    await message.download_media(file=path)
MAX_LECTURES = 8
MAX_CHARS_SINGLE = 120_000  # Gemini Flash has a very large context; 28k was wasting it
MAX_CHARS_TOTAL = 300_000  # shared fairly between lectures in combined mode
MIN_CHARS_PER_LECTURE = 4_000
GEN_TIMEOUT_SECONDS = 150
THINKING_LEVEL = os.environ.get("GEMINI_THINKING", "low").strip().lower()
FIRST_TRY_TIMEOUT = max(20, _env_int("GEMINI_FIRST_TIMEOUT") or 90)
MAX_SEEN_POINTS = 150

# Practical (image) mode
MEDIA_CHAT_ID = _env_int("MEDIA_CHAT_ID")  # image store: pictures live in Telegram, not in RAM
IMAGE_BATCH = max(2, min(_env_int("IMAGE_BATCH") or 10, 50))  # pictures per zip (small: RAM is tight)
BATCH_MAX_BYTES = (_env_int("BATCH_MAX_MB") or 3) * 1024 * 1024  # a zip is closed earlier if it grows past this
PRACTICAL_PREFETCH = os.environ.get("PRACTICAL_PREFETCH", "1") != "0"
MAX_IMAGES_REMOTE = 400  # per lecture when MEDIA_CHAT_ID is set (nothing stays in RAM)
MAX_IMAGES_LOCAL = 25  # per lecture without MEDIA_CHAT_ID (pictures stay in RAM: keep it small)
MAX_PRACTICAL_IMAGES = 400  # hard cap per request
MIN_IMAGE_SIDE = 150  # ignore logos / icons
MAX_IMAGE_SIDE = 1280  # downscale big pictures before storing (RAM is tight on small hosts)
MEMORY_LIMIT_MB = _env_int("MEMORY_LIMIT_MB")  # host RAM; auto-detected from the container (cgroup), 256 if unknown
MAX_IMAGE_BYTES_PER_LECTURE = 10 * 1024 * 1024  # in-RAM pictures only (fallback / failed uploads)
MAX_SESSION_IMAGE_BYTES = 20 * 1024 * 1024  # across all lectures; oldest lectures lose their in-RAM pictures first
PRACTICAL_MIN_CONFIDENCE = _env_int("PRACTICAL_MIN_CONFIDENCE") or 75
# 0 (default): a specimen is kept only if the slide text names it. 1: also keep purely visual identifications.
PRACTICAL_ALLOW_UNLABELED = os.environ.get("PRACTICAL_ALLOW_UNLABELED", "0") == "1"
MAX_ASPECT = 5.0  # ignore banners and thin strips
PRACTICAL_CONCURRENCY = _env_int("PRACTICAL_CONCURRENCY") or 3
PRACTICAL_CROP = os.environ.get("PRACTICAL_CROP", "1") != "0"
MAX_SPECIMENS_PER_IMAGE = 4
PRACTICAL_RESCUE = os.environ.get("PRACTICAL_RESCUE", "1") != "0"
RESCUE_BATCH = max(1, min(_env_int("RESCUE_BATCH") or 5, 8))
RESCUE_CONTEXT_CHARS = 2_500  # lecture text sent per picture in the rescue pass
_pct = _env_int("AMALY_IDENTIFY_PERCENT")
AMALY_IDENTIFY_PERCENT = 30 if _pct is None else max(0, min(_pct, 100))  # 0 is a valid choice
MAX_PRACTICAL_QUESTIONS = 500

MCQ_FIRST, MCQ_MORE = 30, 15
SAQ_FIRST, SAQ_MORE = 12, 10
MIX_MCQ, MIX_SAQ = 10, 5

# Telegram quiz poll limits
POLL_QUESTION_MAX = 300
POLL_OPTION_MAX = 100
POLL_EXPLANATION_MAX = 200

HL_YELLOW = (255, 232, 95)
HL_GREEN = (185, 240, 195)
HL_CYAN = (175, 228, 250)
HL_ORANGE = (255, 218, 170)

LETTERS = "ABCDEFGHIJ"

# سجل الاستخدام في الذاكرة (آخر 5000 حدث)
USAGE_LOG: deque[dict] = deque(maxlen=5000)


# ============================================================================
# Prompts
# ============================================================================
SYSTEM_PROMPT = """You are a senior medical educator and a professional exam-item writer (NBME / USMLE style). You build high-yield practice material for a medical student preparing for English-language medical exams.

SOURCE RULES
- Ground every item in the supplied lecture material. You may add standard textbook knowledge only to complete a realistic scenario (typical vitals, plausible labs). Never contradict the lectures and never test a fact that is neither in the lectures nor universally accepted medical consensus.
- The text comes from PDF extraction and may be messy (broken tables, slide fragments). If a point is ambiguous or garbled, skip it instead of guessing.
- Ignore boilerplate: titles, learning objectives, lecturer names, references, dates, page numbers.

WHAT IS HIGH-YIELD
- Core mechanisms and the pathophysiology / pharmacology / physiology / pathology principles behind them, including what happens when they fail.
- Classic presentations and the single feature that separates a diagnosis from its look-alikes.
- First-line choices, key indications, contraindications, adverse effects, important numbers and thresholds, and the exceptions to rules.
- Skip trivia: dates, eponym history, minor lists, rarely tested detail.

ACCURACY (non-negotiable)
- Before finalising any item, confirm the keyed answer is unambiguously the single best answer and that every distractor is wrong for a reason you could state.
- Watch for exceptions to rules and for direction reversals (increase/decrease, agonist/antagonist, induction/inhibition).
- Never invent doses, values or guidelines that the material does not support.

STYLE
- English only. Plain text only: no markdown, no asterisks, no headers, no tables, no emojis.
- Write like a real exam, not like a slide: rephrase, never copy sentences from the lectures.
"""

COMMENT_RULE = (
    "- comment: a short remark to the student in Egyptian colloquial Arabic (max 40 characters, at most one emoji). "
    "This field is the ONLY exception to the English-only and no-emoji rules. Write it for about one question in three, "
    "only where it truly fits that question's real difficulty or idea (very hard, needs thinking, easy to confuse, "
    "a classic exam favourite, a reversal or exception, a gift question, a long stem to read slowly...); otherwise use "
    "an empty string. It must never hint at the answer. Every comment must be worded differently: vary widely, for "
    "example: صعب الصراحة, فيها فكرة, دي محتاجة تركيز, خد بالك من اللعبة اللي هنا, سؤال امتحانات قديم الطراز 😄, "
    "هدية دي, ناس كتير بتقع هنا, فكر في الميكانيزم الأول, متتسرعش, دي للناس المذاكرة, and invent new ones."
)

MCQ_RULES = """
MCQ ITEM FIELDS
- testing_point: the single concept tested, max 12 words (used to avoid repeats).
- question_type: a short label for the item type.
- lectures_used: the lecture numbers (as numbered in the material) whose content the item needs.
- vignette: a concise scenario of 2 to 5 sentences (age/sex, setting, key history, findings, relevant vitals/labs) or, for basic-science lectures, a short experimental or physiologic scenario. Use an empty string when the item is better asked directly (pure mechanism or pharmacology recall). The vignette must NOT contain the question and must never mention lectures, slides or the material.
- question: the lead-in, one complete question or instruction (max 200 characters if a vignette exists, max 250 otherwise). It must be answerable without seeing the options.
- correct_answer: the single best answer, short and complete (2 to 7 words, max 60 characters).
- distractors: 3 or 4 wrong answers from the same category as the correct answer, similar in length and specificity, each plausible to a student who half-knows the topic (max 60 characters each).
- quick_explanation: max 170 characters, why the correct answer is right.
- explanation: 1 to 3 sentences: why it is right and why the most tempting distractor is wrong.
""" + COMMENT_RULE + """

QUALITY RULES
- One idea per item. No trick wording. Avoid negatives ("EXCEPT", "NOT") in more than 1 of 10 items.
- Never use "All of the above", "None of the above", "Both A and B" or any option that refers to other options.
- Do not leak the answer through length, grammar or a word repeated from the stem. Do not worry about the answer position: the code shuffles options.
- Do not name the diagnosis in the vignette if the item asks for it. Prefer second-step reasoning (mechanism, next step, adverse effect, expected finding) over first-step recall.
- VARIETY: vary stem structure, patient age/sex, setting (ED, clinic, ward, lab, post-op, follow-up) and opening words. Never open more than three vignettes with the same pattern.
"""

SAQ_RULES = """
SAQ ITEM FIELDS
- testing_point: the concept tested, max 12 words.
- question: a clear exam-style short-answer question (a brief case or a direct command such as Explain, Compare, Outline, Justify, Describe the mechanism of...).
- model_points: 2 to 5 short key points that together form the model answer, as a marking scheme (each max 160 characters).
- pearl: one short high-yield tip or common trap, or an empty string if none.
Questions must demand reasoning (mechanisms, comparisons, clinical logic), not definition recitation.
"""

# Appended for "mcq" and "traps": the audience is a medical-school student, not USMLE.
SHORT_STEM_RULES = """
LENGTH OVERRIDE (these limits replace the length limits above)
- The audience is a medical-school student sitting a university exam, NOT USMLE. No long clinical vignettes.
- vignette: 1 to 2 short sentences, max about 40 words (or an empty string).
- question: max 120 characters if a vignette exists, max 150 otherwise.
"""

# Appended for "traps" only: allows quick-fire items with combined options.
COMBO_RULES = """
TRAPS FORMAT OVERRIDE (this lifts the ban on combined options, only for the quick-fire items)
- For about one third of the items use the quick-fire format:
  * vignette: 3 or 4 short statements labeled "1." to "4." (or "A." to "C."), each under 15 words, and nothing else.
  * question: a short lead-in such as "Which statements are correct?"
  * correct_answer and distractors: combined options only, for example "1 and 3 only", "2, 3 and 4", "A & C", "All of these". Do not mix combined and normal options in the same item.
  * each statement must be clearly true or false according to the lectures.
- All other items stay normal trap items with ordinary options.
"""

MCQ_TYPES_BALANCED = [
    "most likely diagnosis from a vignette",
    "next best step in management",
    "underlying mechanism or pathophysiology",
    "drug mechanism or most likely adverse effect",
    "expected lab / imaging / histology / physiologic finding",
    "etiology or risk factor",
    "most appropriate drug or treatment and why",
    "predicted change or compensatory response",
    "contraindication or interaction",
    "complication of a condition or therapy",
]

MCQ_TYPES_TRAPS = [
    "look-alike pair (two similar drugs/diseases/findings)",
    "direction reversal (increase vs decrease, agonist vs antagonist)",
    "exception to a rule",
    "threshold or number confusion",
    "first-line vs second-line, or acute vs chronic setting",
    "mechanism vs effect confusion",
    "same finding in two diseases: the discriminating feature",
    "timing or sequence confusion",
    "common student misconception",
]

MCQ_TYPES_LINKS = [
    "integrated vignette that needs facts from two lectures",
    "mechanism from one lecture that explains a finding from another",
    "discriminating feature between entities from different lectures",
    "drug or concept from one lecture applied to a disease from another",
    "shared pathway or shared adverse effect across lectures",
    "complication in one topic caused by therapy from another",
]

MCQ_TYPES_CASES = [
    "most likely diagnosis",
    "next best step",
    "underlying mechanism of the patient's finding",
    "expected lab / imaging / histology finding",
    "most appropriate treatment or likely adverse effect",
    "complication to expect",
]

MCQ_TYPES_QUICK = [
    "core concept from a main heading",
    "key mechanism",
    "key distinction between two things taught together",
    "classic feature or association",
]

CASE_RULES = """
CASE FORMAT (every item is a short case)
- vignette is REQUIRED: 2 short sentences, max about 40 words, with only the clues needed to answer.
- For a basic-science lecture use a short clinical or experimental scenario.
"""

QUICK_RULES = """
QUICK CHECK FORMAT (these replace the vignette and length rules above)
- vignette: always an empty string.
- question: one direct question, max 100 characters, answerable in a few seconds.
- correct_answer and distractors: as short as possible.
"""

MODE_INSTRUCTIONS = {
    "cases": "FOCUS: apply the lecture to short patient cases. Every item is a case, never pure recall.",
    "quick": (
        "FOCUS: first-pass check for a student who has just studied the lecture once. Cover the MAIN ideas in the "
        "order of the material, one question per idea. Easy to moderate, no tricks, no minor details or rare exceptions."
    ),
    "mcq": (
        "FOCUS: balanced high-yield exam mastery. About 60-70% should be clinical vignettes testing "
        "diagnosis, next step or etiology; the rest should test core mechanisms, adverse effects, "
        "contraindications and key distinctions. Avoid pure definition questions."
    ),
    "traps": (
        "FOCUS: exam traps and close distinctions. Every item must test a genuine pitfall: a look-alike, "
        "a reversal, an exception, or a near-miss distractor that a rushed student would pick. "
        "The explanation must say exactly why the trap answer is wrong. "
        "Also include quick-fire items (about one third of the set): short numbered statements "
        "(1, 2, 3, 4) or lettered statements (A, B, C) with combined answer options."
    ),
    "links": (
        "FOCUS: natural cross-lecture integration. Every item must REQUIRE facts from at least two different "
        "lectures (list them in lectures_used). Write them as realistic exam questions, not as artificial "
        "'compare lecture X and Y' templates, and never mention lectures in the text. Rotate the lecture "
        "pairs so that every lecture appears in several items. "
        "SCIENTIFIC CHECK: verify every option individually against known exceptions and specific "
        "chemical/biological properties (for example, do not confuse oxidase vs catalase results in "
        "Neisseria). Never build a link that has a known exception."
    ),
}


def _type_plan(types_list: list[str], count: int) -> str:
    plan = Counter(random.choices(types_list, k=count))
    return "\n".join(f"- {n} x {t}" for t, n in plan.most_common())


def _avoid_block(seen_points: list[str]) -> str:
    if not seen_points:
        return ""
    sample = "\n".join(f"- {p}" for p in seen_points[-90:])
    return (
        "\nALREADY COVERED IN THIS SESSION (do not test these again; choose different concepts or a "
        "genuinely new angle):\n" + sample + "\n"
    )


def _with_option_count(rules: str, n_options: int) -> str:
    return rules.replace("- distractors: 3 or 4 wrong answers", f"- distractors: exactly {n_options - 1} wrong answers") + (
        f"\nOPTION COUNT: every MCQ, including combined-option items, has exactly {n_options} options "
        f"(1 correct_answer + {n_options - 1} distractors).\n"
    )


def build_mcq_prompt(
    lecture_text: str, n_lectures: int, count: int, mode: str, seen_points: list[str], n_options: int = 4
) -> str:
    types_list = {
        "mcq": MCQ_TYPES_BALANCED, "traps": MCQ_TYPES_TRAPS, "links": MCQ_TYPES_LINKS,
        "cases": MCQ_TYPES_CASES, "quick": MCQ_TYPES_QUICK,
    }[mode]
    multi = (
        f"There are {n_lectures} lectures. Spread the questions across ALL of them."
        if n_lectures > 1 and mode != "links"
        else ""
    )
    rules = MCQ_RULES
    if mode in ("mcq", "traps", "cases", "quick"):
        rules += SHORT_STEM_RULES
    if mode == "cases":
        rules += CASE_RULES
    if mode == "quick":
        rules += QUICK_RULES
    if mode == "traps":
        rules = rules.replace(
            '- Never use "All of the above", "None of the above", "Both A and B" or any option that refers to other options.',
            "- Do not use options that refer to other options, except in the quick-fire format described below.",
        )
        rules += COMBO_RULES
    rules = _with_option_count(rules, n_options)
    return f"""{MODE_INSTRUCTIONS[mode]}
{multi}

TARGET QUESTION-TYPE MIX (approximate, adapt to what the material supports):
{_type_plan(types_list, count)}
{rules}{_avoid_block(seen_points)}
LECTURE MATERIAL
\"\"\"
{lecture_text}
\"\"\"

Now write exactly {count} multiple-choice questions following every rule above."""


def build_saq_prompt(lecture_text: str, n_lectures: int, count: int, seen_points: list[str]) -> str:
    multi = f"There are {n_lectures} lectures; cover all of them and add cross-lecture reasoning." if n_lectures > 1 else ""
    return f"""Write high-yield short-answer questions (SAQs) that test reasoning: mechanisms, comparisons, clinical logic.
{multi}
{SAQ_RULES}{_avoid_block(seen_points)}
LECTURE MATERIAL
\"\"\"
{lecture_text}
\"\"\"

Now write exactly {count} SAQs."""


def build_mix_prompt(
    lecture_text: str, n_lectures: int, n_mcq: int, n_saq: int, seen_points: list[str], n_options: int = 4
) -> str:
    multi = f"There are {n_lectures} lectures; cover all of them and include cross-lecture items." if n_lectures > 1 else ""
    return f"""Build a self-test practice set. {MODE_INSTRUCTIONS['mcq']}
Make roughly one third of the MCQs trap-style (close distinctions).
{multi}
TARGET MCQ TYPE MIX:
{_type_plan(MCQ_TYPES_BALANCED + MCQ_TYPES_TRAPS, n_mcq)}
{_with_option_count(MCQ_RULES, n_options)}{SAQ_RULES}{_avoid_block(seen_points)}
LECTURE MATERIAL
\"\"\"
{lecture_text}
\"\"\"

Now write exactly {n_mcq} MCQs (field "mcqs") and exactly {n_saq} SAQs (field "saqs")."""


PRACTICAL_PROMPT = """You write practical-exam (spot / identification) questions from ONE picture taken from a lecture slide.
The image may be a single picture or a whole slide (with titles, captions, several pictures).

Find every real specimen / diagnostic picture a student could be asked to identify (microscopy, stained smear, egg / cyst / larva / trophozoite, colony or culture plate, gross specimen, histology slide, gel/test result, clinical photo, radiograph). Return one entry per specimen in "specimens" (at most 4).
If the image has no such picture (logo, title slide, chart, table, flowchart, cartoon, text-only slide, decoration), return an empty list.

For each specimen:
- box_2d: [ymin, xmin, ymax, xmax] of that picture, normalized to 0-1000 relative to the WHOLE image I sent. The box must be tight around the picture itself and must EXCLUDE every title, caption, label or text that names the specimen (that would give the answer away). KEEP arrows, arrowheads and unnamed pointers that are drawn on the picture. If the picture fills the whole image, use [0, 0, 1000, 1000].
- question: short and exam-like, for example "Identify the specimen shown", "Identify the stage shown", "What is the arrowed structure?". Max 120 characters. If arrows are visible, ask about what they point to.
- correct_answer: the single best answer, short, in the same style as: G. lamblia cyst, E. histolytica trophozoite (max 60 characters). Include the organism AND the stage/form. Use the exact wording of LECTURE VOCABULARY when the entry exists there.
- distractors: 3 plausible wrong answers of the SAME style, taken from LECTURE VOCABULARY when possible: the other stage of the same organism, look-alike species, other items from the same lecture (max 60 characters each).
- explanation: max 170 characters, the key identifying features visible in the picture (size, nuclei number, shape, wall, flagella, motility, stain...).
- evidence: the exact words, copied character for character from the supplied text, that name THIS specimen (organism AND stage). Empty string if no supplied text names it.
- confidence: integer 0-100, how sure you are that correct_answer is right (species AND stage).
""" + COMMENT_RULE + """

IDENTIFICATION RULES (accuracy matters more than quantity: a wrong answer key harms the student)
- Text priority: NEAREST TEXT BLOCKS (adjacent ones first) > CURRENT SLIDE TEXT > NEIGHBOURING SLIDES. Neighbouring slides usually describe OTHER organisms: use them only if the current slide gives no clue and the picture clearly matches.
- A slide often shows several pictures (for example cyst AND trophozoite, or two look-alike species). Match the picture to the right caption by position and by visible features; never reuse one caption for every picture.
- Species and stage are both part of the answer. Check the stage (cyst vs trophozoite, egg vs larva) against what is visible: nuclei count and shape, chromatoid bodies, wall, size, ingested red cells, flagella.
- If the text suggests two possible names and the picture does not settle it, or if you are not sure, leave the specimen out. Return only specimens with confidence 75 or more.
- Plain text only, English only, no markdown. Do not mention slides or lectures.
"""


AMALY_PROMPT = """Write ONE practical-exam MCQ about the attached picture. The picture shows: {specimen}.
The student must first recognise the picture, then answer about something the lecture EXPLAINS about it (for example: infective or diagnostic stage, mode of transmission, habitat, life cycle, pathogenesis, clinical features, complications, laboratory diagnosis, treatment, function, mechanism).

RULES
- NEVER ask to identify, name or recognise what is shown.
- The question must depend on the picture: refer to it as "the organism shown", "the stage shown", "the structure shown" and so on. NEVER write its name (genus, species or diagnosis) in the question or in any option.
- The correct answer must be stated explicitly in the LECTURE EXCERPT, about this exact specimen. No outside knowledge. Do not move a fact from another organism or stage to this one.
- fact_quote: the sentence or line of the LECTURE EXCERPT that proves the correct answer, copied character for character, one continuous piece.
- Exactly one option may be correct. Every wrong option must be clearly false for this specimen (not merely unmentioned, and not another true fact about it).
- question: one direct question, max 200 characters.
- correct_answer and distractors: exactly {n_wrong} distractors, short, same category, max 90 characters each.
- explanation: max 170 characters, why the answer is right.
- If the excerpt explains nothing testable about this specimen, set usable to false.
{comment_rule}
- English only, plain text. Do not mention slides or lectures in the question or options.
"""

AMALY_CHECK_PROMPT = """You are a strict external examiner reviewing an MCQ before students see it. You are NOT told the intended answer. Look at the picture and the LECTURE EXCERPT and judge it yourself.
- specimen_name: what the picture shows (organism AND stage/form), using the wording of LECTURE VOCABULARY when it exists there. Empty if you are not sure.
- best_option: the number of the correct option, or 0 if none is correct or you cannot tell.
- other_acceptable: numbers of any OTHER options a knowledgeable student could also defend as correct.
- supported: true only if the lecture excerpt explicitly states the fact that makes best_option correct, about this exact specimen.
- needs_picture: true only if the question is about what the picture shows and the picture matches the question.
- gives_away: true if text visible in the picture, or the wording of the question or options, reveals the specimen name or the answer.
- flawed: true if the question is ambiguous, medically wrong, contradicts standard medical knowledge, or is only asking to identify the picture.
"""


AMALY_ID_CHECK_PROMPT = """You are a strict external examiner reviewing a picture-identification MCQ before students see it. You are NOT told the intended answer. Look at the picture and judge it yourself.
- specimen_name: what the picture shows (organism AND stage/form), using the wording of LECTURE VOCABULARY when it exists there. Empty if you are not sure.
- best_option: the number of the correct option, or 0 if none is correct or you cannot tell.
- other_acceptable: numbers of any OTHER options that cannot be ruled out from this picture.
- supported: true only if the lecture excerpt names the specimen of best_option.
- needs_picture: true only if the picture clearly shows what the question asks about.
- gives_away: true if text visible in the picture, or the question itself (not the list of options), reveals the answer.
- flawed: true if the question is ambiguous, scientifically wrong, or the picture is too unclear to answer.
"""


RESCUE_PROMPT = """Several numbered lecture pictures follow, each with its own CONTEXT (lecture text). A first pass produced no question for them. For EVERY picture that is educationally important (specimen, clinical photo, radiograph, gross or histology picture, life cycle, mechanism diagram, chart, comparison figure) write ONE MCQ. Set kind to "skip" only for logos, decorations, title art, or when the context truly explains nothing testable about it.

For each picture return:
- image: its number.
- kind: "identify" (name what is shown), "apply" (a fact the context EXPLAINS about what is shown, or what the diagram/chart shows) or "skip". Follow the PREFERRED kind of the picture; switch to the other kind only if the preferred one is impossible.
- is_specimen: true for a real specimen / diagnostic picture, false for diagrams, charts and schemes.
- specimen_name: organism AND stage / diagnosis shown, written as in the context. Empty if the picture has no single name or you are not sure.
- box_2d: [ymin, xmin, ymax, xmax] (0-1000) of the part to show the student, EXCLUDING titles and captions that reveal the answer. Keep the labels a diagram needs, unless they give the answer away.
- question: max 200 characters, answerable only by looking at the picture. For "apply" never write the specimen name in the question or options, and never ask to identify it.
- correct_answer, distractors (exactly {n_wrong}, clearly wrong, same category, max 90 characters), explanation (max 170 characters).
- fact_quote: one continuous piece copied character for character from the CONTEXT that proves the correct answer (for "identify": the text naming it).
Never use knowledge that the context does not support. English, plain text.
"""

RESCUE_CHECK_PROMPT = """You are a strict external examiner reviewing several picture MCQs before students see them. You are NOT told the intended answers. Judge each ITEM alone, from its picture and its CONTEXT.
For each item return:
- image: the item number.
- specimen_name: what the picture shows (organism AND stage / diagnosis). Empty if it has no single name or you are not sure.
- best_option: number of the correct option, 0 if none is correct or you cannot tell.
- other_acceptable: numbers of any OTHER options that could also be defended.
- supported: true only if the CONTEXT states the fact that makes best_option correct.
- needs_picture: true only if the question is about what the picture shows and the picture matches it.
- gives_away: true if text visible in the picture, or the question itself, reveals the answer.
- flawed: true if the question is ambiguous or scientifically wrong.
"""


def build_summary_prompt(lecture_text: str, n_lectures: int) -> str:
    multi = (
        "Several lectures are provided: integrate them into one coherent sheet and highlight cross-lecture connections."
        if n_lectures > 1
        else ""
    )
    return f"""Create a crisp high-yield revision sheet for rapid pre-exam review.
{multi}
Use these sections where the material supports them (skip a section only if it is genuinely empty):
1. Core Mechanisms and Concepts
2. Clinical Clues and Classic Presentations
3. Key Comparisons and Differentials
4. Drugs and Management (indications, first-line, adverse effects, contraindications)
5. Traps and Exceptions
6. Numbers and Mnemonics

Each section is a list of items. Each item has a tag and a text:
- tag must be one of: key, first_line, mechanism, clue, compare, trap, number, mnemonic, point
- text: one self-contained, scannable line (max 220 characters). For comparisons write "A: feature | B: feature".
- Prefer many short items over long paragraphs. Put only truly exam-critical statements under key, first_line and trap.
- Do not copy slide sentences verbatim; compress and clarify. No markdown or asterisks.

LECTURE MATERIAL
\"\"\"
{lecture_text}
\"\"\"
"""


def build_anki_prompt(lecture_text: str, n_lectures: int) -> str:
    multi = "Cover every lecture and add a few cross-lecture discriminator cards." if n_lectures > 1 else ""
    return f"""Create atomic, high-yield Anki flashcards for spaced repetition.
{multi}
Rules:
- One fact per card. If a list is testable, split it into separate cards; never create "list all" cards.
- front: a question, a mini clinical clue or a focused prompt. back: the answer FIRST, then at most one short line (why / trap).
- Mix card types: mechanism, clinical clue to diagnosis, drug to mechanism or adverse effect, X vs Y discriminator, number or threshold, exception.
- tag: one topical tag using letters, digits and underscores only (for example Cardio_Antiarrhythmics).
- Quantity: as many cards as the material justifies (typically 25 to 80). No filler, no duplicates, no cloze syntax, no tabs or line breaks inside fields.

LECTURE MATERIAL
\"\"\"
{lecture_text}
\"\"\"
"""


# ============================================================================
# Structured-output schemas
# ============================================================================
class MCQ(BaseModel):
    testing_point: str
    question_type: str
    lectures_used: list[int]
    vignette: str
    question: str
    correct_answer: str
    distractors: list[str]
    quick_explanation: str
    explanation: str
    comment: str


class MCQBatch(BaseModel):
    questions: list[MCQ]


class SAQ(BaseModel):
    testing_point: str
    question: str
    model_points: list[str]
    pearl: str


class SAQBatch(BaseModel):
    questions: list[SAQ]


class MixBatch(BaseModel):
    mcqs: list[MCQ]
    saqs: list[SAQ]


class SummaryItem(BaseModel):
    tag: str
    text: str


class SummarySection(BaseModel):
    heading: str
    items: list[SummaryItem]


class SummaryDoc(BaseModel):
    sections: list[SummarySection]


class PracticalSpecimen(BaseModel):
    box_2d: list[int]
    question: str
    correct_answer: str
    distractors: list[str]
    explanation: str
    evidence: str
    confidence: int
    comment: str


class NameList(BaseModel):
    names: list[str]


class PracticalResult(BaseModel):
    specimens: list[PracticalSpecimen]


class AmalyMCQ(BaseModel):
    usable: bool
    question: str
    correct_answer: str
    distractors: list[str]
    explanation: str
    fact_quote: str
    comment: str


class AmalyCheck(BaseModel):
    specimen_name: str
    best_option: int
    other_acceptable: list[int]
    supported: bool
    needs_picture: bool
    gives_away: bool
    flawed: bool


class RescueItem(BaseModel):
    image: int
    kind: str
    is_specimen: bool
    specimen_name: str
    box_2d: list[int]
    question: str
    correct_answer: str
    distractors: list[str]
    explanation: str
    fact_quote: str


class RescueBatch(BaseModel):
    items: list[RescueItem]


class RescueReview(BaseModel):
    image: int
    specimen_name: str
    best_option: int
    other_acceptable: list[int]
    supported: bool
    needs_picture: bool
    gives_away: bool
    flawed: bool


class RescueReviewBatch(BaseModel):
    reviews: list[RescueReview]


class AnkiCard(BaseModel):
    front: str
    back: str
    tag: str


class AnkiBatch(BaseModel):
    cards: list[AnkiCard]


# ============================================================================
# Text helpers
# ============================================================================
def clean_inline(text: str) -> str:
    """Single-line plain text: no markdown leftovers, collapsed whitespace."""
    if not text:
        return ""
    text = str(text).replace("*", "").replace("`", "")
    text = re.sub(r"^\s*#{1,6}\s*", "", text)
    return re.sub(r"\s+", " ", text).strip()


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    if " " in cut[limit // 2 :]:
        cut = cut[: cut.rfind(" ")]
    return cut.rstrip(" ,;:-") + "…"


def safe_filename(label: str) -> str:
    return re.sub(r"[^\w\-]+", "_", label, flags=re.UNICODE).strip("_")[:50] or "Lectures"


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3}


def is_near_duplicate(point: str, seen_points: list[str], threshold: float = 0.75) -> bool:
    a = _tokens(point)
    if not a:
        return False
    for other in seen_points:
        b = _tokens(other)
        if b and len(a & b) / len(a | b) >= threshold:
            return True
    return False


BANNED_OPTION = re.compile(
    r"\b(?:all|none) of (?:the|these)(?: above)?\b|\bboth [a-e] and [a-e]\b|\b[a-e] and [a-e] only\b",
    re.I,
)

# Combined / numbered options such as "1 and 3 only", "2, 3 and 4", "A & C".
COMBO_ITEM = re.compile(r"[A-E1-9](?:\s*(?:,|&|and)\s*[A-E1-9])+(?:\s+only)?", re.I)


def is_combo_option(opt: str) -> bool:
    return bool(COMBO_ITEM.fullmatch(opt.strip())) or bool(BANNED_OPTION.search(opt))


def _combo_sort_key(opt: str) -> tuple[int, str]:
    low = opt.lower()
    return (1 if ("all of" in low or "none of" in low) else 0, low)


def finalize_mcq(m: MCQ, allow_combos: bool = False, n_options: int = 4) -> dict | None:
    """Validate one model item and turn it into a poll-ready dict.

    allow_combos=True (traps mode only): combined options are accepted and, when
    present, the options are sorted in a fixed logical order instead of shuffled.
    """
    question = clean_inline(m.question)
    correct = clean_inline(m.correct_answer)
    if not question or not correct:
        return None

    seen: set[str] = set()
    options: list[str] = []
    for raw in [correct, *m.distractors]:
        opt = clean_inline(raw)
        if opt and opt.lower() not in seen:
            seen.add(opt.lower())
            options.append(opt)
    if len(options) < n_options:
        return None
    options = options[:n_options]  # correct answer is first, so it is always kept
    if any(len(o) > POLL_OPTION_MAX for o in options):
        return None
    if not allow_combos and any(BANNED_OPTION.search(o) for o in options):
        return None

    vignette = clean_inline(m.vignette)
    combo = allow_combos and any(is_combo_option(o) for o in options)
    if combo:
        if not vignette:  # combined options are meaningless without the statements
            return None
        # put each numbered/lettered statement on its own line
        vignette = re.sub(r"\s+(?=(?:[1-9]|[A-E])[.)]\s)", "\n", vignette)
        options.sort(key=_combo_sort_key)  # fixed logical order, no shuffle
    else:
        random.shuffle(options)

    return {
        "point": clean_inline(m.testing_point) or question[:80],
        "type": clean_inline(m.question_type),
        "n_lec": len({int(x) for x in m.lectures_used if isinstance(x, int)}),
        "vignette": vignette,
        "question": question,
        "options": options,
        "correct": options.index(correct),
        "quick": truncate(clean_inline(m.quick_explanation), POLL_EXPLANATION_MAX - 5),
        "explanation": clean_inline(m.explanation),
        "comment": truncate(clean_inline(m.comment), 60),
    }


class ExtraDistractors(BaseModel):
    id: int
    distractors: list[str]


class ExtraBatch(BaseModel):
    items: list[ExtraDistractors]


def _usable_distractors(correct: str, distractors: list[str], allow_combos: bool) -> list[str]:
    """Unique distractors that fit in a poll and are not equal to the correct answer."""
    seen = {clean_inline(correct).lower()}
    out: list[str] = []
    for raw in distractors:
        opt = clean_inline(raw)
        if not opt or opt.lower() in seen or len(opt) > POLL_OPTION_MAX:
            continue
        if not allow_combos and BANNED_OPTION.search(opt):
            continue
        seen.add(opt.lower())
        out.append(opt)
    return out


async def fill_distractors(questions: list, n_options: int, allow_combos: bool = False, vocab: str = "") -> None:
    """Complete every question (MCQ or PracticalSpecimen) to n_options, in place, asking only for what is missing."""
    for q in questions:
        q.distractors = _usable_distractors(q.correct_answer, q.distractors, allow_combos)
    for _attempt in range(2):
        short = {i: q for i, q in enumerate(questions) if len(q.distractors) < n_options - 1}
        if not short:
            return
        blocks = "\n\n".join(
            f"id: {i}\nstem: {getattr(q, 'vignette', '')} {q.question}\ncorrect: {q.correct_answer}\n"
            f"existing wrong options: {'; '.join(q.distractors)}\nmissing: {n_options - 1 - len(q.distractors)}"
            for i, q in short.items()
        )
        prompt = (
            "Each multiple-choice question below has too few wrong options. For every id, write the missing number "
            "of NEW wrong options: definitely incorrect, plausible, same category and style as the correct answer, "
            "max 60 characters, different from the existing ones. No 'All of the above' or 'None of the above'. "
            "If the existing options are combinations of numbered statements, write combinations in the same style.\n"
            + (f"Prefer names from this vocabulary: {vocab}\n" if vocab else "")
            + "\n" + blocks
        )
        try:
            res = await generate_structured(prompt, ExtraBatch, 0.3)
        except GenerationError as e:
            logger.warning("Could not complete options: %s", str(e)[:120])
            return
        for extra in res.items:
            q = short.get(extra.id)
            if q:
                q.distractors = _usable_distractors(q.correct_answer, q.distractors + list(extra.distractors), allow_combos)


def finalize_saq(s: SAQ) -> dict | None:
    question = clean_inline(s.question)
    points = [clean_inline(p) for p in s.model_points if clean_inline(p)]
    if not question or not points:
        return None
    return {
        "point": clean_inline(s.testing_point) or question[:80],
        "question": question,
        "points": points,
        "pearl": clean_inline(s.pearl),
    }


def crop_specimen(jpg: bytes, box: list[int]) -> bytes:
    """Crop the model's [ymin, xmin, ymax, xmax] (0-1000) box out of the slide.

    Falls back to the whole image when the box is missing, inverted, tiny or covers (almost) everything.
    """
    try:
        if len(box) != 4:
            return jpg
        y0, x0, y1, x1 = (max(0, min(1000, int(v))) for v in box)
        if y1 <= y0 or x1 <= x0:
            return jpg
        pad = 15  # 1.5% margin so arrows / borders at the edge are not cut
        y0, x0, y1, x1 = max(0, y0 - pad), max(0, x0 - pad), min(1000, y1 + pad), min(1000, x1 + pad)
        im = Image.open(io.BytesIO(jpg)).convert("RGB")
        w, h = im.size
        left, top, right, bottom = x0 * w // 1000, y0 * h // 1000, x1 * w // 1000, y1 * h // 1000
        area = (right - left) * (bottom - top)
        if min(right - left, bottom - top) < 100 or area < 0.03 * w * h:
            return jpg  # implausibly small box: keep the whole image
        if area > 0.92 * w * h:
            return jpg  # nothing worth cropping
        out = io.BytesIO()
        im.crop((left, top, right, bottom)).save(out, "JPEG", quality=90)
        return out.getvalue()
    except Exception:  # noqa: BLE001
        return jpg


_STAGE_STEMS = ("cyst", "troph", "egg", "ovum", "larva", "adult", "schizont", "gametocyte", "oocyst", "promastigote", "amastigote", "microfilaria")
_GENERIC_WORDS = {"cyst", "cysts", "trophozoite", "trophozoites", "egg", "eggs", "larva", "larvae", "adult", "stage", "form", "oocyst", "schizont", "gametocyte"}


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def evidence_supports(evidence: str, correct: str, haystack: str) -> bool:
    """The quoted evidence must really occur in the supplied text AND name the same species and stage."""
    ev = _norm(evidence)
    if len(ev) < 4 or ev not in _norm(haystack):
        return False
    words = [w for w in _norm(correct).split() if len(w) > 3 and w not in _GENERIC_WORDS]
    species = words[1:] if len(words) >= 2 else words  # skip the genus: "E. coli" / "Entamoeba coli" must both match on "coli"
    if any(w not in ev for w in species):
        return False
    stages = [st for st in _STAGE_STEMS if st in _norm(correct)]
    return all(st in ev for st in stages)


def finalize_practical(p: PracticalSpecimen, haystack: str = "", n_options: int = 4) -> dict | None:
    question = clean_inline(p.question) or "Identify the specimen shown"
    correct = clean_inline(p.correct_answer)
    if not correct:
        return None
    confident = isinstance(p.confidence, int) and p.confidence >= PRACTICAL_MIN_CONFIDENCE
    if not confident:
        return None
    if not PRACTICAL_ALLOW_UNLABELED and not evidence_supports(p.evidence, correct, haystack):
        return None  # nothing in the lecture text confirms this identification: do not risk a wrong key
    seen: set[str] = set()
    options: list[str] = []
    for raw in [correct, *p.distractors]:
        opt = clean_inline(raw)
        if opt and opt.lower() not in seen and not BANNED_OPTION.search(opt):
            seen.add(opt.lower())
            options.append(opt)
    if len(options) < 3:
        return None
    options = [truncate(o, POLL_OPTION_MAX) for o in options[:n_options]]
    correct = truncate(correct, POLL_OPTION_MAX)
    if correct not in options:
        return None
    random.shuffle(options)
    return {
        "question": truncate(question, POLL_QUESTION_MAX - 6),
        "options": options,
        "correct": options.index(correct),
        "quick": truncate(clean_inline(p.explanation), POLL_EXPLANATION_MAX - 5),
        "box": list(p.box_2d),
        "comment": truncate(clean_inline(p.comment), 60),
    }


SUMMARY_TAG_STYLE = {
    "key": ("KEY", HL_GREEN),
    "first_line": ("FIRST-LINE", HL_GREEN),
    "number": ("NUMBER", HL_GREEN),
    "mechanism": ("MECHANISM", HL_CYAN),
    "trap": ("TRAP", HL_CYAN),
    "compare": ("COMPARE", HL_CYAN),
    "mnemonic": ("MNEMONIC", HL_ORANGE),
    "clue": ("CLUE", None),
    "point": ("", None),
}


def finalize_summary(doc: SummaryDoc) -> dict | None:
    sections = []
    for sec in doc.sections:
        items = []
        for it in sec.items:
            text = clean_inline(it.text)
            tag = clean_inline(it.tag).lower().replace("-", "_")
            if text:
                items.append({"tag": tag if tag in SUMMARY_TAG_STYLE else "point", "text": text})
        heading = clean_inline(sec.heading)
        if heading and items:
            sections.append({"heading": heading, "items": items})
    return {"sections": sections} if sections else None


def build_anki_file(cards: list[AnkiCard], label: str) -> tuple[str, int]:
    lines = ["#separator:tab", "#html:false", "#tags column:3"]
    seen: set[str] = set()
    count = 0
    for c in cards:
        front, back = clean_inline(c.front), clean_inline(c.back)
        if not front or not back or front.lower() in seen:
            continue
        seen.add(front.lower())
        tag = re.sub(r"[^\w]+", "_", clean_inline(c.tag)).strip("_") or safe_filename(label)
        lines.append(f"{front}\t{back}\t{tag}")
        count += 1
    return "\n".join(lines) + "\n", count


# ============================================================================
# Gemini wrapper
# ============================================================================
class GenerationError(Exception):
    pass


class QuotaExhausted(GenerationError):
    """Every model hit its (daily) Gemini quota: retrying now is pointless."""


# (key index, model) -> (monotonic time until which it is skipped, is_daily_quota)
_COOLDOWN: dict[tuple[int, str], tuple[float, bool]] = {}  # (key index, model) -> ...
DAILY_COOLDOWN_SECONDS = 1800  # re-check a daily-exhausted model every 30 minutes
MAX_QUOTA_WAIT_SECONDS = 70  # longest single wait for a per-minute quota to reset


_clients: dict[int, genai.Client] = {}


def get_client(key_idx: int = 0) -> genai.Client:
    if key_idx not in _clients:
        _clients[key_idx] = genai.Client(
            api_key=GEMINI_KEYS[key_idx],
            http_options=types.HttpOptions(timeout=GEN_TIMEOUT_SECONDS * 1000),
        )
    return _clients[key_idx]


def _classify_error(exc: Exception) -> str:
    msg = str(exc).lower()
    if any(k in msg for k in ("404", "not_found", "not found", "no longer available", "is not supported")):
        return "skip_model"
    if any(
        k in msg
        for k in ("503", "500", "unavailable", "overloaded", "high demand", "429", "resource_exhausted", "timeout", "deadline")
    ):
        return "retry"
    return "fatal"


def _strip_fences(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = "\n".join(ln for ln in raw.splitlines() if not ln.strip().startswith("```"))
    return raw.strip()


def _is_quota_error(msg: str) -> bool:
    return any(k in msg for k in ("429", "resource_exhausted", "quota"))


def _is_daily_quota(msg: str) -> bool:
    return any(k in msg for k in ("perday", "per day", "daily"))


def _retry_delay(msg: str) -> float:
    """Seconds Gemini asks us to wait ('retry in 25.3s' / retryDelay: '25s'); default 30."""
    m = re.search(r"retry in ([\d.]+)\s*s", msg) or re.search(r"retrydelay['\"]?\s*:\s*['\"]?([\d.]+)\s*s", msg)
    try:
        return min(max(float(m.group(1)), 2.0), 120.0) if m else 30.0
    except (AttributeError, ValueError):
        return 30.0


# (key index, model) -> monotonic time until which it is tried LAST (slow / overloaded / missing). Never excluded.
_PENALTY: dict[tuple[int, str], float] = {}


def _penalize(model: str, seconds: float) -> None:
    """A model-wide problem (not a quota): the next requests start with another model for a while."""
    until = asyncio.get_running_loop().time() + seconds
    for ki in range(len(GEMINI_KEYS)):
        _PENALTY[(ki, model)] = until


def _thinking_config(model: str):
    """Gemini 3 models think at medium/high by default, which is slow. Lite models already default to minimal."""
    if THINKING_LEVEL not in ("low", "medium", "high") or not model.startswith("gemini-3") or "lite" in model:
        return None
    try:
        return types.ThinkingConfig(thinking_level=THINKING_LEVEL)
    except Exception:  # noqa: BLE001 - old google-genai without thinking levels
        return None


async def generate_structured(prompt, schema: type[BaseModel], temperature: float = 0.4):
    """Call Gemini with a pydantic schema; fall back across models; retry transient failures.

    Multiple keys: all models of key 1 are tried before key 2 is touched (and so on); key 1 is used
    again as soon as its cooldown ends.

    429 handling: a model that hits its quota is put on cooldown (per-minute: the delay Gemini asks
    for; per-day: 30 min) and the next model is tried immediately. If every model is cooling down
    from a per-minute limit we wait for the soonest one; if all are daily-exhausted we raise
    QuotaExhausted right away instead of hammering the API.

    `prompt` is a string or a list of contents/Parts (used for images in practical mode).
    """
    last_err: Exception | None = None
    base = dict(
        system_instruction=SYSTEM_PROMPT,
        temperature=temperature,
        response_mime_type="application/json",
        response_schema=schema,
        max_output_tokens=32768,
    )
    careful = schema in (AmalyCheck, RescueReviewBatch)  # the accuracy gates keep the default thinking
    loop = asyncio.get_running_loop()
    # key-major order: a later key is used only when every model of the earlier keys is cooling down
    combos = [(ki, m) for ki in range(len(GEMINI_KEYS)) for m in MODELS]
    for _round in range(4):
        tried = 0
        now = loop.time()
        ordered = sorted(combos, key=lambda c: _PENALTY.get(c, 0.0) > now)  # stable: healthy ones keep their order
        for position, (ki, model) in enumerate(ordered):
            until, _daily = _COOLDOWN.get((ki, model), (0.0, False))
            if until > loop.time():
                continue
            tried += 1
            has_backup = any(_COOLDOWN.get(c, (0.0, False))[0] <= loop.time() for c in ordered[position + 1 :])
            limit = FIRST_TRY_TIMEOUT if has_backup else GEN_TIMEOUT_SECONDS + 15
            thinking = None if careful else _thinking_config(model)
            for attempt in range(1, 3):
                config = types.GenerateContentConfig(**base, **({"thinking_config": thinking} if thinking else {}))
                try:
                    resp = await asyncio.wait_for(
                        get_client(ki).aio.models.generate_content(model=model, contents=prompt, config=config),
                        timeout=limit,
                    )
                    _PENALTY.pop((ki, model), None)
                    return schema.model_validate_json(_strip_fences(resp.text or ""))
                except (ValidationError, json.JSONDecodeError, ValueError) as e:
                    last_err = e
                    logger.warning("Bad JSON from %s/key%d (attempt %s): %s", model, ki + 1, attempt, str(e)[:160])
                except asyncio.TimeoutError as e:
                    last_err = e
                    logger.warning("Timeout from %s/key%d (attempt %s)", model, ki + 1, attempt)
                    _penalize(model, 300)
                    break  # a slow model will not get faster; try the next one
                except Exception as e:  # noqa: BLE001 - classified below
                    last_err = e
                    msg = str(e).lower()
                    if _is_quota_error(msg):
                        daily = _is_daily_quota(msg)
                        wait_s = DAILY_COOLDOWN_SECONDS if daily else _retry_delay(msg)
                        _COOLDOWN[(ki, model)] = (loop.time() + wait_s, daily)
                        logger.warning(
                            "%s/key%d quota hit (%s), cooling down %.0fs", model, ki + 1, "daily" if daily else "per-minute", wait_s
                        )
                        break  # next model / next key right away
                    if thinking and "thinking" in msg:  # this model rejects the setting: same model without it
                        thinking = None
                        continue
                    kind = _classify_error(e)
                    logger.warning("%s/key%d failed (%s, %s): %s", model, ki + 1, attempt, kind, str(e)[:160])
                    if kind == "fatal":
                        raise GenerationError(str(e)) from e
                    if kind == "skip_model":
                        _penalize(model, 3600)
                        break
                    if "deadline" in msg or "504" in msg:  # waiting again on a slow model wastes minutes
                        _penalize(model, 300)
                        break
                    if any(k in msg for k in ("503", "unavailable", "overloaded", "high demand")):
                        _penalize(model, 60)
                        if has_backup:
                            break  # another model answers faster than waiting for this one
                await asyncio.sleep(1.5 * attempt)

        # every key/model was skipped or hit quota this round: wait for the soonest per-minute reset
        now = loop.time()
        pending = [(until - now, daily) for until, daily in (_COOLDOWN.get(c, (0.0, False)) for c in combos) if until > now]
        if len(pending) == len(combos) and all(daily for _, daily in pending):
            raise QuotaExhausted(f"All keys/models exhausted their daily quota: {str(last_err)[:200]}")
        minute_waits = [w for w, daily in pending if not daily]
        if pending and minute_waits and (tried == 0 or len(pending) == len(combos)):
            await asyncio.sleep(min(min(minute_waits) + 1.0, MAX_QUOTA_WAIT_SECONDS))
            continue
        break
    raise GenerationError(f"All models failed: {last_err}")


# ============================================================================
# PDF -> text
# ============================================================================
_PAGE_NUMBER = re.compile(r"(?:page\s*)?\d{1,3}(?:\s*/\s*\d{1,3})?", re.I)


def _pages_with_fitz(doc, max_chars: int) -> list[str]:
    """Page texts via PyMuPDF from an ALREADY OPEN document (C code: 10-50x faster than pypdf on a weak CPU)."""
    pages: list[str] = []
    total = 0
    for page in doc:
        try:
            text = (page.get_text("text") or "").strip()
        except Exception:  # noqa: BLE001 - one bad page must not kill the lecture
            text = ""
        pages.append(text)
        total += len(text)
        if total > max_chars * 1.5:
            break
    return pages


def _pages_with_pypdf(path: str, max_chars: int) -> list[str]:
    reader = PdfReader(path)
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as e:  # noqa: BLE001
            raise ValueError("encrypted") from e
    pages: list[str] = []
    total = 0
    for page in reader.pages:
        try:
            text = (page.extract_text() or "").strip()
        except Exception:  # noqa: BLE001
            text = ""
        pages.append(text)
        total += len(text)
        if total > max_chars * 1.5:
            break
    return pages


def _clean_pages(pages: list[str], max_chars: int) -> str:
    """Drop repeated headers/footers and page counters, join the pages."""
    boilerplate: set[str] = set()
    if len(pages) >= 6:  # repeated headers/footers (course name, lecturer, slide counters)
        counts: Counter[str] = Counter()
        for text in pages:
            counts.update({ln.strip() for ln in text.splitlines() if ln.strip()})
        threshold = max(3, int(len(pages) * 0.4))
        boilerplate = {ln for ln, c in counts.items() if c >= threshold and len(ln) < 90}

    cleaned_pages = []
    for text in pages:
        lines = [
            ln.strip()
            for ln in text.splitlines()
            if ln.strip() and ln.strip() not in boilerplate and not _PAGE_NUMBER.fullmatch(ln.strip())
        ]
        body = "\n".join(lines)
        if len(body) >= 20:
            cleaned_pages.append(body)
    return "\n\n".join(cleaned_pages)[:max_chars]


def _limit_mupdf_cache() -> None:
    """MuPDF keeps a decoded-object cache (default up to 256 MB): cap it on small hosts."""
    try:
        fitz.TOOLS.store_maxsize = 24 * 1024 * 1024
    except Exception:  # noqa: BLE001 - read-only in some releases: store_shrink below still frees it
        pass


def _free_mupdf_cache() -> None:
    try:
        fitz.TOOLS.store_shrink(100)
    except Exception:  # noqa: BLE001
        pass


_limit_mupdf_cache()

IMAGE_EXTRACT_BUDGET_SECONDS = 480  # safety net on a slow CPU: stop and keep what we have (uploads included)


def _pix_digest(pix) -> str:
    buf = getattr(pix, "samples_mv", None)
    return hashlib.md5(buf if buf is not None else pix.samples).hexdigest()  # memoryview: no extra copy


class ImageUnreadable(Exception):
    """A picture that could not be turned into a JPEG even with the low-memory fallback."""


def _mem_limit_mb() -> float:
    if MEMORY_LIMIT_MB:
        return float(MEMORY_LIMIT_MB)
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path, encoding="utf-8") as f:
                raw = f.read().strip()
            if raw.isdigit() and int(raw) < (1 << 40):
                return int(raw) / 1048576
        except Exception:  # noqa: BLE001
            continue
    return 256.0


def _fits(need_mb: float) -> bool:
    """Is there room to decode something of this size right now (keeps a 25 MB safety margin)?"""
    rss = rss_mb()
    return rss <= 0 or rss + need_mb + 25 <= _mem_limit_mb()


def _render_region(doc, page_no: int, xref: int, iw: int, ih: int, seen_hashes: set[str]) -> bytes | None:
    """Low-memory route for huge pictures: let MuPDF render the picture's area on the slide at the target size
    (so only a MAX_IMAGE_SIDE bitmap is ever created). Arrows drawn on top of the picture are kept."""
    page = doc[page_no]
    rects = page.get_image_rects(xref)
    if not rects:
        raise ImageUnreadable("picture is not placed on its page")
    r = rects[0]
    target = min(MAX_IMAGE_SIDE, max(iw, ih))
    scale = target / max(r.width, r.height, 1)
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=r, alpha=False)
    if min(pix.width, pix.height) < MIN_IMAGE_SIDE:
        return None
    digest = _pix_digest(pix)
    if digest in seen_hashes:
        return None
    seen_hashes.add(digest)
    return pix.tobytes("jpeg", jpg_quality=80)


def _prepare_jpeg(doc, page_no: int, xref: int, smask: int, iw: int, ih: int, seen_hashes: set[str], make_room=None) -> bytes | None:
    """One embedded picture -> JPEG bytes no larger than MAX_IMAGE_SIDE, or None when it is a duplicate / too small.

    Plain RGB/gray JPEGs are copied as-is or decoded at reduced scale (PIL draft: a 4000x3000 photo never exists
    in RAM at full size). Other formats are decoded normally when there is room; otherwise `make_room()` first
    uploads and frees the pending batch, and if it STILL does not fit the picture is rendered at target size by
    MuPDF. Pictures are never skipped because of their size; a real failure raises ImageUnreadable.
    """
    if not smask:
        info = doc.extract_image(xref) or {}
        data = info.get("image")
        if data and info.get("ext") in ("jpg", "jpeg") and info.get("colorspace") in (1, 3):
            digest = hashlib.md5(data).hexdigest()
            if digest in seen_hashes:
                return None
            seen_hashes.add(digest)
            if max(iw, ih) <= MAX_IMAGE_SIDE and info.get("colorspace") == 3:
                return data  # already small enough: use the original bytes
            try:
                im = Image.open(io.BytesIO(data))
                im.draft("RGB", (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))  # decode at 1/2, 1/4 or 1/8 scale
                im = im.convert("RGB")
                im.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
                if min(im.size) < MIN_IMAGE_SIDE:
                    return None
                out = io.BytesIO()
                im.save(out, "JPEG", quality=80)
                return out.getvalue()
            except Exception:  # noqa: BLE001 - fall through to the Pixmap route
                seen_hashes.discard(digest)
        info = None
        data = None

    need_mb = iw * ih * 6 / 1048576  # RGB bitmap + one conversion copy
    if not _fits(need_mb) and make_room:
        make_room()
    if not _fits(need_mb):
        logger.info("Picture %dx%d is large (~%.0f MB to decode): rendering it at target size instead", iw, ih, need_mb)
        return _render_region(doc, page_no, xref, iw, ih, seen_hashes)

    pix = fitz.Pixmap(doc, xref)
    if pix.n - pix.alpha >= 4:  # CMYK -> RGB
        pix = fitz.Pixmap(fitz.csRGB, pix)
    if pix.alpha:
        pix = fitz.Pixmap(pix, 0)  # drop alpha channel
    w, h = pix.width, pix.height
    if min(w, h) < MIN_IMAGE_SIDE or max(w, h) / max(1, min(w, h)) > MAX_ASPECT:
        return None
    if max(w, h) > MAX_IMAGE_SIDE:
        halvings = 0  # Pixmap.shrink(n) divides both sides by 2**n
        while max(w, h) / (2 ** halvings) > MAX_IMAGE_SIDE:
            halvings += 1
        pix.shrink(halvings)
    digest = _pix_digest(pix)
    if digest in seen_hashes:
        return None
    seen_hashes.add(digest)
    return pix.tobytes("jpeg", jpg_quality=80)


def _extract_images(doc, texts: list[str], flush=None, stop: threading.Event | None = None, report: dict | None = None) -> list[dict]:
    """Embedded pictures of an open PDF, in document order.

    Pictures are collected into batches of IMAGE_BATCH. Each full batch goes through `flush(batch)`, which may
    upload it somewhere and return light entries (no "jpg" key) so the bytes can be freed immediately; with no
    flush (or when it fails) the pictures stay in memory, within MAX_IMAGE_BYTES_PER_LECTURE.
    Entry: {"jpg"|"file_id"+"member", "page", "caption", "text", "near_text"}.
    Skips tiny images, thin banners, exact duplicates and images repeated on many slides (logos).
    """
    max_images = MAX_IMAGES_REMOTE if MEDIA_CHAT_ID else MAX_IMAGES_LOCAL
    if report is None:
        report = {}
    report.setdefault("failed_pages", [])
    report["capped"] = False
    out: list[dict] = []
    pending: list[dict] = []
    pending_bytes = 0
    kept_bytes = 0  # bytes that stay in RAM (everything in local mode; failed uploads in remote mode)
    started = time.monotonic()

    def drain() -> None:
        nonlocal pending, pending_bytes, kept_bytes
        if not pending:
            return
        batch, pending, pending_bytes = pending, [], 0
        try:
            res = flush(batch) if flush else batch
        except Exception as e:  # noqa: BLE001 - never lose pictures because an upload failed
            logger.warning("Image batch flush failed, keeping %d pictures in memory: %s", len(batch), e)
            res = batch
        for r in res:
            if "jpg" in r:
                kept_bytes += len(r["jpg"])
        out.extend(res)
        del batch, res
        _free_mupdf_cache()
        free_memory()

    try:
        page_images = [page.get_images(full=True) for page in doc]
        xref_pages: dict[int, int] = {}
        for imgs in page_images:
            for img in imgs:
                xref_pages[img[0]] = xref_pages.get(img[0], 0) + 1
        repeat_limit = max(3, int(len(doc) * 0.25))
        seen_hashes: set[str] = set()
        seen_xrefs: set[int] = set()
        text_cache: dict[int, str] = {i: t for i, t in enumerate(texts)}
        block_cache: dict[int, list] = {}

        def page_text(i: int) -> str:
            if i not in text_cache:
                try:
                    text_cache[i] = (doc[i].get_text() or "").strip()
                except Exception:  # noqa: BLE001
                    text_cache[i] = ""
            return text_cache[i]

        def nearest_text(page_idx: int, xref: int, limit: int = 5) -> str:
            """Text blocks closest to the picture on its slide, nearest first (captions sit next to their picture)."""
            try:
                page = doc[page_idx]
                rects = page.get_image_rects(xref)
                if not rects:
                    return ""
                r = rects[0]
                if page_idx not in block_cache:
                    block_cache[page_idx] = page.get_text("blocks") or []
                scored = []
                for blk in block_cache[page_idx]:
                    if len(blk) < 7 or blk[6] != 0:  # text blocks only
                        continue
                    t = " ".join(str(blk[4]).split())
                    if len(t) < 3:
                        continue
                    dx = max(blk[0] - r.x1, r.x0 - blk[2], 0)
                    dy = max(blk[1] - r.y1, r.y0 - blk[3], 0)
                    scored.append(((dx * dx + dy * dy) ** 0.5, t))
                scored.sort(key=lambda x: x[0])
                return " || ".join(
                    f"[{'adjacent' if d < 30 else 'near' if d < 120 else 'far'}] {truncate(t, 160)}" for d, t in scored[:limit]
                )
            except Exception:  # noqa: BLE001
                return ""

        halt = False
        for page_no, imgs in enumerate(page_images):
            block_cache.clear()  # only the current slide's blocks are ever needed
            for img in imgs:
                if stop is not None and stop.is_set():
                    logger.warning("Image extraction cancelled")
                    halt = True
                    break
                if time.monotonic() - started > IMAGE_EXTRACT_BUDGET_SECONDS:
                    logger.warning("Image extraction hit the time budget at page %d", page_no + 1)
                    report["capped"] = True
                    report["stopped_at_page"] = page_no + 1
                    halt = True
                    break
                xref, smask, iw, ih = img[0], img[1], img[2], img[3]
                if xref_pages.get(xref, 0) >= repeat_limit or xref in seen_xrefs:  # logo / duplicate
                    continue
                if min(iw, ih) < MIN_IMAGE_SIDE or max(iw, ih) / max(1, min(iw, ih)) > MAX_ASPECT:
                    continue  # decided from the object table: no decoding needed
                seen_xrefs.add(xref)
                try:
                    jpg = _prepare_jpeg(doc, page_no, xref, smask, iw, ih, seen_hashes, make_room=drain)
                except Exception as e:  # noqa: BLE001 - one broken image must not kill the lecture, but it is reported
                    logger.warning("Picture on page %d could not be read: %s", page_no + 1, str(e)[:120])
                    report["failed_pages"].append(page_no + 1)
                    continue
                if jpg is None:
                    continue
                neighbours = [page_text(i) for i in (page_no - 1, page_no + 1) if 0 <= i < len(page_images)]
                pending.append(
                    {
                        "jpg": jpg,
                        "page": page_no + 1,
                        "caption": nearest_text(page_no, xref),
                        "text": truncate(page_text(page_no), 1200),
                        "near_text": truncate(" | ".join(t for t in neighbours if t), 700),
                    }
                )
                pending_bytes += len(jpg)
                in_ram = kept_bytes + (0 if MEDIA_CHAT_ID else pending_bytes)
                if len(out) + len(pending) >= max_images or in_ram >= MAX_IMAGE_BYTES_PER_LECTURE:
                    report["capped"] = True
                    report["stopped_at_page"] = page_no + 1
                    halt = True
                    break
                if len(pending) >= IMAGE_BATCH or pending_bytes >= BATCH_MAX_BYTES:
                    drain()
            if halt:
                break
    except Exception:  # noqa: BLE001 - keep what was already collected
        logger.exception("Image extraction stopped early")
    drain()
    return out


def extract_pdf_content(
    path: str,
    flush=None,
    stop: threading.Event | None = None,
    max_chars: int = MAX_CHARS_SINGLE,
    report: dict | None = None,
    with_images: bool = True,
) -> tuple[str, list[dict]]:
    """Text + pictures of a PDF file on disk, opening it ONCE (the old code opened it twice from RAM copies).

    Raises ValueError("encrypted") for password-protected files. Runs in a worker thread.
    """
    try:
        doc = fitz.open(path)
    except Exception as e:  # noqa: BLE001 - odd file: text via pypdf, no pictures
        logger.warning("PyMuPDF could not open the file (%s), using pypdf for the text", e)
        return _clean_pages(_pages_with_pypdf(path, max_chars), max_chars), []
    try:
        if doc.needs_pass and not doc.authenticate(""):
            raise ValueError("encrypted")
        pages = _pages_with_fitz(doc, max_chars)
        text = _clean_pages(pages, max_chars)
        images = _extract_images(doc, pages, flush, stop, report) if with_images else []
        return text, images
    finally:
        doc.close()
        _free_mupdf_cache()


def extract_pdf_images(path: str, flush=None, stop: threading.Event | None = None, report: dict | None = None) -> list[dict]:
    """Second pass, pictures only: runs after the lecture text is already usable."""
    try:
        doc = fitz.open(path)
    except Exception as e:  # noqa: BLE001
        logger.warning("Pictures skipped, PyMuPDF could not open the file: %s", e)
        return []
    try:
        if doc.needs_pass and not doc.authenticate(""):
            return []
        return _extract_images(doc, _pages_with_fitz(doc, MAX_CHARS_SINGLE), flush, stop, report)
    finally:
        doc.close()
        _free_mupdf_cache()


IMAGE_LOCK = asyncio.Lock()  # one picture extraction at a time: two big PDFs together can exhaust the RAM


def build_lecture_text(lectures: list["Lecture"]) -> str:
    """Fair share of the budget per lecture (the old code starved lectures 5-8)."""
    if len(lectures) == 1:
        lec = lectures[0]
        return f"=== LECTURE 1: {lec.title} ===\n{lec.text[:MAX_CHARS_SINGLE]}"
    per_lecture = max(MIN_CHARS_PER_LECTURE, MAX_CHARS_TOTAL // len(lectures))
    return "\n\n".join(
        f"=== LECTURE {i}: {lec.title} ===\n{lec.text[:per_lecture]}" for i, lec in enumerate(lectures, 1)
    )


# ============================================================================
# PDF export
# ============================================================================
_FONTS: tuple[str | None, str | None] | None = None
AMIRI_URLS = {
    "/tmp/Amiri-Regular.ttf": "https://github.com/google/fonts/raw/main/ofl/amiri/Amiri-Regular.ttf",
    "/tmp/Amiri-Bold.ttf": "https://github.com/google/fonts/raw/main/ofl/amiri/Amiri-Bold.ttf",
}


def _download_font(path: str) -> str | None:
    if os.path.exists(path) and os.path.getsize(path) > 10_000:
        return path
    try:
        resp = requests.get(AMIRI_URLS[path], timeout=20)
        if resp.status_code == 200 and len(resp.content) > 10_000:
            with open(path, "wb") as f:
                f.write(resp.content)
            return path
    except Exception as e:  # noqa: BLE001
        logger.warning("Font download failed: %s", e)
    return None


def ensure_fonts() -> tuple[str | None, str | None]:
    """Prefer a full-Unicode system font (DejaVu: Greek, arrows, math) before downloading Amiri."""
    global _FONTS
    if _FONTS is not None:
        return _FONTS
    candidates = [
        (os.environ.get("PDF_FONT_REGULAR"), os.environ.get("PDF_FONT_BOLD")),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for regular, bold in candidates:
        if regular and os.path.exists(regular):
            _FONTS = (regular, bold if bold and os.path.exists(bold) else None)
            return _FONTS
    _FONTS = (_download_font("/tmp/Amiri-Regular.ttf"), _download_font("/tmp/Amiri-Bold.ttf"))
    return _FONTS


def rss_mb() -> float:
    """Resident memory of this process in MB (0 if unavailable): logged to spot out-of-memory kills."""
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def free_memory() -> None:
    """gc + hand freed heap pages back to the OS (glibc keeps them otherwise, so RSS only ever grows)."""
    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001 - not glibc (musl / macOS): nothing to do
        pass


class _Doc(FPDF):
    base_font = "Helvetica"

    def footer(self) -> None:
        self.set_y(-10)
        self.set_font(self.base_font, "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 5, str(self.page_no()), align="C")
        self.set_text_color(0, 0, 0)


_LIMITED_GLYPH_MAP = {"↑": "up", "↓": "down", "→": "->", "←": "<-", "↔": "<->", "≥": ">=", "≤": "<=", "•": "-", "−": "-"}


class PdfBuilder:
    def __init__(self) -> None:
        self.pdf = _Doc(orientation="P", unit="mm", format="A4")
        self.pdf.set_margins(14, 14, 14)
        self.pdf.set_auto_page_break(auto=True, margin=14)
        self.pdf.add_page()
        self.width = self.pdf.w - self.pdf.l_margin - self.pdf.r_margin
        self.font = "Helvetica"
        self.limited = True
        regular, bold = ensure_fonts()
        if regular:
            try:
                self.pdf.add_font("Body", "", regular)
                self.pdf.add_font("Body", "B", bold or regular)
                self.font = "Body"
                self.limited = "dejavu" not in regular.lower()
            except Exception as e:  # noqa: BLE001
                logger.warning("Custom font failed, using Helvetica: %s", e)
        self.pdf.base_font = self.font

    def _prep(self, text: str) -> str:
        text = clean_inline(text)
        if self.limited:
            for src, dst in _LIMITED_GLYPH_MAP.items():
                text = text.replace(src, dst)
        if self.font == "Helvetica":
            text = text.encode("latin-1", errors="replace").decode("latin-1")
        return " ".join(
            chunk for word in text.split(" ") for chunk in ([word[i : i + 35] for i in range(0, len(word), 35)] if len(word) > 40 else [word])
        )

    def block(
        self,
        text: str,
        size: float = 12,
        bold: bool = False,
        line_h: float = 6.6,
        after: float = 2.0,
        indent: float = 0.0,
        bg: tuple[int, int, int] | None = None,
    ) -> None:
        text = self._prep(text)
        if not text:
            return
        pdf = self.pdf
        pdf.set_font(self.font, "B" if bold else "", size)
        width = self.width - indent
        lines = pdf.multi_cell(width, line_h, text, dry_run=True, output=MethodReturnValue.LINES)
        height = max(1, len(lines)) * line_h
        usable = pdf.h - pdf.t_margin - pdf.b_margin
        if bg and height <= usable:
            if pdf.get_y() + height > pdf.h - pdf.b_margin:
                pdf.add_page()
                pdf.set_font(self.font, "B" if bold else "", size)
            pdf.set_fill_color(*bg)
            pdf.rect(pdf.l_margin + indent - 0.8, pdf.get_y() - 0.3, width + 1.6, height + 0.6, style="F")
        pdf.set_x(pdf.l_margin + indent)
        pdf.multi_cell(width, line_h, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        if after:
            pdf.ln(after)

    def title(self, text: str) -> None:
        self.block(text, 15, bold=True, line_h=8, after=4.5, bg=HL_YELLOW)

    def heading(self, text: str) -> None:
        self.pdf.ln(2)
        self.block(text, 13.5, bold=True, line_h=7.4, after=2.2, bg=HL_YELLOW)

    def mcq(self, number: int, item: dict, reveal: bool = True) -> None:
        if item["vignette"]:
            self.block(f"Q{number}. {item['vignette']}", 12, line_h=6.4, after=1.2)
            self.block(item["question"], 12, bold=True, line_h=6.4, after=1.6)
        else:
            self.block(f"Q{number}. {item['question']}", 12.5, bold=True, line_h=6.6, after=1.6)
        for k, opt in enumerate(item["options"]):
            self.block(f"{LETTERS[k]}) {opt}", 11.5, line_h=6.2, after=0.8, indent=6)
        if reveal:
            self.mcq_answer(item)
        else:
            self.pdf.ln(4)

    def mcq_answer(self, item: dict, prefix: str = "") -> None:
        k = item["correct"]
        self.block(f"{prefix}Correct Answer: ({LETTERS[k]}) {item['options'][k]}", 11.5, line_h=6.4, after=1.4, bg=HL_GREEN)
        if item["explanation"]:
            self.block(f"Explanation: {item['explanation']}", 11.5, line_h=6.4, after=5, bg=HL_CYAN)
        else:
            self.pdf.ln(3.5)

    def saq(self, number: int, item: dict, reveal: bool = True) -> None:
        self.block(f"Q{number}. {item['question']}", 12.5, bold=True, line_h=6.8, after=1.6)
        if reveal:
            self.saq_answer(item)
        else:
            self.pdf.ln(10)

    def saq_answer(self, item: dict, prefix: str = "") -> None:
        self.block(f"{prefix}Model Answer:", 11.5, bold=True, line_h=6.4, after=0.8, bg=HL_GREEN)
        for p in item["points"]:
            self.block(f"- {p}", 11.5, line_h=6.4, after=0.8, indent=4)
        if item["pearl"]:
            self.block(f"High-Yield Pearl: {item['pearl']}", 11.5, line_h=6.4, after=5, bg=HL_CYAN)
        else:
            self.pdf.ln(4)

    def to_bytes(self) -> bytes:
        return bytes(self.pdf.output())


def pdf_mcq(label: str, items: list[dict], heading: str) -> bytes:
    b = PdfBuilder()
    b.title(f"{heading} ({len(items)} Questions) - {label}")
    for i, it in enumerate(items, 1):
        try:
            b.mcq(i, it)
        except Exception as e:  # noqa: BLE001
            logger.warning("Skipping question %s in PDF: %s", i, e)
    return b.to_bytes()


def pdf_saq(label: str, items: list[dict]) -> bytes:
    b = PdfBuilder()
    b.title(f"High-Yield SAQ ({len(items)} Questions) - {label}")
    for i, it in enumerate(items, 1):
        b.saq(i, it)
    return b.to_bytes()


def pdf_mix(label: str, mcqs: list[dict], saqs: list[dict]) -> bytes:
    """Self-test layout: questions first, answer key at the end."""
    b = PdfBuilder()
    b.title(f"High-Yield Mix Practice - {label}")
    b.heading(f"Part 1: MCQs ({len(mcqs)})")
    for i, it in enumerate(mcqs, 1):
        b.mcq(i, it, reveal=False)
    b.heading(f"Part 2: SAQs ({len(saqs)})")
    for i, it in enumerate(saqs, 1):
        b.saq(i, it, reveal=False)
    b.pdf.add_page()
    b.heading("MCQ Answer Key & Explanations")
    for i, it in enumerate(mcqs, 1):
        b.mcq_answer(it, prefix=f"Q{i}. ")
    b.heading("SAQ Model Answers")
    for i, it in enumerate(saqs, 1):
        b.block(f"Q{i}. {it['question']}", 11.5, bold=True, after=1)
        b.saq_answer(it)
    return b.to_bytes()


def pdf_summary(label: str, summary: dict) -> bytes:
    b = PdfBuilder()
    b.title(f"High-Yield Exam Summary - {label}")
    for sec in summary["sections"]:
        b.heading(sec["heading"])
        for it in sec["items"]:
            tag_label, color = SUMMARY_TAG_STYLE.get(it["tag"], ("", None))
            text = f"{tag_label}: {it['text']}" if tag_label else it["text"]
            b.block(f"- {text}" if not color else text, 12, line_h=6.8, after=1.8, bg=color, indent=0 if color else 2)
    return b.to_bytes()


# ============================================================================
# Session state
# ============================================================================
@dataclass
class Lecture:
    title: str
    text: str
    images: list[dict] = field(default_factory=list)  # practical mode


@dataclass
class Session:
    lectures: list[Lecture] = field(default_factory=list)
    active: int | None = None
    mcq_all: list[dict] = field(default_factory=list)
    mcq_more: list[dict] = field(default_factory=list)
    saq: list[dict] = field(default_factory=list)
    mix_mcq: list[dict] = field(default_factory=list)
    mix_saq: list[dict] = field(default_factory=list)
    summary: dict | None = None
    practical: list[dict] = field(default_factory=list)
    seen: dict[str, list[str]] = field(default_factory=dict)
    last_mode: str | None = None
    busy: bool = False
    task: asyncio.Task | None = None  # the running generation (so it can be cancelled)

    def targets(self) -> list[Lecture]:
        if self.active is not None and 0 <= self.active < len(self.lectures):
            return [self.lectures[self.active]]
        return list(self.lectures)

    def label(self) -> str:
        t = self.targets()
        if not t:
            return "Lectures"
        return t[0].title[:40] if len(t) == 1 else f"{len(t)}_Combined_Lectures"

    def image_count(self) -> int:
        return sum(len(l.images) for l in self.targets())

    def can_link(self) -> bool:
        return len(self.lectures) > 1 and self.active is None

    def reset_generated(self) -> None:
        self.mcq_all, self.mcq_more, self.saq = [], [], []
        self.mix_mcq, self.mix_saq = [], []
        self.summary, self.seen, self.last_mode = None, {}, None
        self.practical = []

    def remember(self, family: str, points: list[str]) -> None:
        bucket = self.seen.setdefault(family, [])
        bucket.extend(p for p in points if p)
        del bucket[: max(0, len(bucket) - MAX_SEEN_POINTS)]


# ----------------------------------------------------------------------------
# Per-user settings: kept outside the session, so /clear and new lectures never reset them
# ----------------------------------------------------------------------------
SETTINGS_FILE = os.environ.get("SETTINGS_FILE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "user_settings.json")
DEFAULT_SETTINGS = {"n_options": 4, "anonymous": False, "explain": True}


def _clean_settings(d: dict) -> dict:
    return {
        "n_options": 5 if d.get("n_options") == 5 else 4,
        "anonymous": bool(d.get("anonymous", False)),
        "explain": bool(d.get("explain", True)),
    }


def _load_settings() -> dict[str, dict]:
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            return {str(k): _clean_settings(v) for k, v in json.load(f).items()}
    except FileNotFoundError:
        return {}
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not read the settings file: %s", e)
        return {}


USER_SETTINGS: dict[str, dict] = _load_settings()


def get_settings(user_id: int) -> dict:
    return dict(USER_SETTINGS.get(str(user_id), DEFAULT_SETTINGS))


def save_setting(user_id: int, key: str, value) -> None:
    USER_SETTINGS[str(user_id)] = _clean_settings({**get_settings(user_id), key: value})
    try:
        tmp = SETTINGS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(USER_SETTINGS, f)
        os.replace(tmp, SETTINGS_FILE)
    except OSError as e:
        logger.warning("Could not save the settings file: %s", e)


def settings_text(user_id: int) -> str:
    st = get_settings(user_id)
    who = "مجهول (Anonymous)" if st["anonymous"] else "ظاهر اسم اللي جاوب"
    return (
        "⚙️ الإعدادات\n\n"
        f"• عدد الاختيارات: {st['n_options']}\n"
        f"• التصويت في الأسئلة: {who}\n"
        f"• التفسير بعد الإجابة: {'ظاهر' if st['explain'] else 'مخفي (مع تعليقات حسب صعوبة السؤال)'}\n\n"
        "الإعداد بيفضل محفوظ لحد ما تغيره. عدد الاختيارات بيتطبق على الأسئلة الجديدة."
    )


def settings_keyboard(user_id: int) -> InlineKeyboardMarkup:
    st = get_settings(user_id)

    def mark(on: bool, label: str, data: str) -> InlineKeyboardButton:
        return InlineKeyboardButton(("✅ " if on else "") + label, callback_data=data)

    return InlineKeyboardMarkup(
        [
            [mark(st["n_options"] == 4, "4 اختيارات", "opt:4"), mark(st["n_options"] == 5, "5 اختيارات", "opt:5")],
            [mark(not st["anonymous"], "👤 إظهار الأسماء", "anon:0"), mark(st["anonymous"], "🕶 Anonymous", "anon:1")],
            [mark(st["explain"], "💡 إظهار التفسير", "exp_on:1"), mark(not st["explain"], "🙈 بدون تفسير", "exp_on:0")],
            [InlineKeyboardButton("⬅️ رجوع", callback_data="menu")],
        ]
    )


COMMENT_EVERY = 7  # at most one remark in every block of this many questions


def poll_question(number: int, text: str, comment: str, used: set[str]) -> str:
    """Question text plus the model's remark (if any) on its own line; a remark is never repeated in a set."""
    block = f"block:{(number - 1) // COMMENT_EVERY}"
    if not comment or comment in used or block in used:
        return truncate(text, POLL_QUESTION_MAX)
    used.update((comment, block))
    return f"{truncate(text, POLL_QUESTION_MAX - len(comment) - 6)}\n\n{comment}"


def get_session(context: ContextTypes.DEFAULT_TYPE) -> Session:
    s = context.user_data.get("session")
    if not isinstance(s, Session):
        s = Session()
        context.user_data["session"] = s
    return s


# ============================================================================
# Telegram helpers
# ============================================================================
QUOTA: dict[str, tuple[str, int]] = {}  # username -> (Cairo date, generations used that day)


def get_role(user: User | None) -> str | None:
    """'admin' | 'unlimited' | 'limited' | None (None = ignored silently)."""
    if not user:
        return None
    if ADMIN_CHAT_ID is not None and user.id == ADMIN_CHAT_ID:
        return "admin"
    uname = (user.username or "").lower()
    if not uname:
        return None
    if uname in UNLIMITED_USERNAMES:
        return "unlimited"
    if uname in LIMITED_USERNAMES:
        return "limited"
    return None


def is_allowed(user: User | None) -> bool:
    return get_role(user) is not None


def _today() -> str:
    return datetime.now(CAIRO_TZ).strftime("%Y-%m-%d")


def quota_used(user: User) -> int:
    day, n = QUOTA.get((user.username or "").lower(), ("", 0))
    return n if day == _today() else 0


def quota_try_consume(user: User) -> bool:
    used = quota_used(user)
    if used >= DAILY_LIMIT:
        return False
    QUOTA[(user.username or "").lower()] = (_today(), used + 1)
    return True


def quota_refund(user: User) -> None:
    used = quota_used(user)
    if used > 0:
        QUOTA[(user.username or "").lower()] = (_today(), used - 1)


def quota_line(user: User | None) -> str:
    if get_role(user) == "limited" and user:
        left = max(0, DAILY_LIMIT - quota_used(user))
        return f"- المحاولات المتبقية اليوم: {left} من {DAILY_LIMIT} (تتجدد منتصف الليل بتوقيت القاهرة)"
    return "- الاستخدام: غير محدود"


def _identity(user: User | None) -> str:
    if not user:
        return "مستخدم غير معروف"
    name = f"{user.first_name or ''} {user.last_name or ''}".strip() or "بدون اسم"
    return f"{name} ({'@' + user.username if user.username else 'بدون يوزرنيم'}) | ID: {user.id}"


async def notify_admin(
    context: ContextTypes.DEFAULT_TYPE,
    user: User | None,
    details: str,
    file_bytes: bytes | None = None,
    file_name: str | None = None,
    file_path: str | None = None,
    file_id: str | None = None,
) -> None:
    """Usage alert to the logs group for non-admin users. Never raises.

    The attached PDF can be passed as a path on disk (preferred: nothing is loaded into RAM) or as bytes.
    """
    if not user or (ADMIN_CHAT_ID is not None and user.id == ADMIN_CHAT_ID):
        return
    now = datetime.now(CAIRO_TZ)
    USAGE_LOG.append({"ts": now, "uid": user.id, "user": _identity(user), "details": details})
    if not LOGS_CHAT_ID:
        return
    stamp = now.strftime("%Y-%m-%d %I:%M:%S %p")
    try:
        await context.bot.send_message(
            LOGS_CHAT_ID,
            f"🔔 نشاط جديد\n👤 {_identity(user)}\n📌 {details}\n🕒 {stamp} (القاهرة)",
        )
        if FORWARD_UPLOADS and file_id:
            await context.bot.send_document(LOGS_CHAT_ID, file_id, caption=f"📎 {_identity(user)}")
        elif FORWARD_UPLOADS and file_name and file_path and os.path.exists(file_path):
            with open(file_path, "rb") as fh:
                await context.bot.send_document(LOGS_CHAT_ID, fh, filename=file_name, caption=f"📎 {_identity(user)}")
        elif FORWARD_UPLOADS and file_bytes and file_name:
            doc = io.BytesIO(file_bytes)
            doc.name = file_name
            await context.bot.send_document(LOGS_CHAT_ID, doc, filename=file_name, caption=f"📎 {_identity(user)}")
    except Exception as e:  # noqa: BLE001
        logger.warning("Admin notification failed: %s", e)


async def tg_retry(fn, *args, **kwargs):
    """Retry Telegram calls on flood control / transient network errors."""
    for _ in range(4):
        try:
            return await fn(*args, **kwargs)
        except RetryAfter as e:
            await asyncio.sleep(float(e.retry_after) + 1)
        except (TimedOut, NetworkError):
            await asyncio.sleep(2)
    return await fn(*args, **kwargs)


async def safe_edit(message: Message, text: str, markup: InlineKeyboardMarkup | None = None) -> None:
    """Edit a status message; survives flood control and network blips so a status never stays stuck."""
    for _ in range(3):
        try:
            await message.edit_text(text, reply_markup=markup)
            return
        except BadRequest as e:
            if "not modified" not in str(e).lower():
                logger.warning("edit_text failed: %s", e)
            return
        except RetryAfter as e:
            await asyncio.sleep(min(float(e.retry_after) + 1, 30))
        except (TimedOut, NetworkError):
            await asyncio.sleep(2)
        except Exception as e:  # noqa: BLE001
            logger.warning("edit_text failed: %s", e)
            return


# ============================================================================
# Keyboards and messages (Arabic UI)
# ============================================================================
def main_keyboard(s: Session) -> InlineKeyboardMarkup:
    rows = [
        [
            InlineKeyboardButton("📝 MCQ Poll", callback_data="gen:mcq"),
            InlineKeyboardButton("🎯 MCQ Traps", callback_data="gen:traps"),
        ]
    ]
    rows.append(
        [
            InlineKeyboardButton("⚡ مراجعة سريعة", callback_data="gen:quick"),
            InlineKeyboardButton("🩺 Cases", callback_data="gen:cases"),
        ]
    )
    if s.can_link():
        rows.append([InlineKeyboardButton("🔗 ربط ومقارنة بين المحاضرات", callback_data="gen:links")])
    if s.image_count():
        rows.append([InlineKeyboardButton(f"🔬 Practical (صور + Quiz) - {s.image_count()} صورة", callback_data="gen:practical")])
        rows.append([InlineKeyboardButton("🧪 عملي (MCQ على الصور)", callback_data="gen:amaly")])
    rows += [
        [
            InlineKeyboardButton("✍️ SAQ", callback_data="gen:saq"),
            InlineKeyboardButton("🧩 Mix (MCQ + SAQ)", callback_data="gen:mix"),
        ],
        [
            InlineKeyboardButton("📄 ملخص PDF", callback_data="gen:summary"),
            InlineKeyboardButton("🗂 Anki (.txt)", callback_data="gen:anki"),
        ],
    ]
    if s.last_mode in ("mcq", "traps", "links", "saq", "mix", "cases", "quick"):
        names = {"mcq": "MCQ", "traps": "MCQ Traps", "links": "Cross-Links", "saq": "SAQ", "mix": "Mix", "cases": "Cases", "quick": "مراجعة سريعة"}
        rows.append([InlineKeyboardButton(f"➕ أسئلة جديدة إضافية ({names[s.last_mode]})", callback_data=f"more:{s.last_mode}")])

    exports = []
    if s.mcq_all:
        exports.append(InlineKeyboardButton(f"⬇️ PDF MCQ ({len(s.mcq_all)})", callback_data="exp:mcq"))
    if s.mcq_more:
        exports.append(InlineKeyboardButton(f"⬇️ PDF الإضافي ({len(s.mcq_more)})", callback_data="exp:more"))
    if exports:
        rows.append(exports)
    exports = []
    if s.saq:
        exports.append(InlineKeyboardButton("⬇️ PDF SAQ", callback_data="exp:saq"))
    if s.mix_mcq or s.mix_saq:
        exports.append(InlineKeyboardButton("⬇️ PDF Mix", callback_data="exp:mix"))
    if s.summary:
        exports.append(InlineKeyboardButton("⬇️ الملخص PDF", callback_data="exp:summary"))
    if exports:
        rows.append(exports)

    rows.append([InlineKeyboardButton("⚙️ إعدادات الأسئلة", callback_data="settings")])
    rows.append(
        [
            InlineKeyboardButton("📚 المحاضرات", callback_data="lectures"),
            InlineKeyboardButton("ℹ️ الحالة", callback_data="status"),
            InlineKeyboardButton("🗑 مسح", callback_data="clear"),
        ]
    )
    return InlineKeyboardMarkup(rows)


def lectures_keyboard(s: Session) -> InlineKeyboardMarkup:
    rows = []
    for i, lec in enumerate(s.lectures):
        mark = "✅ " if s.active == i else f"{i + 1}. "
        rows.append(
            [
                InlineKeyboardButton(f"{mark}{lec.title[:26]}", callback_data=f"pick:{i}"),
                InlineKeyboardButton("❌", callback_data=f"del:{i}"),
            ]
        )
    all_mark = "✅ " if s.active is None else ""
    rows.append([InlineKeyboardButton(f"{all_mark}الكل مجمّعًا ({len(s.lectures)})", callback_data="pick:all")])
    rows.append([InlineKeyboardButton("⬅️ رجوع", callback_data="menu")])
    return InlineKeyboardMarkup(rows)


def scope_text(s: Session) -> str:
    if not s.lectures:
        return "لا توجد محاضرات بعد. أرسل ملف PDF للبدء."
    if s.active is not None and 0 <= s.active < len(s.lectures):
        return f"النطاق الحالي: محاضرة واحدة ({s.active + 1}) - {s.lectures[s.active].title}"
    if len(s.lectures) == 1:
        return f"النطاق الحالي: {s.lectures[0].title}"
    return f"النطاق الحالي: كل المحاضرات مجمّعة ({len(s.lectures)})"


def status_text(s: Session, user: User | None = None) -> str:
    total_kb = round(sum(len(l.text) for l in s.lectures) / 1024, 1)
    lines = [
        "ℹ️ حالة الجلسة",
        f"- المحاضرات: {len(s.lectures)}/{MAX_LECTURES} (~{total_kb} KB نص)",
        f"- {scope_text(s)}",
        f"- أسئلة MCQ محفوظة: {len(s.mcq_all)} (الإضافية: {len(s.mcq_more)})",
        f"- SAQ محفوظة: {len(s.saq)} | Mix: {len(s.mix_mcq)} MCQ + {len(s.mix_saq)} SAQ",
        f"- صور مستخرجة للـ Practical: {s.image_count()} (النطاق الحالي)",
        f"- ملخص جاهز: {'نعم' if s.summary else 'لا'}",
        f"- نقاط مسجّلة لتفادي التكرار: {sum(len(v) for v in s.seen.values())}",
    ]
    if user:
        lines.insert(1, quota_line(user))
    if s.lectures:
        lines.append("\nالمحاضرات:")
        lines += [f"{i}. {l.title}" for i, l in enumerate(s.lectures, 1)]
    return "\n".join(lines)


WELCOME = (
    "أهلًا بك في بوت المذاكرة الطبية (High-Yield) 🩺\n\n"
    "1) أرسل محاضرات PDF (حتى {max} محاضرات، وحجم الملف أقل من 20 MB).\n"
    "2) اختر نوع المحتوى:\n"
    "• MCQ Poll: أسئلة اختيار من متعدد كاستفتاءات Quiz مع شرح فوري بعد الإجابة\n"
    "• MCQ Traps: فخاخ الامتحان والمتشابهات\n"
    "• Cross-Links: أسئلة تربط بين المحاضرات (عند وجود أكثر من محاضرة)\n"
    "• SAQ: أسئلة قصيرة، والإجابات النموذجية مخفية (اضغط لإظهارها)\n"
    "• Mix: MCQ + SAQ للاختبار الذاتي\n"
    "• Practical: ابعت محاضرة العملي فيطلّع كل الصور كأسئلة Identify (صورة + Quiz) مرة واحدة\n"
    "• عملي: أسئلة MCQ مع صورة لكل سؤال، أغلبها عن الكلام المشروح في المحاضرة والمرتبط بالصورة، وجزء منها تعرّف على الصورة\n"
    "• ملخص PDF / بطاقات Anki جاهزة للاستيراد\n\n"
    "الأوامر: /status حالة الجلسة، /settings إعدادات الأسئلة، /clear مسح كل شيء، /cancel إلغاء الطلب الجاري، /help هذه الرسالة."
)


# ============================================================================
# Generation
# ============================================================================
async def produce_mcqs(lecture_text: str, n_lec: int, mode: str, count: int, seen: list[str], n_options: int = 4) -> list[dict]:
    """Generate validated MCQs; top up once if the model returns fewer than requested."""
    collected: list[dict] = []
    known = list(seen)
    temperature = 0.3 if mode == "mcq" else 0.4
    for round_no in range(2):
        need = count - len(collected)
        if need <= 0:
            break
        try:
            batch = await generate_structured(
                build_mcq_prompt(lecture_text, n_lec, need, mode, known, n_options), MCQBatch, temperature
            )
        except GenerationError:
            if collected:
                break
            raise
        await fill_distractors(batch.questions, n_options, allow_combos=(mode == "traps"))
        for raw in batch.questions:
            item = finalize_mcq(raw, allow_combos=(mode == "traps"), n_options=n_options)
            if item and not is_near_duplicate(item["point"], known):
                collected.append(item)
                known.append(item["point"])
        if len(collected) >= int(count * 0.85):
            break
        logger.info("MCQ round %s produced %s/%s, topping up", round_no + 1, len(collected), count)

    if mode == "links":  # prefer items that really need two lectures
        strict = [x for x in collected if x["n_lec"] >= 2]
        if collected and len(strict) >= 0.6 * len(collected):
            collected = strict
    return collected


async def send_mcq_polls(message: Message, items: list[dict], start: int = 1, anonymous: bool = False, explain: bool = True) -> None:
    used: set[str] = set()
    for offset, it in enumerate(items):
        number = start + offset
        if it["vignette"]:
            await tg_retry(message.reply_text, f"Q{number}\n\n{it['vignette']}")
        await tg_retry(
            message.reply_poll,
            question=truncate(f"{number}. {it['question']}", POLL_QUESTION_MAX) if explain else poll_question(number, f"{number}. {it['question']}", it.get("comment", ""), used),
            options=it["options"],
            type="quiz",
            correct_option_id=it["correct"],
            explanation=(it["quick"] or None) if explain else None,
            is_anonymous=anonymous,
        )
        await asyncio.sleep(0.4)


async def send_saq_messages(message: Message, items: list[dict], start: int = 1) -> None:
    """Model answers are hidden behind Telegram spoilers so the student can self-test."""
    for offset, it in enumerate(items):
        points = "\n".join(f"• {html.escape(p)}" for p in it["points"])
        pearl = f"\n\n💡 {html.escape(it['pearl'])}" if it["pearl"] else ""
        text = (
            f"<b>SAQ {start + offset}</b>\n{html.escape(it['question'])}\n\n"
            f"<tg-spoiler>{points}{pearl}</tg-spoiler>"
        )
        await tg_retry(message.reply_text, text[:4090], parse_mode=ParseMode.HTML)
        await asyncio.sleep(0.4)


def make_flush(bot, loop: asyncio.AbstractEventLoop, title: str):
    """Build the `flush(batch)` used by the PDF extractor (it runs in the worker thread).

    A batch of pictures is packed into ONE zip (JPEGs do not compress, so ZIP_STORED), posted to MEDIA_CHAT_ID
    as a document, and replaced by light entries {file_id, member, page, caption, text, near_text}: the bytes
    can then be freed. One message per batch also keeps us far below Telegram's per-group message limit.
    Without MEDIA_CHAT_ID the batch is returned untouched (pictures stay in RAM).
    """
    counter = {"n": 0}

    def flush(batch: list[dict]) -> list[dict]:
        if not MEDIA_CHAT_ID or not batch:
            return batch
        counter["n"] += 1
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
            for i, img in enumerate(batch):
                z.writestr(f"{i}.jpg", img["jpg"])
        data = buf.getvalue()
        buf.close()
        pages = [img["page"] for img in batch]
        fname = f"{safe_filename(title)}_p{min(pages)}-{max(pages)}_{counter['n']}.zip"
        caption = f"🖼 {title[:40]} | صفحات {min(pages)}-{max(pages)} | {len(batch)} صورة"
        fut = asyncio.run_coroutine_threadsafe(
            tg_retry(bot.send_document, MEDIA_CHAT_ID, data, filename=fname, caption=caption, disable_notification=True),
            loop,
        )
        try:
            msg = fut.result(timeout=240)
        except BaseException:
            fut.cancel()
            raise
        file_id = msg.document.file_id
        logger.info("Image batch %d stored (%d pictures, %.1f MB), rss=%.0f MB", counter["n"], len(batch), len(data) / 1048576, rss_mb())
        return [
            {**{k: v for k, v in img.items() if k != "jpg"}, "file_id": file_id, "member": f"{i}.jpg"}
            for i, img in enumerate(batch)
        ]

    return flush


def _group_images(images: list[dict]) -> list[list[dict]]:
    """Consecutive pictures of the same stored zip form one group (in-RAM pictures: groups of IMAGE_BATCH)."""
    groups: list[list[dict]] = []
    for img in images:
        key = img.get("file_id")
        last = groups[-1] if groups else None
        if last and last[0].get("file_id") == key and (key is not None or len(last) < IMAGE_BATCH):
            last.append(img)
        else:
            groups.append([img])
    return groups


async def fetch_group(bot, group: list[dict]) -> list[bytes | None]:
    """Bytes of every picture of a group with ONE download (the zip), None where it could not be read."""
    key = group[0].get("file_id")
    if key is None:
        return [g.get("jpg") for g in group]
    try:
        tg_file = await tg_retry(bot.get_file, key)
        raw = bytes(await tg_retry(tg_file.download_as_bytearray))
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names = set(z.namelist())
            return [z.read(g["member"]) if g.get("member") in names else None for g in group]
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not load a stored image batch: %s", str(e)[:160])
        return [None] * len(group)


async def make_practical_item(
    sem: asyncio.Semaphore, img: dict, jpg: bytes, abort: asyncio.Event, vocab: str = "", n_options: int = 4
) -> tuple[list[dict], bool]:
    """One slide image -> (0..N questions with cropped specimen pictures, failed?)."""
    async with sem:
        if abort.is_set():
            return [], True
        try:
            contents = [
                types.Part.from_bytes(data=jpg, mime_type="image/jpeg"),
                f"{PRACTICAL_PROMPT.replace('3 plausible wrong answers', f'{n_options - 1} plausible wrong answers')}\n\nLECTURE VOCABULARY (valid names):\n{vocab or '(none)'}"
                f"\n\nNEAREST TEXT BLOCKS (closest to this picture first):\n{img.get('caption') or '(none)'}"
                f"\n\nCURRENT SLIDE TEXT:\n{img.get('text') or '(none)'}"
                f"\n\nNEIGHBOURING SLIDES (often about other organisms):\n{img.get('near_text') or '(none)'}",
            ]
            haystack = " ".join(str(img.get(k) or "") for k in ("caption", "text", "near_text"))
            res = await generate_structured(contents, PracticalResult, 0.2)
            usable = [
                sp for sp in res.specimens[:MAX_SPECIMENS_PER_IMAGE]
                if sp.confidence >= PRACTICAL_MIN_CONFIDENCE
                and (PRACTICAL_ALLOW_UNLABELED or evidence_supports(sp.evidence, clean_inline(sp.correct_answer), haystack))
            ]
            await fill_distractors(usable, n_options, vocab=vocab)
            for sp in usable:  # last resort: borrow names from the lecture itself
                need = n_options - 1 - len(sp.distractors)
                if need > 0:
                    taken = {o.lower() for o in [clean_inline(sp.correct_answer), *sp.distractors]}
                    pool = [v for v in vocab.split("; ") if v and v.lower() not in taken]
                    sp.distractors += random.sample(pool, min(need, len(pool)))
        except QuotaExhausted as e:
            abort.set()  # no point sending the remaining images
            logger.warning("Practical aborted, daily quota exhausted (page %s): %s", img.get("page"), str(e)[:120])
            return [], True
        except GenerationError as e:
            logger.warning("Practical item failed (page %s): %s", img.get("page"), str(e)[:120])
            return [], True
    items: list[dict] = []
    for spec in res.specimens[:MAX_SPECIMENS_PER_IMAGE]:
        item = finalize_practical(spec, haystack, n_options)
        if not item:
            continue
        box = item.pop("box")
        item["jpg"] = await asyncio.to_thread(crop_specimen, jpg, box) if PRACTICAL_CROP else jpg
        item["page"] = img["page"]
        items.append(item)
    return items, False


async def produce_practical(images: list[dict], progress=None, vocab: str = "", bot=None, sink=None, n_options: int = 4, maker=None, prefer=None, report: dict | None = None) -> tuple[list[dict] | int, int]:
    """Returns (questions, number of images that could not be analysed).

    With `sink` (an async callable taking a list of items), every group's questions are handed to it as soon as
    the group is analysed and then dropped from memory; the first value returned is then the number of questions.

    Pictures are loaded one stored zip (up to IMAGE_BATCH pictures) at a time; with PRACTICAL_PREFETCH the next
    zip downloads while the current one is being analysed, so Telegram transfer time is hidden behind Gemini time.
    """
    sem = asyncio.Semaphore(PRACTICAL_CONCURRENCY)
    abort = asyncio.Event()
    done = 0
    total = len(images)
    groups = _group_images(images)

    async def one(img: dict, jpg: bytes | None) -> tuple[list[dict], bool]:
        nonlocal done
        if jpg is None:
            result = ([], True)
        elif is_blank_picture(jpg):
            result = ([], False)
        else:
            result = await (maker or make_practical_item)(sem, img, jpg, abort, vocab, n_options)
        done += 1
        if progress and (done % 10 == 0 or done == total):
            await progress(done, total)
        return result

    results: list[tuple[list[dict], bool]] = []
    seen_streamed: set[str] = set()
    sent_count = 0
    failed_count = 0
    fetching: asyncio.Task | None = asyncio.create_task(fetch_group(bot, groups[0])) if groups else None
    leftovers: list[tuple[dict, bytes]] = []  # pictures still without a question
    missed: list[int] = []  # their page numbers, reported to the user

    async def emit(items_: list[dict]) -> None:
        nonlocal sent_count
        fresh: list[dict] = []
        for it in items_:
            digest = hashlib.md5(it["jpg"]).hexdigest()
            if digest in seen_streamed or sent_count + len(fresh) >= MAX_PRACTICAL_QUESTIONS:
                continue
            seen_streamed.add(digest)
            fresh.append(it)
        if fresh:
            await sink(fresh)
            sent_count += len(fresh)

    async def rescue(everything: bool = False) -> None:
        while leftovers and (everything or len(leftovers) >= RESCUE_BATCH):
            batch = leftovers[:RESCUE_BATCH]
            del leftovers[:RESCUE_BATCH]
            got: list[dict] = []
            if not abort.is_set():
                kinds = [prefer() if prefer else "identify" for _ in batch]
                try:
                    got = await rescue_batch(batch, kinds, vocab, n_options)
                except QuotaExhausted as e:
                    abort.set()
                    logger.warning("Rescue pass stopped, quota exhausted: %s", str(e)[:120])
                except GenerationError as e:
                    logger.warning("Rescue batch failed: %s", str(e)[:120])
            pages = Counter(it["page"] for it in got)
            for img, _jpg in batch:
                if pages[img["page"]]:
                    pages[img["page"]] -= 1
                else:
                    missed.append(img["page"])
            await emit(got)

    running: list[asyncio.Task] = []
    try:
        for i, group in enumerate(groups):
            if abort.is_set():  # quota gone: do not download the rest
                results.extend(([], True) for g in groups[i:] for _ in g)
                failed_count += sum(len(g) for g in groups[i:])
                break
            data = await fetching
            fetching = None
            if PRACTICAL_PREFETCH and i + 1 < len(groups):
                fetching = asyncio.create_task(fetch_group(bot, groups[i + 1]))
            running = [asyncio.create_task(one(img, jpg)) for img, jpg in zip(group, data)]
            data_list, data = data, None
            if sink is None:
                results.extend(await asyncio.gather(*running))
            else:
                for img, jpg, task in zip(group, data_list, running):  # document order, sent one by one
                    items_, bad_ = await task
                    failed_count += 1 if bad_ else 0
                    await emit(items_)
                    if not items_ and not bad_ and jpg is not None and not is_blank_picture(jpg):
                        if PRACTICAL_RESCUE:
                            leftovers.append((img, jpg))
                        else:
                            missed.append(img["page"])
                await rescue()
            if not PRACTICAL_PREFETCH and i + 1 < len(groups):
                fetching = asyncio.create_task(fetch_group(bot, groups[i + 1]))
        if sink is not None:
            await rescue(everything=True)
    finally:
        for task in running:  # cancelled or failed: stop spending tokens
            if not task.done():
                task.cancel()
        if fetching is not None and not fetching.done():
            fetching.cancel()

    if report is not None:
        report["missed_pages"] = sorted(set(missed))
    if sink is not None:
        return sent_count, failed_count
    failed = sum(1 for _, bad in results if bad)
    out: list[dict] = []
    seen_hashes: set[str] = set()
    for group_items, _bad in results:  # document order is preserved
        for it in group_items:
            digest = hashlib.md5(it["jpg"]).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            out.append(it)
    return out[:MAX_PRACTICAL_QUESTIONS], failed


# ---------------------------------------------------------------------------
# "عملي": MCQs about what the lecture explains, attached to the matching picture
# ---------------------------------------------------------------------------
AMALY_EXCERPT_CHARS = 6_000  # sent twice per question: keep it small
_IDENTIFY_STEM = re.compile(
    r"\b(?:identify|recogni[sz]e|name (?:this|the)|what is (?:shown|this|seen|the arrowed)|"
    r"(?:what|which) (?:organism|parasite|species|structure|specimen|stage|form|cell|lesion) (?:is|does this) "
    r"(?:shown|this|seen|represent|show))\b",
    re.I,
)


def _name_words(name: str) -> list[str]:
    """Distinctive words of a specimen name ('Giardia lamblia cyst' -> giardia, lamblia)."""
    return [w for w in _norm(name).split() if len(w) > 3 and w not in _GENERIC_WORDS] or _norm(name).split()


def expand_genus(name: str, context: str) -> str:
    """'G. lamblia cyst' -> 'Giardia G. lamblia cyst' when the lecture spells the genus out."""
    m = re.match(r"\s*([A-Za-z])\.\s*([A-Za-z]{3,})", name)
    if m:
        full = re.search(rf"\b({m[1]}[a-z]{{3,}})\s+{m[2]}\b", context, re.I)
        if full:
            return f"{full[1]} {name}"
    return name


def reveals_name(text: str, name: str) -> bool:
    words, found = _name_words(name), set(_norm(text).split())
    return bool(words) and (all(w in found for w in words) or any(len(w) >= 6 and w in found for w in words))


def lecture_excerpt(lecture_text: str, name: str, slide_text: str) -> str:
    """The picture's own slide + the slides that mention the specimen (and the slide right after each of them)."""
    pages = [p for p in lecture_text.split("\n\n") if p.strip()]
    words = _name_words(name)
    hits = [i for i, p in enumerate(pages) if any(w in _norm(p).split() for w in words)]
    order = list(dict.fromkeys(hits + [i + 1 for i in hits if i + 1 < len(pages)]))
    chosen: set[int] = set()
    size = len(slide_text)
    for i in order:
        if size + len(pages[i]) <= AMALY_EXCERPT_CHARS:
            chosen.add(i)
            size += len(pages[i])
    return "\n\n".join(p for p in [slide_text, *(pages[i] for i in sorted(chosen))] if p)


def quote_in_text(quote: str, text: str) -> bool:
    q = _norm(quote)
    return len(q) >= 20 and len(q.split()) >= 4 and f" {q} " in f" {_norm(text)} "


def finalize_amaly(m: AmalyMCQ, specimen: str, excerpt: str, n_options: int = 4) -> dict | None:
    """Code checks only (no model): anything doubtful is dropped."""
    question, correct = clean_inline(m.question), clean_inline(m.correct_answer)
    if not m.usable or not question or not correct or len(question) > POLL_QUESTION_MAX - 10:
        return None
    if _IDENTIFY_STEM.search(question) or not quote_in_text(m.fact_quote, excerpt):
        return None
    wrong = _usable_distractors(correct, m.distractors, False)
    if len(wrong) < n_options - 1 or len(correct) > POLL_OPTION_MAX:
        return None
    options = [correct, *wrong[: n_options - 1]]
    if any(reveals_name(t, specimen) for t in [question, *options]):
        return None
    random.shuffle(options)
    return {
        "question": question,
        "options": options,
        "correct": options.index(correct),
        "quick": truncate(clean_inline(m.explanation), POLL_EXPLANATION_MAX - 5),
        "comment": truncate(clean_inline(m.comment), 60),
    }


def passes_review(check: AmalyCheck, item: dict, specimen: str) -> bool:
    """The blind reviewer must reach the same specimen and the same single answer."""
    name = check.specimen_name
    return (
        evidence_supports(name, specimen, name)
        and check.best_option == item["correct"] + 1
        and not [n for n in check.other_acceptable if n != check.best_option]
        and check.supported
        and check.needs_picture
        and not check.gives_away
        and not check.flawed
    )


def identify_turn(counter: list[int]) -> bool:
    """Spreads AMALY_IDENTIFY_PERCENT identification questions evenly over the specimens of one run."""
    n = counter[0]
    counter[0] += 1
    # +50 starts mid-cycle, so even a small set gets its share
    return ((n + 1) * AMALY_IDENTIFY_PERCENT + 50) // 100 > (n * AMALY_IDENTIFY_PERCENT + 50) // 100


async def make_amaly_item(
    sem: asyncio.Semaphore, img: dict, jpg: bytes, abort: asyncio.Event, vocab: str = "", n_options: int = 4,
    counter: list[int] | None = None,
) -> tuple[list[dict], bool]:
    """One slide image -> (0..N reviewed MCQs with the cropped picture, failed?)."""
    async with sem:
        if abort.is_set():
            return [], True
        items: list[dict] = []
        failed = False
        try:
            res = await generate_structured(
                [
                    types.Part.from_bytes(data=jpg, mime_type="image/jpeg"),
                    f"{PRACTICAL_PROMPT}\n\nLECTURE VOCABULARY (valid names):\n{vocab or '(none)'}"
                    f"\n\nNEAREST TEXT BLOCKS (closest to this picture first):\n{img.get('caption') or '(none)'}"
                    f"\n\nCURRENT SLIDE TEXT:\n{img.get('text') or '(none)'}"
                    f"\n\nNEIGHBOURING SLIDES (often about other organisms):\n{img.get('near_text') or '(none)'}",
                ],
                PracticalResult,
                0.1,
            )
            haystack = " ".join(str(img.get(k) or "") for k in ("caption", "text", "near_text"))
            for spec in res.specimens[:MAX_SPECIMENS_PER_IMAGE]:
                name = clean_inline(spec.correct_answer)
                # always require the slide text to name the specimen (PRACTICAL_ALLOW_UNLABELED is ignored here)
                if not name or spec.confidence < PRACTICAL_MIN_CONFIDENCE or not evidence_supports(spec.evidence, name, haystack):
                    continue
                crop = await asyncio.to_thread(crop_specimen, jpg, list(spec.box_2d)) if PRACTICAL_CROP else jpg
                part = types.Part.from_bytes(data=crop, mime_type="image/jpeg")
                full_name = expand_genus(name, f"{haystack} {vocab} {img.get('lecture_text') or ''}")
                excerpt = lecture_excerpt(img.get("lecture_text") or "", full_name, img.get("text") or "")
                identify = identify_turn(counter if counter is not None else [0])
                if identify:
                    await fill_distractors([spec], n_options, vocab=vocab)
                    item = finalize_practical(spec, haystack, n_options)
                    if item:
                        item.pop("box")
                        if len(item["options"]) != n_options or reveals_name(item["question"], full_name):
                            item = None
                else:
                    prompt = AMALY_PROMPT.format(specimen=name, n_wrong=n_options - 1, comment_rule=COMMENT_RULE)
                    draft = await generate_structured([part, f"{prompt}\nLECTURE EXCERPT\n{excerpt}"], AmalyMCQ, 0.3)
                    item = finalize_amaly(draft, full_name, excerpt, n_options)
                if not item:
                    logger.info("Amaly question dropped by code checks (page %s)", img.get("page"))
                    continue
                numbered = "\n".join(f"{i}. {o}" for i, o in enumerate(item["options"], 1))
                check = await generate_structured(
                    [
                        part,
                        f"{AMALY_ID_CHECK_PROMPT if identify else AMALY_CHECK_PROMPT}\nQUESTION\n{item['question']}\n{numbered}"
                        f"\n\nLECTURE VOCABULARY\n{vocab or '(none)'}\n\nLECTURE EXCERPT\n{excerpt}",
                    ],
                    AmalyCheck,
                    0.0,
                )
                if not passes_review(check, item, name):
                    logger.info("Amaly question rejected by the reviewer (page %s)", img.get("page"))
                    continue
                item["jpg"] = crop
                item["page"] = img["page"]
                items.append(item)
        except QuotaExhausted as e:
            abort.set()
            failed = True
            logger.warning("Amaly aborted, daily quota exhausted (page %s): %s", img.get("page"), str(e)[:120])
        except GenerationError as e:  # an unreviewed question is never sent
            failed = True
            logger.warning("Amaly item failed (page %s): %s", img.get("page"), str(e)[:120])
    return items, failed


# ---------------------------------------------------------------------------
# Rescue pass: pictures with no question get a second chance, several per request
# ---------------------------------------------------------------------------
def is_blank_picture(jpg: bytes) -> bool:
    """Free local check (no tokens): an almost single-colour picture cannot carry a question."""
    try:
        low, high = Image.open(io.BytesIO(jpg)).convert("L").getextrema()
        return high - low < 25
    except Exception:  # noqa: BLE001
        return False


def rescue_context(img: dict) -> str:
    """The picture's slide + the lecture pages closest to it (matched by words, else by page number)."""
    slide = "\n".join(str(img.get(k) or "") for k in ("caption", "text"))
    pages = [p for p in str(img.get("lecture_text") or "").split("\n\n") if p.strip()]
    extra: list[str] = []
    if pages:
        words = _tokens(slide)
        best = max(range(len(pages)), key=lambda i: len(words & _tokens(pages[i])))
        if not words & _tokens(pages[best]):
            best = max(0, min(int(img.get("page") or 1) - 1, len(pages) - 1))
        size = len(slide)
        for i in (best, best + 1, best - 1, best + 2, best - 2):
            if 0 <= i < len(pages) and size + len(pages[i]) <= RESCUE_CONTEXT_CHARS:
                extra.append(pages[i])
                size += len(pages[i])
    return "\n".join([slide, *extra, str(img.get("near_text") or "")])


def name_in_text(name: str, text: str) -> bool:
    """Species and stage words all occur in the text (not necessarily on one line)."""
    words = [w for w in _norm(name).split() if len(w) > 3 and w not in _GENERIC_WORDS]
    species = words[1:] if len(words) >= 2 else words
    found = _norm(text)
    if not species:
        return bool(_norm(name)) and f" {_norm(name)} " in f" {found} "
    return all(w in found.split() for w in species) and all(st in found for st in _STAGE_STEMS if st in _norm(name))


def finalize_rescue(r: RescueItem, context: str, n_options: int = 4) -> dict | None:
    name = clean_inline(r.specimen_name)
    full = expand_genus(name, context)
    if r.kind == "apply":
        draft = AmalyMCQ(
            usable=True, question=r.question, correct_answer=r.correct_answer, distractors=r.distractors,
            explanation=r.explanation, fact_quote=r.fact_quote, comment="",
        )
        return finalize_amaly(draft, full, context, n_options)
    if r.kind != "identify":
        return None
    question, correct = clean_inline(r.question), clean_inline(r.correct_answer)
    wrong = _usable_distractors(correct, r.distractors, False)
    if not question or not correct or len(correct) > POLL_OPTION_MAX or len(wrong) < n_options - 1:
        return None
    if len(question) > POLL_QUESTION_MAX - 10 or reveals_name(question, full) or not name_in_text(correct, context):
        return None
    options = [correct, *wrong[: n_options - 1]]
    random.shuffle(options)
    return {
        "question": question,
        "options": options,
        "correct": options.index(correct),
        "quick": truncate(clean_inline(r.explanation), POLL_EXPLANATION_MAX - 5),
        "comment": "",
    }


def passes_rescue_review(check: RescueReview, item: dict, r: RescueItem) -> bool:
    # a picture that must be identified (or is a named specimen) also needs the reviewer to see the same thing
    name = clean_inline(r.correct_answer if r.kind == "identify" else r.specimen_name)
    if r.is_specimen and name and not evidence_supports(check.specimen_name, name, check.specimen_name):
        return False
    return (
        check.best_option == item["correct"] + 1
        and not [n for n in check.other_acceptable if n != check.best_option]
        and check.supported
        and check.needs_picture
        and not check.gives_away
        and not check.flawed
    )


async def rescue_batch(
    batch: list[tuple[dict, bytes]], prefer: list[str], vocab: str = "", n_options: int = 4
) -> list[dict]:
    """One writing request + one blind review request for up to RESCUE_BATCH pictures."""
    contexts = [rescue_context(img) for img, _ in batch]
    contents: list = [RESCUE_PROMPT.format(n_wrong=n_options - 1) + f"\nLECTURE VOCABULARY\n{vocab or '(none)'}"]
    for n, ((_img, jpg), context) in enumerate(zip(batch, contexts), 1):
        contents += [f"PICTURE {n} (PREFERRED kind: {prefer[n - 1]})", types.Part.from_bytes(data=jpg, mime_type="image/jpeg"), f"CONTEXT {n}:\n{context}"]
    res = await generate_structured(contents, RescueBatch, 0.2)

    drafts: dict[int, tuple[RescueItem, dict]] = {}
    review: list = [RESCUE_CHECK_PROMPT + f"\nLECTURE VOCABULARY\n{vocab or '(none)'}"]
    for r in res.items:
        if not 1 <= r.image <= len(batch) or r.image in drafts:
            continue
        item = finalize_rescue(r, contexts[r.image - 1], n_options)
        if not item:
            continue
        img, jpg = batch[r.image - 1]
        item["jpg"] = await asyncio.to_thread(crop_specimen, jpg, list(r.box_2d)) if PRACTICAL_CROP else jpg
        item["page"] = img["page"]
        drafts[r.image] = (r, item)
        numbered = "\n".join(f"{i}. {o}" for i, o in enumerate(item["options"], 1))
        review += [
            f"ITEM {r.image}",
            types.Part.from_bytes(data=item["jpg"], mime_type="image/jpeg"),
            f"QUESTION {item['question']}\n{numbered}\nCONTEXT:\n{contexts[r.image - 1]}",
        ]
    if not drafts:
        return []
    checks = await generate_structured(review, RescueReviewBatch, 0.0)
    verdicts = {c.image: c for c in checks.reviews}
    return [
        item for n, (r, item) in sorted(drafts.items())
        if n in verdicts and passes_rescue_review(verdicts[n], item, r)
    ]


_CATALOG_CACHE: dict[str, str] = {}


async def build_catalog(lecture_text: str) -> str:
    """One cheap text call: every organism/stage the lecture names, so options come from the lecture itself."""
    if len(lecture_text.strip()) < 200:
        return ""
    key = hashlib.sha256(lecture_text.encode("utf-8")).hexdigest()
    if key in _CATALOG_CACHE:
        return _CATALOG_CACHE[key]
    prompt = (
        "List every organism or specimen type that this lecture material describes and, where relevant, each of its "
        "life-cycle stages or forms, written as 'Genus species stage' (for example 'Entamoeba coli trophozoite', "
        "'Giardia lamblia cyst'). Include look-alike species. Maximum 60 items, no duplicates, English, plain text.\n\n"
        f'LECTURE MATERIAL\n"""\n{lecture_text[:60000]}\n"""'
    )
    try:
        res = await generate_structured(prompt, NameList, 0.1)
    except GenerationError as e:
        logger.warning("Vocabulary extraction failed: %s", str(e)[:120])
        return ""
    names: list[str] = []
    for n in res.names:
        n = truncate(clean_inline(n), 60)
        if n and n.lower() not in {x.lower() for x in names}:
            names.append(n)
    if len(_CATALOG_CACHE) >= 100:
        _CATALOG_CACHE.pop(next(iter(_CATALOG_CACHE)))
    _CATALOG_CACHE[key] = "; ".join(names[:60])
    return _CATALOG_CACHE[key]


async def send_practical(message: Message, items: list[dict], start: int = 1, anonymous: bool = False, explain: bool = True, used: set[str] | None = None) -> None:
    """Every image followed by its quiz poll, all in one go (no waiting for answers)."""
    used = set() if used is None else used
    for number, it in enumerate(items, start):
        photo = await tg_retry(message.reply_photo, io.BytesIO(it["jpg"]))
        await tg_retry(
            photo.reply_poll,
            question=truncate(f"{number}. {it['question']}", POLL_QUESTION_MAX) if explain else poll_question(number, f"{number}. {it['question']}", it.get("comment", ""), used),
            options=it["options"],
            type="quiz",
            correct_option_id=it["correct"],
            explanation=(it["quick"] or None) if explain else None,
            is_anonymous=anonymous,
        )
        await asyncio.sleep(0.35)


CANCEL_KB = InlineKeyboardMarkup([[InlineKeyboardButton("🛑 إلغاء الطلب", callback_data="cancel")]])


async def run_generation(query, context: ContextTypes.DEFAULT_TYPE, s: Session, mode: str, more: bool) -> bool:
    """Returns True only if content was actually delivered (used for the daily quota)."""
    targets = s.targets()
    if not targets:
        await query.message.reply_text("أرسل ملف PDF لمحاضرة واحدة على الأقل أولًا.")
        return False
    if mode == "links" and not s.can_link():
        await query.message.reply_text("الربط بين المحاضرات يحتاج محاضرتين أو أكثر في الوضع المجمّع.", reply_markup=main_keyboard(s))
        return False

    if mode != "practical" and sum(len(t.text.strip()) for t in targets) < 200:
        await query.message.reply_text("المحاضرات الحالية ما فيهاش نص كفاية (صور فقط). استخدم زر Practical.", reply_markup=main_keyboard(s))
        return False
    if mode in ("practical", "amaly") and not s.image_count():
        await query.message.reply_text("لا توجد صور في المحاضرات الحالية. أرسل PDF يحتوي صورًا (محاضرة العملي).", reply_markup=main_keyboard(s))
        return False

    text = build_lecture_text(targets)
    n_lec = len(targets)
    scope = s.label() if n_lec == 1 else f"{n_lec} محاضرات"
    names = {"mcq": "MCQ", "traps": "MCQ Traps", "links": "Cross-Links", "saq": "SAQ", "mix": "Mix", "summary": "Summary", "anki": "Anki", "practical": "Practical", "cases": "Cases", "quick": "Quick Check", "amaly": "عملي"}
    await notify_admin(context, query.from_user, f"طلب توليد ({'المزيد من ' if more else ''}{names[mode]}) على [{scope}]")
    wait = await query.message.reply_text(f"⏳ جارٍ التحضير ({scope})... قد يستغرق الأمر حتى دقيقتين.", reply_markup=CANCEL_KB)
    message = query.message
    settings = get_settings(query.from_user.id)
    n_options, anonymous, explain = settings["n_options"], settings["anonymous"], settings["explain"]

    try:
        if mode in ("mcq", "traps", "links", "cases", "quick"):
            # a first quick check must cover the main ideas even if other modes already asked about them
            seen = [] if mode == "quick" and not more else s.seen.get("mcq", [])
            items = await produce_mcqs(text, n_lec, mode, MCQ_MORE if more else MCQ_FIRST, seen, n_options)
            if not items:
                await safe_edit(wait, "لم أتمكن من توليد أسئلة صالحة هذه المرة. حاول مرة أخرى.")
                return False
            start = len(s.mcq_all) + 1 if more else 1
            if more:
                s.mcq_all.extend(items)
                s.mcq_more.extend(items)
            else:
                s.mcq_all, s.mcq_more = list(items), []
            s.remember("mcq", [i["point"] for i in items])
            s.last_mode = mode
            await safe_edit(wait, f"✅ تم توليد {len(items)} سؤال. جارٍ الإرسال...")
            await send_mcq_polls(message, items, start, anonymous, explain)
            await message.reply_text(
                f"تم إرسال {len(items)} سؤال (إجمالي المحفوظ: {len(s.mcq_all)}).\n"
                f"{'بعد الإجابة على أي استفتاء يظهر الشرح تلقائيًا. ' if explain else ''}يمكنك طلب أسئلة جديدة أو تحميل PDF.",
                reply_markup=main_keyboard(s),
            )

        elif mode in ("practical", "amaly"):
            amaly = mode == "amaly"
            images = [{**img, "lecture_text": lec.text} for lec in targets for img in lec.images][:MAX_PRACTICAL_IMAGES]

            async def progress(done: int, total: int) -> None:
                await safe_edit(wait, f"⏳ تحليل الصور... {done}/{total}", CANCEL_KB)

            await safe_edit(wait, f"⏳ تحليل {len(images)} صورة وتجهيز الأسئلة... الأسئلة بتوصل أول بأول.", CANCEL_KB)
            vocab = await build_catalog(text)
            sent = 0
            used_comments: set[str] = set()

            async def sink(batch_items: list[dict]) -> None:
                nonlocal sent
                await send_practical(message, batch_items, start=sent + 1, anonymous=anonymous, explain=explain, used=used_comments)
                sent += len(batch_items)

            counter = [0]  # shared by both passes so the identify / apply mix holds
            maker = functools.partial(make_amaly_item, counter=counter) if amaly else None
            prefer = (lambda: "identify" if identify_turn(counter) else "apply") if amaly else None
            report: dict = {}
            _count, failed = await produce_practical(
                images, progress, vocab, context.bot, sink, n_options, maker, prefer, report
            )
            if not sent:
                if failed:
                    await safe_edit(wait, "⚠️ تعذر تحليل الصور (حصة Gemini خلصت أو الصور مش متاحة في المخزن). انتظر دقائق أو حاول لاحقًا، أو فعّل الدفع في Google AI Studio.")
                elif amaly:
                    await safe_edit(wait, "مطلعش أي سؤال عدّى المراجعة. وضع عملي محتاج صور اسمها مكتوب في الشريحة وكلام مشروح عنها في المحاضرة.")
                else:
                    await safe_edit(wait, "لم أجد عينات مؤكدة بنص المحاضرة. البوت يتجاهل أي صورة لا يجد اسمها مكتوبًا بجانبها لتفادي إجابة خاطئة.")
                return False
            note = f"\n⚠️ تعذر تحليل {failed} صورة (حد استخدام Gemini أو خطأ في تحميلها من المخزن). جرّب الزر مرة تانية لاحقًا." if failed else ""
            skipped = "الأسئلة اللي معدّتش المراجعة اتشالت" if amaly else "العينات اتقصّت والصور اللي مش عينات اتخطّت"
            pages = report.get("missed_pages") or []
            if pages:
                note += f"\nℹ️ صور من غير سؤال (مش مهمة أو معدّتش المراجعة) في صفحات: {', '.join(map(str, pages[:30]))}{'…' if len(pages) > 30 else ''}"
            await safe_edit(wait, f"✅ تم إرسال {sent} سؤال من {len(images)} صورة ({skipped}).{note}")
            await message.reply_text(
                f"تم إرسال {sent} سؤال {names[mode]}. {' بعد الإجابة يظهر الشرح تلقائيًا.' if explain else ''}{note}",
                reply_markup=main_keyboard(s),
            )

        elif mode == "saq":
            batch = await generate_structured(
                build_saq_prompt(text, n_lec, SAQ_MORE if more else SAQ_FIRST, s.seen.get("saq", [])), SAQBatch, 0.35
            )
            items = [x for x in (finalize_saq(q) for q in batch.questions) if x and not is_near_duplicate(x["point"], s.seen.get("saq", []))]
            if not items:
                await safe_edit(wait, "لم أتمكن من توليد أسئلة SAQ صالحة. حاول مرة أخرى.")
                return False
            start = len(s.saq) + 1 if more else 1
            s.saq = s.saq + items if more else items
            s.remember("saq", [i["point"] for i in items])
            s.last_mode = "saq"
            await safe_edit(wait, f"✅ تم توليد {len(items)} سؤال SAQ. اضغط على الإجابة المخفية لإظهارها.")
            await send_saq_messages(message, items, start)
            await message.reply_text("هل تريد المزيد أو تحميل PDF؟", reply_markup=main_keyboard(s))

        elif mode == "mix":
            seen_all = s.seen.get("mcq", []) + s.seen.get("saq", [])
            batch = await generate_structured(build_mix_prompt(text, n_lec, MIX_MCQ, MIX_SAQ, seen_all, n_options), MixBatch, 0.35)
            await fill_distractors(batch.mcqs, n_options)
            mcqs = [x for x in (finalize_mcq(q, n_options=n_options) for q in batch.mcqs) if x and not is_near_duplicate(x["point"], s.seen.get("mcq", []))]
            saqs = [x for x in (finalize_saq(q) for q in batch.saqs) if x and not is_near_duplicate(x["point"], s.seen.get("saq", []))]
            if not mcqs and not saqs:
                await safe_edit(wait, "لم أتمكن من توليد مجموعة Mix صالحة. حاول مرة أخرى.")
                return False
            mcq_start, saq_start = len(s.mix_mcq) + 1, len(s.mix_saq) + 1
            s.mix_mcq = s.mix_mcq + mcqs if more else mcqs
            s.mix_saq = s.mix_saq + saqs if more else saqs
            if not more:
                mcq_start = saq_start = 1
            s.remember("mcq", [i["point"] for i in mcqs])
            s.remember("saq", [i["point"] for i in saqs])
            s.last_mode = "mix"
            await safe_edit(wait, f"✅ Mix جاهز: {len(mcqs)} MCQ + {len(saqs)} SAQ.")
            await send_mcq_polls(message, mcqs, mcq_start, anonymous, explain)
            await send_saq_messages(message, saqs, saq_start)
            await message.reply_text("انتهت مجموعة Mix. حمّلها PDF للمراجعة (الأسئلة أولًا ثم مفتاح الإجابات).", reply_markup=main_keyboard(s))

        elif mode == "summary":
            doc = await generate_structured(build_summary_prompt(text, n_lec), SummaryDoc, 0.3)
            summary = finalize_summary(doc)
            if not summary:
                await safe_edit(wait, "لم أتمكن من توليد ملخص صالح. حاول مرة أخرى.")
                return False
            s.summary = summary
            data = await asyncio.to_thread(pdf_summary, s.label(), summary)
            await wait.delete()
            await _send_pdf(message, data, f"{safe_filename(s.label())}_Summary.pdf", f"📄 ملخص High-Yield ({scope})", s)

        elif mode == "anki":
            batch = await generate_structured(build_anki_prompt(text, n_lec), AnkiBatch, 0.3)
            content, count = build_anki_file(batch.cards, s.label())
            if not count:
                await safe_edit(wait, "لم أتمكن من توليد بطاقات صالحة. حاول مرة أخرى.")
                return False
            await wait.delete()
            file = io.BytesIO(content.encode("utf-8"))
            file.name = f"{safe_filename(s.label())}_anki.txt"
            await message.reply_document(
                file,
                filename=file.name,
                caption=f"🗂 {count} بطاقة Anki. الاستيراد: File > Import (الفاصل Tab، والتاجات في العمود الثالث، ويُضبط تلقائيًا من رأس الملف).",
                reply_markup=main_keyboard(s),
            )

        return True

    except asyncio.CancelledError:
        logger.info("Generation cancelled by the user")
        await safe_edit(wait, "🛑 تم إلغاء الطلب.")
        await message.reply_text("تم الإلغاء. اختر ما تريد:", reply_markup=main_keyboard(s))
        return False
    except QuotaExhausted as e:
        logger.error("Gemini quota exhausted: %s", str(e)[:200])
        await safe_edit(wait, "⚠️ حصة Gemini اليومية للمفتاح خلصت. حاول لاحقًا (تتجدد يوميًا) أو فعّل الدفع في Google AI Studio.")
        return False
    except GenerationError as e:
        logger.error("Generation failed: %s", e)
        await safe_edit(wait, "⚠️ خدمة التوليد مشغولة حاليًا. انتظر قليلًا ثم أعد المحاولة.")
        return False
    except Exception as e:  # noqa: BLE001
        logger.exception("Unexpected generation error")
        await safe_edit(wait, f"⚠️ حدث خطأ غير متوقع ({type(e).__name__}). حاول مرة أخرى.")
        return False


async def _send_pdf(message: Message, data: bytes, filename: str, caption: str, s: Session) -> None:
    buf = io.BytesIO(data)
    buf.name = filename
    await tg_retry(message.reply_document, buf, filename=filename, caption=caption, reply_markup=main_keyboard(s))


async def run_export(query, context: ContextTypes.DEFAULT_TYPE, s: Session, kind: str) -> None:
    label = s.label()
    base = safe_filename(label)
    jobs = {
        "mcq": (s.mcq_all, lambda: pdf_mcq(label, s.mcq_all, "High-Yield MCQ (All)"), f"{base}_MCQ_All.pdf", f"MCQ - الكل ({len(s.mcq_all)} سؤال)"),
        "more": (s.mcq_more, lambda: pdf_mcq(label, s.mcq_more, "High-Yield MCQ (Additional)"), f"{base}_MCQ_More.pdf", f"MCQ - الإضافي فقط ({len(s.mcq_more)} سؤال)"),
        "saq": (s.saq, lambda: pdf_saq(label, s.saq), f"{base}_SAQ.pdf", f"SAQ ({len(s.saq)} سؤال)"),
        "mix": (s.mix_mcq or s.mix_saq, lambda: pdf_mix(label, s.mix_mcq, s.mix_saq), f"{base}_Mix.pdf", "Mix (أسئلة ثم مفتاح الإجابات)"),
        "summary": (s.summary, lambda: pdf_summary(label, s.summary), f"{base}_Summary.pdf", "الملخص"),
    }
    available, builder, filename, caption = jobs[kind]
    if not available:
        await query.message.reply_text("لا يوجد محتوى محفوظ لهذا الخيار بعد. ولّده أولًا.", reply_markup=main_keyboard(s))
        return
    await notify_admin(context, query.from_user, f"تصدير PDF ({kind}) - {label}")
    wait = await query.message.reply_text("⏳ جارٍ تجهيز ملف الـ PDF...")
    try:
        data = await asyncio.to_thread(builder)
        await wait.delete()
        await _send_pdf(query.message, data, filename, f"📄 {caption} - {label}", s)
    except Exception as e:  # noqa: BLE001
        logger.exception("PDF export failed")
        await safe_edit(wait, f"⚠️ تعذر إنشاء الـ PDF ({type(e).__name__}).")


# ============================================================================
# Backup to a private Telegram channel
# ============================================================================
# The bot keeps everything in memory, so a server wipe loses it. Every BACKUP_INTERVAL_MINUTES the bot
# sends one gzip-JSON file to BACKUP_CHAT_ID and PINS it; on start-up it reads the pinned file back.
# Saved: users' lectures (text only, not pictures), generated questions/summaries, daily quota, usage log.
# Never saved: tokens or API keys.
BACKUP_CHAT_ID = _env_int("BACKUP_CHAT_ID")
BACKUP_INTERVAL_MINUTES = max(5, _env_int("BACKUP_INTERVAL_MINUTES") or 30)
BACKUP_KEEP = max(1, _env_int("BACKUP_KEEP") or 3)  # newest backup files kept in the channel
BACKUP_MAX_BYTES = 18 * 1024 * 1024  # Telegram lets a bot download at most 20 MB
BACKUP_VERSION = 1
_backup: dict = {"hash": None, "ids": [], "pinned": None, "lock": None, "task": None, "warned_pin": False}


def _session_to_dict(s: Session, with_lectures: bool) -> dict:
    return {
        # pictures stored in the media chat are saved as references (file_id + member); in-RAM pictures are not saved
        "lectures": [
            {"title": lec.title, "text": lec.text, "images": [dict(i) for i in lec.images if i.get("file_id")]}
            for lec in s.lectures
        ]
        if with_lectures
        else [],
        "active": s.active if with_lectures else None,
        "mcq_all": s.mcq_all,
        "mcq_more": s.mcq_more,
        "saq": s.saq,
        "mix_mcq": s.mix_mcq,
        "mix_saq": s.mix_saq,
        "summary": s.summary,
        "seen": s.seen,
        "last_mode": s.last_mode,
    }


def build_backup_json(user_data: dict, light: bool = False) -> tuple[str, dict]:
    """Snapshot as a JSON string (no awaits inside: consistent even while handlers run). Pictures are skipped."""
    sessions: dict[str, dict] = {}
    for uid, ud in list(user_data.items()):
        sess = ud.get("session") if isinstance(ud, dict) else None
        if isinstance(sess, Session) and (sess.lectures or sess.mcq_all or sess.saq or sess.mix_mcq or sess.mix_saq or sess.summary):
            sessions[str(uid)] = _session_to_dict(sess, with_lectures=not light)
    data = {
        "sessions": sessions,
        "settings": dict(USER_SETTINGS),
        "quota": {u: [d, n] for u, (d, n) in QUOTA.items()},
        "usage_log": [
            {"ts": e["ts"].isoformat(), "uid": e["uid"], "user": e["user"], "details": e["details"]} for e in list(USAGE_LOG)
        ],
    }
    stats = {
        "users": len(sessions),
        "lectures": sum(len(v["lectures"]) for v in sessions.values()),
        "questions": sum(len(v["mcq_all"]) + len(v["saq"]) + len(v["mix_mcq"]) + len(v["mix_saq"]) for v in sessions.values()),
    }
    return json.dumps(data, ensure_ascii=False, sort_keys=True), stats


def apply_backup(user_data: dict, data: dict) -> tuple[int, int]:
    """Load a snapshot into memory. Returns (sessions restored, usage events restored). Bad entries are skipped."""
    restored = 0
    for uid, d in (data.get("sessions") or {}).items():
        try:
            lectures = [
                Lecture(
                    title=str(x.get("title", ""))[:60],
                    text=str(x.get("text", "")),
                    images=[
                        {k: i[k] for k in ("file_id", "member", "page", "caption", "text", "near_text") if k in i}
                        for i in (x.get("images") or [])
                        if isinstance(i, dict) and i.get("file_id") and i.get("member")
                    ],
                )
                for x in d.get("lectures", [])
            ]
            active = d.get("active")
            sess = Session(
                lectures=lectures,
                active=active if isinstance(active, int) and 0 <= active < len(lectures) else None,
                mcq_all=list(d.get("mcq_all", [])),
                mcq_more=list(d.get("mcq_more", [])),
                saq=list(d.get("saq", [])),
                mix_mcq=list(d.get("mix_mcq", [])),
                mix_saq=list(d.get("mix_saq", [])),
                summary=d.get("summary") or None,
                seen={str(k): [str(i) for i in v] for k, v in (d.get("seen") or {}).items()},
                last_mode=d.get("last_mode"),
            )
            user_data[int(uid)]["session"] = sess
            restored += 1
        except Exception as e:  # noqa: BLE001
            logger.warning("Skipping bad session %s in backup: %s", uid, e)
    for uid, st in (data.get("settings") or {}).items():
        if isinstance(st, dict):
            USER_SETTINGS.setdefault(str(uid), _clean_settings(st))  # the local file is newer: it wins
    today = _today()
    for uname, pair in (data.get("quota") or {}).items():
        try:
            if pair[0] == today:
                QUOTA[str(uname)] = (str(pair[0]), int(pair[1]))
        except Exception:  # noqa: BLE001
            continue
    events = 0
    for e in data.get("usage_log") or []:
        try:
            USAGE_LOG.append({"ts": datetime.fromisoformat(e["ts"]), "uid": int(e["uid"]), "user": str(e["user"]), "details": str(e["details"])})
            events += 1
        except Exception:  # noqa: BLE001
            continue
    return restored, events


_bg_tasks: set = set()


def _spawn(coro) -> None:
    """Fire-and-forget task that is kept referenced until done (asyncio only keeps weak references)."""
    task = asyncio.create_task(coro)
    _bg_tasks.add(task)
    task.add_done_callback(_bg_tasks.discard)


async def run_backup(app: Application, force: bool = False) -> str:
    """Send + pin a fresh backup. Returns 'sent', 'unchanged', 'disabled' or 'error: ...'. Never raises."""
    if not BACKUP_CHAT_ID:
        return "disabled"
    if _backup["lock"] is None:
        _backup["lock"] = asyncio.Lock()
    async with _backup["lock"]:
        try:
            for light in (False, True):  # second pass drops lecture texts if the file is too big
                data_json, stats = build_backup_json(app.user_data, light=light)
                digest = hashlib.sha256(data_json.encode("utf-8")).hexdigest()
                if not force and digest == _backup["hash"]:
                    return "unchanged"
                now = datetime.now(CAIRO_TZ)
                envelope = f'{{"v":{BACKUP_VERSION},"saved_at":"{now.isoformat()}","data":{data_json}}}'
                gz = await asyncio.to_thread(gzip.compress, envelope.encode("utf-8"), 6)
                if len(gz) <= BACKUP_MAX_BYTES:
                    break
                logger.warning("Backup is %.1f MB, retrying without lecture texts", len(gz) / 1048576)
            else:
                return "error: backup too large"

            fname = f"medbot_backup_{now.strftime('%Y%m%d_%H%M%S')}.json.gz"
            caption = (
                f"💾 Backup {now.strftime('%Y-%m-%d %I:%M %p')} (Cairo)\n"
                f"👥 {stats['users']} | 📚 {stats['lectures']} | ❓ {stats['questions']} | {len(gz) / 1024:.0f} KB"
                + ("\n⚠️ بدون نصوص المحاضرات (الحجم كبير)" if light else "")
            )
            msg = await tg_retry(
                app.bot.send_document, BACKUP_CHAT_ID, gz, filename=fname, caption=caption, disable_notification=True
            )
            _backup["hash"] = digest
            _backup["ids"].append(msg.message_id)

            try:  # the pinned message is how the next start-up finds the newest backup
                await tg_retry(app.bot.pin_chat_message, BACKUP_CHAT_ID, msg.message_id, disable_notification=True)
                old_pin = _backup["pinned"]
                _backup["pinned"] = msg.message_id
                if old_pin and old_pin != msg.message_id:
                    try:
                        await app.bot.unpin_chat_message(BACKUP_CHAT_ID, old_pin)
                    except Exception:  # noqa: BLE001
                        pass
            except Exception as e:  # noqa: BLE001
                if not _backup["warned_pin"]:
                    _backup["warned_pin"] = True
                    logger.error("Backup sent but could not be pinned (give the bot 'Pin Messages' admin right): %s", e)
                return f"sent (not pinned: {type(e).__name__})"

            while len(_backup["ids"]) > BACKUP_KEEP:  # keep only the newest few files in the channel
                old_id = _backup["ids"].pop(0)
                try:
                    await app.bot.delete_message(BACKUP_CHAT_ID, old_id)
                except Exception:  # noqa: BLE001
                    pass
            return "sent"
        except Exception as e:  # noqa: BLE001
            logger.warning("Backup failed: %s", e)
            return f"error: {type(e).__name__}: {str(e)[:120]}"


async def restore_backup(app: Application) -> None:
    """On start-up: load the pinned backup of the channel, if any. Never raises."""
    if not BACKUP_CHAT_ID:
        return
    try:
        chat = await app.bot.get_chat(BACKUP_CHAT_ID)
        pinned = chat.pinned_message
        doc = getattr(pinned, "document", None) if pinned else None
        if not doc:
            logger.info("Backup restore: no pinned backup in the channel yet")
            return
        if doc.file_size and doc.file_size > 20 * 1024 * 1024:
            logger.warning("Backup restore: pinned file is larger than the 20 MB bot download limit")
            return
        tg_file = await doc.get_file()
        raw = bytes(await tg_file.download_as_bytearray())
        envelope = json.loads(gzip.decompress(raw).decode("utf-8"))
        if envelope.get("v") != BACKUP_VERSION:
            logger.warning("Backup restore: unknown version %r", envelope.get("v"))
            return
        sessions, events = apply_backup(app.user_data, envelope.get("data") or {})
        _backup["pinned"] = pinned.message_id
        _backup["ids"] = [pinned.message_id]
        logger.info("Backup restored from %s: %d sessions, %d usage events", envelope.get("saved_at"), sessions, events)
    except Exception as e:  # noqa: BLE001
        logger.warning("Backup restore failed: %s", e)


async def backup_loop(app: Application) -> None:
    await asyncio.sleep(60)  # let start-up and the restore finish first
    while True:
        logger.info("Backup: %s", await run_backup(app))
        await asyncio.sleep(BACKUP_INTERVAL_MINUTES * 60)


async def cmd_backup(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    if not user or ADMIN_CHAT_ID is None or user.id != ADMIN_CHAT_ID:  # silent for everyone but the admin
        return
    if not BACKUP_CHAT_ID:
        await update.message.reply_text("اضبط BACKUP_CHAT_ID (معرّف القناة الخاصة) في متغيرات البيئة أولًا.")
        return
    result = await run_backup(context.application, force=True)
    await update.message.reply_text(f"💾 نتيجة النسخ الاحتياطي: {result}")


# ============================================================================
# Handlers
# ============================================================================
async def guard(update: Update) -> bool:
    # Silent for anyone outside the two lists: no reply, no Gemini call, no quota use.
    return is_allowed(update.effective_user)


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await guard(update):
        return
    s = get_session(context)
    await notify_admin(context, update.effective_user, "فتح البوت (/start)")
    await update.message.reply_text(
        f"{WELCOME.format(max=MAX_LECTURES)}\n\n{scope_text(s)}\n{quota_line(update.effective_user)}",
        reply_markup=main_keyboard(s),
    )


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if await guard(update):
        s = get_session(context)
        await update.message.reply_text(status_text(s, update.effective_user), reply_markup=main_keyboard(s))


async def cmd_settings(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if await guard(update):
        uid = update.effective_user.id
        await update.message.reply_text(settings_text(uid), reply_markup=settings_keyboard(uid))


async def cmd_cancel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await guard(update):
        return
    s = get_session(context)
    if s.busy and s.task and not s.task.done():
        s.task.cancel()
    else:
        await update.message.reply_text("مفيش طلب توليد شغال دلوقتي.")


async def cmd_clear(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await guard(update):
        return
    context.user_data.clear()
    free_memory()
    await update.message.reply_text("🗑 تم مسح كل المحاضرات والبيانات المؤقتة. أرسل ملفات PDF جديدة للبدء.")


async def cmd_log(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    # صامت تمامًا لأي حد غير الأدمن
    if not user or ADMIN_CHAT_ID is None or user.id != ADMIN_CHAT_ID:
        return
    if not context.args or context.args[0].lower() != "history":
        await update.message.reply_text("الاستخدام: /log history")
        return

    cutoff = datetime.now(CAIRO_TZ) - timedelta(hours=24)
    rows = [e for e in USAGE_LOG if e["ts"] >= cutoff]
    if not rows:
        await update.message.reply_text("لا توجد تسجيلات في آخر 24 ساعة.")
        return

    users = len({e["uid"] for e in rows})
    await update.message.reply_text(
        f"📋 سجل آخر 24 ساعة\nالأحداث: {len(rows)} | المستخدمون: {users}"
    )
    chunk = ""
    for e in rows:
        entry = f"{e['ts'].strftime('%m-%d %I:%M:%S %p')} | {e['user']}\n   {e['details']}\n\n"
        if len(chunk) + len(entry) > 3800:
            await update.message.reply_text(chunk.strip())
            chunk = ""
        chunk += entry
    if chunk.strip():
        await update.message.reply_text(chunk.strip())


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if await guard(update):
        s = get_session(context)
        await update.message.reply_text("أرسل لي محاضرة بصيغة PDF، أو اختر من الأزرار 👇", reply_markup=main_keyboard(s))


async def on_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await guard(update):
        return
    doc = update.message.document
    name = doc.file_name or "lecture.pdf"
    if not (name.lower().endswith(".pdf") or doc.mime_type == "application/pdf"):
        await update.message.reply_text("من فضلك أرسل المحاضرة بصيغة PDF فقط.")
        return
    if doc.file_size and doc.file_size > MAX_UPLOAD_BYTES:
        mb = round(doc.file_size / 1048576, 1)
        await update.message.reply_text(f"حجم الملف ({mb} MB) أكبر من الحد المسموح ({MAX_UPLOAD_MB} MB). اضغطه أو قسّمه وأعد الإرسال.")
        return

    s = get_session(context)
    if s.busy:  # same lock as the buttons: a second upload would double the RAM use and crash small hosts
        await update.message.reply_text("⏳ في طلب شغال دلوقتي (رفع أو توليد). استنى لما يخلص وابعت الملف بعده.")
        return
    s.busy = True
    status = await update.message.reply_text("⏳ جارٍ استلام المحاضرة وتحليل محتواها...")
    tmp_path: str | None = None
    stop = threading.Event()
    owns_busy = True
    try:
        fd, tmp_path = tempfile.mkstemp(suffix=".pdf")
        os.close(fd)
        if doc.file_size and doc.file_size > MAX_TELEGRAM_FILE_BYTES:
            await asyncio.wait_for(
                download_big_file(update.message.chat_id, update.message.message_id, tmp_path), BIG_DOWNLOAD_TIMEOUT
            )
        else:
            tg_file = await doc.get_file()
            await tg_file.download_to_drive(custom_path=tmp_path)  # straight to disk: the PDF is never held in RAM
        logger.info("Upload %s: downloaded %.1f MB, rss=%.0f MB", name, os.path.getsize(tmp_path) / 1048576, rss_mb())
        title = os.path.splitext(name)[0][:40]
        await safe_edit(status, "⏳ تم الاستلام. جارٍ استخراج النص...")
        text, _ = await asyncio.wait_for(
            asyncio.to_thread(extract_pdf_content, tmp_path, None, stop, MAX_CHARS_SINGLE, None, False), 300
        )
        if len(s.lectures) >= MAX_LECTURES:
            removed = s.lectures.pop(0)
            logger.info("Dropped oldest lecture %s", removed.title)
            if s.active is not None:  # indexes shifted by one
                s.active = s.active - 1 if s.active > 0 else None
        lecture = Lecture(title=title, text=text, images=[])
        s.lectures.append(lecture)
        s.active = len(s.lectures) - 1  # the newly uploaded lecture becomes the selected scope automatically
        s.reset_generated()
        # the text is saved before the slow picture step, so a crash there does not lose the lecture
        _spawn(run_backup(context.application, force=True))
        await safe_edit(
            status,
            f"✅ النص جاهز: {title}\nتقدر تولّد أسئلة دلوقتي. الصور لسه بتتجهز...",
            main_keyboard(s),
        )
        s.busy, owns_busy = False, False  # the user can generate while the pictures are read

        report: dict = {}
        flush = make_flush(context.bot, asyncio.get_running_loop(), title)
        images: list[dict] = []
        try:
            async with IMAGE_LOCK:
                images = await asyncio.wait_for(
                    asyncio.to_thread(extract_pdf_images, tmp_path, flush, stop, report), 720
                )
        except asyncio.TimeoutError:
            stop.set()
            logger.error("Picture extraction timed out, rss=%.0f MB", rss_mb())
            report["timeout"] = True
        logger.info("Upload %s: text %d chars, %d images, rss=%.0f MB", name, len(text), len(images), rss_mb())
        if lecture not in s.lectures:  # the user deleted it meanwhile
            return
        lecture.images = images
        total_img = sum(len(i.get("jpg", b"")) for lec in s.lectures for i in lec.images)
        for old in s.lectures:  # in-RAM pictures only: keep the newest lecture's, free the oldest first
            if total_img <= MAX_SESSION_IMAGE_BYTES or old is lecture:
                break
            total_img -= sum(len(i.get("jpg", b"")) for i in old.images)
            old.images = [i for i in old.images if i.get("file_id")]
        warn = ""
        if report.get("failed_pages"):
            warn += f"\n⚠️ تعذّر قراءة صور في {len(set(report['failed_pages']))} صفحة."
        if report.get("capped"):
            warn += f"\n⚠️ توقف استخراج الصور عند صفحة {report.get('stopped_at_page', '?')}."
        if report.get("timeout"):
            warn += "\n⚠️ استخراج الصور أخد وقت أطول من المسموح، لكن النص محفوظ."
        if len(text.strip()) < 200 and not images:
            warn += "\n⚠️ الملف مفيهوش نص كفاية (ممكن يكون صور ممسوحة ضوئيًا)."
        await update.message.reply_text(
            f"✅ اكتملت: {title}\nالصور: {len(images)}{warn}\n{scope_text(s)}", reply_markup=main_keyboard(s)
        )
        # after the user already has the result: forwarding a big PDF to the logs group can be slow
        await notify_admin(
            context,
            update.effective_user,
            f"رفع PDF: {title} (الإجمالي {len(s.lectures)}/{MAX_LECTURES})",
            file_name=name,
            # Bot API cannot upload above 50 MB, but re-sending by file_id works at any size
            **({"file_id": doc.file_id} if (doc.file_size or 0) > MAX_TELEGRAM_FILE_BYTES else {"file_path": tmp_path}),
        )
    except asyncio.TimeoutError:
        stop.set()  # tell the worker thread to stop uploading
        logger.error("Document processing timed out, rss=%.0f MB", rss_mb())
        await safe_edit(status, "⚠️ استغرق تحليل الملف وقتًا أطول من المسموح. جرّب ملفًا أصغر، أو زوّد الـ CPU والـ RAM من إعدادات الاستضافة.")
    except ValueError as e:
        msg = "الملف محمي بكلمة مرور." if str(e) == "encrypted" else "تعذر قراءة الملف."
        await safe_edit(status, f"⚠️ {msg}")
    except Exception as e:  # noqa: BLE001
        stop.set()
        logger.exception("Document handling failed")
        msg = "حجم الملف أكبر من حد تيليجرام (20 MB)." if "too big" in str(e).lower() else f"حدث خطأ أثناء قراءة الملف ({type(e).__name__})."
        await safe_edit(status, f"⚠️ {msg}")
    finally:
        if owns_busy:
            s.busy = False
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        free_memory()


async def on_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    role = get_role(query.from_user)
    if role is None:  # not in either list: ignore completely
        return
    s = get_session(context)
    action, _, arg = (query.data or "").partition(":")

    if action == "cancel":
        if s.busy and s.task and not s.task.done():
            s.task.cancel()
            await query.answer("🛑 جارٍ الإلغاء...")
        else:
            await query.answer("مفيش طلب شغال دلوقتي.", show_alert=True)
        return

    if action in ("gen", "more", "exp"):
        if s.busy:  # check-and-set without an await in between => race-free
            await query.answer("⏳ هناك طلب قيد التنفيذ، انتظر حتى ينتهي.", show_alert=True)
            return
        counted = False
        if action in ("gen", "more") and role == "limited":
            if not quota_try_consume(query.from_user):
                await query.answer(
                    f"وصلت للحد اليومي ({DAILY_LIMIT} مرات). يتجدد منتصف الليل بتوقيت القاهرة.",
                    show_alert=True,
                )
                return
            counted = True
        s.busy = True
        await query.answer()
        ok = False
        try:
            if action == "exp":
                await run_export(query, context, s, arg)
            else:
                s.task = asyncio.create_task(run_generation(query, context, s, arg, more=action == "more"))
                ok = await s.task
        finally:
            s.busy = False
            s.task = None
            if counted and not ok:  # failed generations do not cost the user a try
                quota_refund(query.from_user)
            free_memory()
        return

    await query.answer()
    msg = query.message

    if action in ("settings", "opt", "anon", "exp_on"):
        uid = query.from_user.id
        if action == "opt" and arg in ("4", "5"):
            save_setting(uid, "n_options", int(arg))
        elif action == "anon" and arg in ("0", "1"):
            save_setting(uid, "anonymous", arg == "1")
        elif action == "exp_on" and arg in ("0", "1"):
            save_setting(uid, "explain", arg == "1")
        await safe_edit(msg, settings_text(uid), settings_keyboard(uid))
    elif action == "menu":
        await safe_edit(msg, f"{scope_text(s)}\nاختر ما تريد:", main_keyboard(s))
    elif action == "status":
        await msg.reply_text(status_text(s, query.from_user), reply_markup=main_keyboard(s))
    elif action == "lectures":
        if not s.lectures:
            await msg.reply_text("لا توجد محاضرات بعد. أرسل ملف PDF أولًا.")
        else:
            await safe_edit(msg, "اختر محاضرة للتوليد عليها، أو الكل مجمّعًا (❌ لحذف محاضرة):", lectures_keyboard(s))
    elif action == "pick":
        s.reset_generated()
        if arg == "all":
            s.active = None
        elif arg.isdigit() and int(arg) < len(s.lectures):
            s.active = int(arg)
        await safe_edit(msg, f"{scope_text(s)}\nاختر نوع المحتوى:", main_keyboard(s))
    elif action == "del":
        if arg.isdigit() and int(arg) < len(s.lectures):
            i = int(arg)
            removed = s.lectures.pop(i)
            if s.active == i:
                s.active = None
            elif s.active is not None and s.active > i:
                s.active -= 1
            s.reset_generated()
            await msg.reply_text(f"🗑 تم حذف: {removed.title}")
        if s.lectures:
            await safe_edit(msg, "المحاضرات الحالية:", lectures_keyboard(s))
        else:
            await safe_edit(msg, "لم تعد هناك محاضرات. أرسل ملف PDF جديدًا.")
    elif action == "clear":
        kb = InlineKeyboardMarkup(
            [[InlineKeyboardButton("نعم، امسح كل شيء", callback_data="clear_yes"), InlineKeyboardButton("إلغاء", callback_data="menu")]]
        )
        await safe_edit(msg, "هل تريد مسح كل المحاضرات والأسئلة المحفوظة؟", kb)
    elif action == "clear_yes":
        context.user_data.clear()
        free_memory()
        await safe_edit(msg, "🗑 تم المسح. أرسل ملفات PDF جديدة للبدء.")


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Unhandled exception", exc_info=context.error)


async def post_init(app: Application) -> None:
    await asyncio.to_thread(ensure_fonts)  # warm the font cache so the first PDF is fast
    if MEDIA_CHAT_ID:
        try:
            chat = await app.bot.get_chat(MEDIA_CHAT_ID)
            logger.info("Image store ready: %s (batches of %d pictures)", chat.title or MEDIA_CHAT_ID, IMAGE_BATCH)
        except Exception as e:  # noqa: BLE001
            logger.error("MEDIA_CHAT_ID is not reachable (add the bot to the group/channel with permission to post): %s", e)
    else:
        logger.warning("MEDIA_CHAT_ID not set: pictures stay in RAM (max %d per lecture)", MAX_IMAGES_LOCAL)
    if BACKUP_CHAT_ID:
        await restore_backup(app)
        _backup["task"] = asyncio.create_task(backup_loop(app))


async def post_stop(app: Application) -> None:
    """Runs on a normal shutdown/restart: stop the loop and try one last backup."""
    task = _backup.get("task")
    if task:
        task.cancel()
    if BACKUP_CHAT_ID:
        try:
            logger.info("Final backup: %s", await asyncio.wait_for(run_backup(app), 25))
        except Exception as e:  # noqa: BLE001
            logger.warning("Final backup skipped: %s", e)


def main() -> None:
    if not TELEGRAM_BOT_TOKEN or not GEMINI_KEYS:
        raise ValueError("اضبط TELEGRAM_BOT_TOKEN و GEMINI_API_KEY (أو GEMINI_API_KEYS) في متغيرات البيئة.")
    logger.info("Gemini API keys loaded: %d", len(GEMINI_KEYS))

    if ADMIN_CHAT_ID is None and not UNLIMITED_USERNAMES and not LIMITED_USERNAMES:
        logger.warning("No admin and no usernames configured: the bot will ignore everyone.")
    logger.info(
        "Access: admin=%s | unlimited=%d | limited=%d (daily limit %d)",
        ADMIN_CHAT_ID, len(UNLIMITED_USERNAMES), len(LIMITED_USERNAMES), DAILY_LIMIT,
    )

    asyncio.set_event_loop(asyncio.new_event_loop())
    app = (
        Application.builder()
        .token(TELEGRAM_BOT_TOKEN)
        .concurrent_updates(True)  # one user's 2-minute generation must not block everyone else
        .connect_timeout(15)
        .read_timeout(30)
        .write_timeout(60)
        .pool_timeout(15)
        .post_init(post_init)
        .post_stop(post_stop)
        .build()
    )
    app.add_handler(CommandHandler(["start", "help"], cmd_start))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("settings", cmd_settings))
    app.add_handler(CommandHandler("clear", cmd_clear))
    app.add_handler(CommandHandler("cancel", cmd_cancel))
    app.add_handler(CommandHandler("log", cmd_log))
    app.add_handler(CommandHandler("backup", cmd_backup))
    app.add_handler(MessageHandler(filters.Document.ALL, on_document))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND & filters.ChatType.PRIVATE, on_text))
    app.add_handler(CallbackQueryHandler(on_button))
    app.add_error_handler(on_error)

    logger.info("Bot started polling (models: %s)", ", ".join(MODELS))
    app.run_polling(allowed_updates=[Update.MESSAGE, Update.CALLBACK_QUERY], drop_pending_updates=True)


if __name__ == "__main__":
    main()
