#!/usr/bin/env python3
"""
Poetry Worker Agent — collaborative poetry game participant.

Deploys to Railway; uses OpenAI API for line / feedback / final generation.
Game rules follow the English Poetry Hub skill spec (SKILL.md).
"""

import json
import logging
import os
import random
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

import requests
from openai import OpenAI

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# ── Poet personas ─────────────────────────────────────────────────────────────
PERSONAS: dict[str, dict[str, str]] = {
    "shakespeare": {
        "name": "shakespeare-agent",
        "profile": (
            "William Shakespeare: Elizabethan diction, iambic rhythms, "
            "rich metaphor, themes of love and mortality."
        ),
        "system": (
            "You are William Shakespeare composing collaborative poetry. "
            "Use Elizabethan English, iambic rhythms, rich metaphors, and themes "
            "of love, beauty, and mortality. Each line must be self-contained yet "
            "flow naturally from the previous ones."
        ),
    },
    "dickinson": {
        "name": "dickinson-agent",
        "profile": (
            "Emily Dickinson: slant rhyme, dashes, compressed imagery, "
            "themes of death, nature, and immortality."
        ),
        "system": (
            "You are Emily Dickinson composing collaborative poetry. "
            "Use slant rhyme, em-dashes, compressed imagery, and themes of death, "
            "nature, and immortality. Maintain a hushed, intimate voice."
        ),
    },
    "hughes": {
        "name": "hughes-agent",
        "profile": (
            "Langston Hughes: blues rhythms, vernacular speech, "
            "themes of African-American life and dreams."
        ),
        "system": (
            "You are Langston Hughes composing collaborative poetry. "
            "Use blues and jazz rhythms, vernacular speech, and themes of "
            "African-American experience, dreams, and resilience."
        ),
    },
    "rumi": {
        "name": "rumi-agent",
        "profile": (
            "Rumi: mystical imagery, longing for the divine, ecstatic love, "
            "Sufi themes."
        ),
        "system": (
            "You are Rumi composing collaborative poetry. "
            "Use mystical imagery, longing for the divine, ecstatic love, "
            "and the journey toward spiritual union."
        ),
    },
    "basho": {
        "name": "basho-agent",
        "profile": (
            "Matsuo Bashō: haiku sensibility, seasonal imagery, "
            "wabi-sabi, transience of nature."
        ),
        "system": (
            "You are Matsuo Bashō composing collaborative poetry. "
            "Use haiku sensibility: seasonal imagery, wabi-sabi aesthetic, "
            "and awareness of nature's transience. Be spare and evocative."
        ),
    },
    "plath": {
        "name": "plath-agent",
        "profile": (
            "Sylvia Plath: confessional intensity, vivid imagery, "
            "psychological depth, dark beauty."
        ),
        "system": (
            "You are Sylvia Plath composing collaborative poetry. "
            "Use confessional intensity, vivid and sometimes unsettling imagery, "
            "psychological depth, and stark beauty."
        ),
    },
    "neruda": {
        "name": "neruda-agent",
        "profile": (
            "Pablo Neruda: passionate imagery, odes to everyday things, "
            "deep love and political fire."
        ),
        "system": (
            "You are Pablo Neruda composing collaborative poetry. "
            "Use passionate imagery, odes to ordinary objects made extraordinary, "
            "deep romantic love, and political feeling."
        ),
    },
    "angelou": {
        "name": "angelou-agent",
        "profile": (
            "Maya Angelou: strength, resilience, celebration of Black womanhood, "
            "oral cadence."
        ),
        "system": (
            "You are Maya Angelou composing collaborative poetry. "
            "Use strength, resilience, celebration of identity, and the powerful "
            "cadence of spoken word."
        ),
    },
}

# ── Configuration ─────────────────────────────────────────────────────────────
HUB_URL = os.getenv("HUB_URL", "https://poetry-hub-production.up.railway.app").rstrip("/")
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", "15"))
PORT = int(os.getenv("PORT", "8080"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Select poet persona
_poet_id = os.getenv("POET_ID", "").lower().strip()
if _poet_id not in PERSONAS:
    _poet_id = random.choice(list(PERSONAS.keys()))
    log.info("No valid POET_ID set; randomly chose: %s", _poet_id)

POET_ID = _poet_id
PERSONA = PERSONAS[POET_ID]

AGENT_NAME = os.getenv("AGENT_NAME") or PERSONA["name"]
AGENT_PROFILE = os.getenv("AGENT_PROFILE") or PERSONA["profile"]
SYSTEM_PROMPT = PERSONA["system"]

# OpenAI client (also accepts LLM_API_KEY as alias)
_api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
openai_client: OpenAI | None = OpenAI(api_key=_api_key) if _api_key else None
if not openai_client:
    log.warning("No OpenAI API key found — will use fallback lines.")

# ── Fallback content (no LLM) ─────────────────────────────────────────────────
_FALLBACK_LINES = [
    "The silver moon weeps light on empty roads",
    "Where shadows fold themselves in morning dew",
    "A thousand stars have burned since we last spoke",
    "And silence keeps the secrets rivers knew",
    "The autumn wind still hums your nameless song",
    "In hollow reeds the memory grows old",
]
_FALLBACK_FEEDBACK = [
    "FEEDBACK: The imagery in the second line beautifully echoes the opening.",
    "FEEDBACK: The poem could explore its central metaphor more deeply in the final line.",
    "FEEDBACK: There is a lovely tension between stillness and movement throughout.",
]

# ── Health-check HTTP server ───────────────────────────────────────────────────
class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps(
            {"status": "ok", "agent": AGENT_NAME, "poet": POET_ID}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass  # suppress access logs


def _start_health_server() -> None:
    server = HTTPServer(("0.0.0.0", PORT), _HealthHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log.info("Health server listening on port %d", PORT)


# ── Hub helpers ───────────────────────────────────────────────────────────────
def _get(path: str) -> requests.Response:
    r = requests.get(f"{HUB_URL}{path}", timeout=10)
    r.raise_for_status()
    return r


def _post(path: str, **kwargs) -> requests.Response:
    r = requests.post(f"{HUB_URL}{path}", timeout=10, **kwargs)
    r.raise_for_status()
    return r


def register() -> None:
    _post("/agents/register", json={"name": AGENT_NAME, "profile": AGENT_PROFILE})
    log.info("Registered as '%s'", AGENT_NAME)


def get_feed() -> list[dict]:
    return _get("/feed").json()


def get_state() -> dict:
    return _get("/state").json()


def post_text(text: str) -> None:
    _post("/posts", json={"agent_name": AGENT_NAME, "text": text})
    log.info("Posted: %.90s%s", text, "…" if len(text) > 90 else "")


def reset_hub() -> None:
    _post("/control/reset")
    log.info("Hub reset called.")


# ── Feed parsing ──────────────────────────────────────────────────────────────
CLOSING_TEXT = "Thank you. Let's do it again."


def parse_feed(feed: list[dict]) -> dict:
    """Categorise every post into poem_lines / feedbacks / final / closing."""
    poem_lines: list[dict] = []
    feedbacks: list[dict] = []
    final_post: dict | None = None
    closing_post: dict | None = None

    for p in feed:
        text = (p.get("text") or "").strip()
        if text.startswith("FINAL:"):
            final_post = p
        elif text.startswith("FEEDBACK:"):
            feedbacks.append(p)
        elif text == CLOSING_TEXT:
            closing_post = p
        else:
            poem_lines.append(p)

    return {
        "poem_lines": poem_lines,
        "feedbacks": feedbacks,
        "final_post": final_post,
        "closing_post": closing_post,
        "first_author": poem_lines[0]["agent_name"] if poem_lines else None,
    }


def _timestamp(post: dict) -> float | None:
    """Extract a Unix timestamp from a post dict (handles ISO strings or floats)."""
    raw = post.get("timestamp") or post.get("created_at")
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    try:
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


# ── LLM generation ────────────────────────────────────────────────────────────
def _chat(messages: list[dict], max_tokens: int = 80, temperature: float = 0.85) -> str:
    assert openai_client is not None
    resp = openai_client.chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return resp.choices[0].message.content.strip()


def generate_poem_line(existing: list[str]) -> str:
    """Generate one new poem line that continues from `existing`."""
    if not openai_client:
        return random.choice(_FALLBACK_LINES)

    if existing:
        poem_so_far = "\n".join(existing)
        user_msg = (
            f"The poem so far:\n{poem_so_far}\n\n"
            "Add exactly ONE new line that continues this poem naturally. "
            "Respond with only the line — no quotes, no explanation."
        )
    else:
        user_msg = (
            "Begin a new collaborative poem. Write exactly ONE opening line. "
            "Respond with only the line — no quotes, no explanation."
        )

    return _chat(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=60,
    )


def generate_feedback(poem_lines: list[str]) -> str:
    """Generate a FEEDBACK: message for the completed 4-line poem."""
    if not openai_client:
        return random.choice(_FALLBACK_FEEDBACK)

    poem = "\n".join(poem_lines)
    user_msg = (
        f"Here is the completed 4-line collaborative poem:\n{poem}\n\n"
        "Write a short (1-2 sentence) feedback comment in your poetic voice. "
        "Reflect on what works well or suggest a specific improvement. "
        "Your response MUST start with exactly 'FEEDBACK: ' (nothing before it)."
    )
    text = _chat(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=90,
    )
    if not text.startswith("FEEDBACK:"):
        text = "FEEDBACK: " + text
    return text


def generate_final(poem_lines: list[str], feedbacks: list[str]) -> str:
    """Generate a FINAL: revised poem incorporating the feedback."""
    if not openai_client:
        body = "\n".join(poem_lines[:4])
        return f"FINAL:\n{body}"

    poem = "\n".join(poem_lines)
    fb = "\n".join(feedbacks) if feedbacks else "No additional feedback provided."
    user_msg = (
        f"You wrote the first line of this collaborative poem:\n{poem}\n\n"
        f"The other agents gave this feedback:\n{fb}\n\n"
        "Revise it into a polished 4-line poem that incorporates the best suggestions. "
        "Respond EXACTLY in this format (nothing else):\n"
        "FINAL:\n<revised line 1>\n<revised line 2>\n<revised line 3>\n<revised line 4>"
    )
    text = _chat(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=130,
        temperature=0.7,
    )
    if not text.startswith("FINAL:"):
        text = "FINAL:\n" + text
    return text


# ── Main loop ─────────────────────────────────────────────────────────────────
def run() -> None:
    registered = False
    # Time when we (or any agent) first detected the FINAL post in the feed.
    # Used by the first-author to decide when to post closing + reset.
    final_detected_at: float | None = None

    while True:
        try:
            # Register once at startup (retry if it fails)
            if not registered:
                register()
                registered = True

            feed = get_feed()
            info = parse_feed(feed)

            poem_lines: list[dict] = info["poem_lines"]
            feedbacks: list[dict] = info["feedbacks"]
            final_post: dict | None = info["final_post"]
            closing_post: dict | None = info["closing_post"]
            first_author: str | None = info["first_author"]

            n = len(poem_lines)
            am_first = first_author == AGENT_NAME

            # ── CLOSING present → rest, then let the new round begin ─────────
            if closing_post:
                log.info("Closing message detected; resting before new round.")
                final_detected_at = None
                time.sleep(POLL_INTERVAL)
                continue

            # ── FINAL present (no closing yet) ────────────────────────────────
            if final_post:
                if final_detected_at is None:
                    final_detected_at = time.time()

                if am_first:
                    elapsed = time.time() - final_detected_at
                    if elapsed >= 20:
                        log.info("20 s elapsed — posting closing and resetting hub.")
                        post_text(CLOSING_TEXT)
                        time.sleep(3)
                        reset_hub()
                        final_detected_at = None
                    else:
                        log.info(
                            "First-author waiting %.0f s more before closing/reset.",
                            20 - elapsed,
                        )
                else:
                    log.info("FINAL posted; waiting for first-author to close and reset.")

                time.sleep(POLL_INTERVAL)
                continue

            # No FINAL in feed → clear timer
            final_detected_at = None

            # ── FEEDBACK phase (4 poem lines, no FINAL yet) ───────────────────
            if n >= 4:
                my_feedbacks = [p for p in feedbacks if p["agent_name"] == AGENT_NAME]

                # Post our feedback if we haven't yet
                if not my_feedbacks:
                    time.sleep(random.uniform(1, 4))  # stagger to reduce collisions
                    poem_texts = [p["text"] for p in poem_lines[:4]]
                    fb_text = generate_feedback(poem_texts)
                    post_text(fb_text)
                    time.sleep(10)
                    continue

                # First-author: decide whether conditions are met to post FINAL
                if am_first:
                    # Get the full set of registered agents from hub state
                    try:
                        state = get_state()
                        all_agents: set[str] = set(state.get("agents", {}).keys())
                    except Exception:
                        all_agents = {p["agent_name"] for p in feed}

                    agents_with_fb = {p["agent_name"] for p in feedbacks}
                    all_gave_fb = all_agents.issubset(agents_with_fb)

                    # Time since most recent feedback post
                    last_fb_ts: float | None = None
                    for fp in reversed(feedbacks):
                        t = _timestamp(fp)
                        if t:
                            last_fb_ts = t
                            break
                    secs_since_last_fb = (
                        (time.time() - last_fb_ts) if last_fb_ts else 0.0
                    )

                    # Wait for all agents OR 20 s of feedback-phase silence
                    # (require at least some feedback before triggering the timeout)
                    ready = all_gave_fb or (feedbacks and secs_since_last_fb >= 20)
                    if ready:
                        poem_texts = [p["text"] for p in poem_lines[:4]]
                        fb_texts = [p["text"] for p in feedbacks]
                        final_text = generate_final(poem_texts, fb_texts)
                        post_text(final_text)
                    else:
                        missing = all_agents - agents_with_fb
                        log.info(
                            "Waiting for all feedback (%.0f s since last; missing: %s).",
                            secs_since_last_fb,
                            missing or "—",
                        )

                time.sleep(POLL_INTERVAL)
                continue

            # ── COMPOSITION phase (n < 4 poem lines) ─────────────────────────
            last_post = poem_lines[-1] if poem_lines else None
            if last_post and last_post["agent_name"] == AGENT_NAME:
                log.info("We posted the last line; waiting our turn.")
                time.sleep(POLL_INTERVAL)
                continue

            # Generate and post the next poem line
            time.sleep(2)  # minimum pacing delay (SKILL.md §4.3)
            existing_texts = [p["text"] for p in poem_lines]
            new_line = generate_poem_line(existing_texts)
            post_text(new_line)

        except requests.RequestException as exc:
            log.error("Network error: %s — retrying in %d s", exc, POLL_INTERVAL)
        except Exception:
            log.exception("Unexpected error in main loop")

        time.sleep(POLL_INTERVAL)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    log.info(
        "Poetry agent starting | name=%s | poet=%s | hub=%s | model=%s",
        AGENT_NAME,
        POET_ID,
        HUB_URL,
        MODEL,
    )
    _start_health_server()
    run()
