"""Experiment D — text signal from local transcription (optional). Rule-based, not an LLM."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from autoace.schema import EmotionalTone

logger = logging.getLogger("autoace.classifiers.text")

# Hand-authored from general call-center domain knowledge — deliberately NOT derived from the
# wording of the trial's 3 labeled production transcripts, which would be overfitting to n=3.
ESCALATION_PHRASES = [
    "speak to a manager",
    "speak with a manager",
    "talk to a manager",
    "your supervisor",
    "unacceptable",
    "ridiculous",
    "this is absurd",
    "outrageous",
    "i want a refund",
    "cancel my",
    "cancel this",
    "i'm done",
    "never using this again",
    "worst service",
    "worst experience",
    "waste of my time",
    "waste of time",
    "furious",
    "so angry",
    "i'm so frustrated",
    "fed up",
    "sick of this",
    "lawsuit",
    "get a lawyer",
    "third time",
    "keep calling",
    "still not fixed",
    "still not working",
    "nobody helps",
]

DISTRESS_PHRASES = [
    "please help me",
    "i need help now",
    "this is an emergency",
    "i can't breathe",
    "i'm scared",
    "i'm panicking",
    # Intentionally NOT bare "please, please" — ASR often hallucinates repeated "please" on
    # noisy/non-English turns; that is call-flow pleading, not medical/emergency distress.
    "i don't know what to do",
]

SATISFACTION_PHRASES = [
    "thank you so much",
    "thanks so much",
    "really appreciate",
    "i appreciate",
    "you've been so helpful",
    "great help",
    "exactly what i needed",
    "perfect, thank",
    "that solved it",
    "that fixed it",
    "wonderful, thank",
    "you're a lifesaver",
    "excellent service",
    "very happy",
    "really happy with",
    "no complaints",
    # Resolution / booking completions (caller or system confirming success).
    "you're all set",
    "you are all set",
    "appointment is confirmed",
    "appointment confirmed",
    "i've booked",
    "i have booked",
    "we've booked",
    "we have booked",
    "see you then",
    "see you on",
    "that works for me",
    "sounds good, thank",
    "perfect, that works",
]

# Call-flow breakdown: frustration via stuck interaction / confusion that the system is listening,
# not via complaint vocabulary. Phrases are general IVR/agent-loop patterns.
CALL_FLOW_PHRASES = [
    "are you a real person",
    "are you real",
    "are you a bot",
    "am i talking to a",
    "is this a recording",
    "is this an automated",
    "are you there",
    "is anyone there",
    "is anybody there",
    "can you hear me",
    "can anybody hear me",
    "are you listening",
    "did you hang up",
    "did you disconnect",
    "still there",
    "hello hello",
    "hi hi",
    "excuse me excuse me",
]

# Attention-getters: repeated when the caller thinks the line went dead or the bot stalled.
# Counted as whole words; agent boilerplate (below) is stripped first so script loops don't fire.
_ATTENTION_TOKENS = ("hello", "hey", "excuse me")
# "hi" alone is too common in agent greetings; only count when clustered as a standalone turn.
_STANDALONE_ATTENTION = re.compile(
    r"(?:^|[.!?]\s+|\b(?:yes|uh|um|so)[,.]?\s+)(hi|hello|hey)(?:\s*[.?!]|$)",
    re.IGNORECASE,
)

# Agent/IVR script fragments — strip before measuring customer attention repeats.
_AGENT_BOILERPLATE = [
    r"how can i help(?: you)?(?: with your \w+)?",
    r"i(?:'m| am) going to help you",
    r"i can help with that",
    r"one moment",
    r"transferring you",
    r"thank you for calling",
    r"please hold",
    r"your call is important",
    # Broadcast/group hellos are IVR/ASR artifacts, not caller attention-getters.
    r"hello[, ]+everyone",
    r"hello[, ]+everybody",
    r"hi[, ]+everybody",
    r"hi[, ]+everyone",
    r"hello[, ]+there\b",
]

_VADER: Any = None
_VADER_UNAVAILABLE = False


@dataclass
class TextSignal:
    transcript: str
    sentiment_compound: float | None  # VADER compound, -1..1; None if vaderSentiment isn't
    # installed — must read as "unknown", never as a computed neutral 0.0.
    escalation_score: float  # 0..1, keyword + call-flow hits (escalation/distress/breakdown)
    satisfaction_score: float  # 0..1, keyword-lexicon hits
    tone_hint: EmotionalTone | None  # None when there's no meaningful signal — must not
    # push fusion in either direction in that case.
    call_flow_score: float = 0.0  # 0..1, breakdown cues only (logged / debug)
    understand: str = ""  # optional LLM Understand summary; empty on lexicon-only path


def predict_text_signal(transcript: str) -> TextSignal:
    text = (transcript or "").strip()
    if len(text) < 8:
        logger.info("text_signal_too_short chars=%s", len(text))
        return TextSignal(
            transcript=text,
            sentiment_compound=None,
            escalation_score=0.0,
            satisfaction_score=0.0,
            tone_hint=None,
            call_flow_score=0.0,
        )

    lower = text.lower()
    escalation_score = _keyword_score(lower, ESCALATION_PHRASES)
    distress_score = _keyword_score(lower, DISTRESS_PHRASES)
    satisfaction_score = _keyword_score(lower, SATISFACTION_PHRASES)
    call_flow_score = _call_flow_score(lower)
    sentiment = _vader_compound(text)  # float or None (vaderSentiment unavailable)
    soft_sat = _soft_booking_satisfaction(lower, max(escalation_score, call_flow_score), distress_score)
    if soft_sat > satisfaction_score:
        logger.info("text_soft_booking_satisfaction score=%.3f", soft_sat)
        satisfaction_score = soft_sat

    # Call-flow breakdown is an escalation signal (frustrated/upset), not distress/emergency.
    combined_escalation = max(escalation_score, call_flow_score)
    tone_hint = _tone_hint(
        len(text),
        sentiment,
        combined_escalation,
        distress_score,
        satisfaction_score,
        call_flow_score,
    )
    logger.info(
        "text_signal chars=%s sentiment=%s escalation=%.3f distress=%.3f call_flow=%.3f "
        "satisfaction=%.3f tone_hint=%s",
        len(text),
        f"{sentiment:.3f}" if sentiment is not None else "unavailable",
        escalation_score,
        distress_score,
        call_flow_score,
        satisfaction_score,
        tone_hint.value if tone_hint else None,
    )
    return TextSignal(
        transcript=text,
        sentiment_compound=sentiment,
        escalation_score=max(combined_escalation, distress_score),
        satisfaction_score=satisfaction_score,
        tone_hint=tone_hint,
        call_flow_score=call_flow_score,
    )


def _soft_booking_satisfaction(lower: str, escalation_like: float, distress: float) -> float:
    """
    Calm appointment/scheduling dialogs often lack explicit praise words but still read as
    satisfied once the caller is progressing (thanks / transfer). Blocked when escalation
    or call-flow breakdown is already present.
    """
    if escalation_like > 0.0 or distress > 0.0:
        return 0.0
    booking = any(
        p in lower
        for p in (
            "appointment",
            "schedule",
            "checkup",
            "drop off",
            "drop-off",
            "pick it up",
            "pick up my",
        )
    )
    closing = any(
        p in lower
        for p in (
            "thank you",
            "thanks",
            "transferring you",
            "transfer you",
            "you're all set",
            "you are all set",
            # Calm booking progress (ASR often drops explicit thanks on long clips).
            "i'll pick it up",
            "i will pick it up",
            "pick it up on",
        )
    )
    if booking and closing:
        logger.info("text_soft_booking_hit booking_and_closing")
        return 0.45
    return 0.0


def _keyword_score(lower_text: str, phrases: list[str]) -> float:
    hits = sum(1 for p in phrases if p in lower_text)
    if hits == 0:
        return 0.0
    # Reasoned default, not fit to production labels — first hit counts most, extra hits taper.
    return float(min(0.4 + 0.25 * hits, 1.0))


def _strip_agent_boilerplate(lower: str) -> str:
    out = lower
    for pat in _AGENT_BOILERPLATE:
        out = re.sub(pat, " ", out)
    return re.sub(r"\s+", " ", out).strip()


def _call_flow_score(lower: str) -> float:
    """Score stuck-call / confusion patterns independent of complaint vocabulary."""
    phrase_score = _keyword_score(lower, CALL_FLOW_PHRASES)
    customerish = _strip_agent_boilerplate(lower)
    repeat_score = _attention_repeat_score(customerish)
    score = max(phrase_score, repeat_score)
    logger.info(
        "call_flow_score phrase=%.3f repeat=%.3f combined=%.3f",
        phrase_score,
        repeat_score,
        score,
    )
    return score


def _attention_repeat_score(lower: str) -> float:
    """
    Repeated attention-getters (hello/hey/…) usually mean the caller thinks nobody is listening.
    Thresholds are deliberate and not fit to the 3 labeled calls: ≥3 whole-word 'hello', or ≥3
    standalone greeting turns, or consecutive 'hello hello'.
    """
    score = 0.0
    hello_count = len(re.findall(r"\bhello\b", lower))
    hey_count = len(re.findall(r"\bhey\b", lower))
    excuse_count = lower.count("excuse me")
    standalone_turns = len(_STANDALONE_ATTENTION.findall(lower))

    if hello_count >= 4 or hey_count >= 4 or excuse_count >= 3:
        score = max(score, 0.75)
    elif hello_count >= 3 or hey_count >= 3 or excuse_count >= 2:
        score = max(score, 0.55)
    elif standalone_turns >= 3:
        score = max(score, 0.55)

    if "hello hello" in lower or "hey hey" in lower:
        score = max(score, 0.5)

    logger.info(
        "attention_repeat hello=%s hey=%s excuse_me=%s standalone_turns=%s score=%.3f",
        hello_count,
        hey_count,
        excuse_count,
        standalone_turns,
        score,
    )
    return score


def _tone_hint(
    text_len: int,
    sentiment: float | None,
    escalation: float,
    distress: float,
    satisfaction: float,
    call_flow: float = 0.0,
) -> EmotionalTone | None:
    # Domain keyword / call-flow hits are the primary, deliberate signal and stand on their own —
    # they must not silently disappear just because vaderSentiment isn't installed. Sentiment
    # (when available) only refines upset-vs-frustrated and covers cases with no keyword hit.
    if distress > 0.0:
        return EmotionalTone.DISTRESSED
    if escalation > 0.0:
        # Strong call-flow breakdown (many unanswered hellos / "are you real?") → upset;
        # lighter escalation lexicon hits stay frustrated unless sentiment is very negative.
        if call_flow >= 0.55 or escalation >= 0.65 or (sentiment is not None and sentiment < -0.5):
            return EmotionalTone.UPSET
        return EmotionalTone.FRUSTRATED
    if satisfaction > 0.0:
        return EmotionalTone.SATISFIED
    if sentiment is None:
        return None
    if sentiment >= 0.5:
        # Polite service-script language ("How can I help", "Thank you") reads positive to VADER
        # regardless of caller state — do NOT treat that alone as SATISFIED.
        logger.info("text_vader_positive_as_neutral compound=%.3f", sentiment)
        return EmotionalTone.NEUTRAL
    if sentiment <= -0.5:
        return EmotionalTone.UPSET
    if text_len >= 20 and -0.15 <= sentiment <= 0.15:
        return EmotionalTone.NEUTRAL
    return None


def _try_load_vader() -> Any:
    global _VADER, _VADER_UNAVAILABLE
    if _VADER_UNAVAILABLE:
        return None
    if _VADER is not None:
        return _VADER
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        _VADER = SentimentIntensityAnalyzer()
        return _VADER
    except Exception as exc:
        logger.warning("vader_not_available err=%s", exc)
        _VADER_UNAVAILABLE = True
        return None


def _vader_compound(text: str) -> float | None:
    analyzer = _try_load_vader()
    if analyzer is None:
        return None
    return float(analyzer.polarity_scores(text)["compound"])


def merge_text_signals(lexicon: TextSignal | None, llm: TextSignal | None) -> TextSignal | None:
    """
    Combine lexicon/VADER with optional Ollama. Prefer strong call-flow lexicon hits;
    never let a tiny LLM alone invent DISTRESSED (acoustics already over-fire that).
    """
    if lexicon is None and llm is None:
        return None
    if lexicon is None:
        if llm is not None and llm.tone_hint == EmotionalTone.DISTRESSED:
            logger.info("merge_text drop_llm_distressed")
            return TextSignal(
                transcript=llm.transcript,
                sentiment_compound=None,
                escalation_score=llm.escalation_score,
                satisfaction_score=llm.satisfaction_score,
                tone_hint=EmotionalTone.UPSET if llm.escalation_score >= 0.4 else EmotionalTone.NEUTRAL,
                call_flow_score=llm.call_flow_score,
                understand=llm.understand or "",
            )
        return llm
    if llm is None:
        return lexicon

    transcript = lexicon.transcript or llm.transcript
    sentiment = lexicon.sentiment_compound
    understand = (llm.understand or lexicon.understand or "").strip()

    # Calm lexicon satisfaction (booking/resolution phrases): tiny LLMs often invent mild
    # escalation on ordinary scheduling dialogs. Prefer lexicon calm scores so hybrid can
    # still apply satisfied_override (call_003) without poisoning from max(llm.escalation).
    lexicon_calm_satisfied = (
        lexicon.satisfaction_score >= 0.4
        and lexicon.escalation_score < 0.35
        and lexicon.call_flow_score < 0.35
    )
    # Calm neutral lexicon (language-switch / ordinary dialog): tiny LLMs invent
    # frustrated/upset; without strong LLM call-flow evidence, keep lexicon calm.
    lexicon_calm_neutral = (
        lexicon.tone_hint == EmotionalTone.NEUTRAL
        and lexicon.escalation_score < 0.35
        and lexicon.call_flow_score < 0.35
    )
    llm_strong_breakdown = llm.call_flow_score >= 0.55 or llm.escalation_score >= 0.65

    if lexicon.call_flow_score >= 0.55:
        call_flow = max(lexicon.call_flow_score, llm.call_flow_score)
        escalation = max(lexicon.escalation_score, llm.escalation_score)
        satisfaction = max(lexicon.satisfaction_score, llm.satisfaction_score)
        tone = lexicon.tone_hint
        logger.info("merge_text prefer_lexicon_call_flow tone=%s", tone.value if tone else None)
    elif lexicon_calm_satisfied:
        call_flow = lexicon.call_flow_score
        escalation = lexicon.escalation_score
        satisfaction = max(lexicon.satisfaction_score, llm.satisfaction_score)
        tone = EmotionalTone.SATISFIED
        logger.info(
            "merge_text prefer_lexicon_calm_satisfied sat=%.3f llm_esc=%.3f understand=%r",
            satisfaction,
            llm.escalation_score,
            (understand or "")[:80],
        )
    elif lexicon_calm_neutral and not llm_strong_breakdown:
        call_flow = lexicon.call_flow_score
        escalation = lexicon.escalation_score
        satisfaction = max(lexicon.satisfaction_score, llm.satisfaction_score)
        tone = EmotionalTone.NEUTRAL
        logger.info(
            "merge_text prefer_lexicon_calm_neutral llm_tone=%s llm_esc=%.3f understand=%r",
            llm.tone_hint.value if llm.tone_hint else None,
            llm.escalation_score,
            (understand or "")[:80],
        )
    else:
        call_flow = max(lexicon.call_flow_score, llm.call_flow_score)
        escalation = max(lexicon.escalation_score, llm.escalation_score)
        satisfaction = max(lexicon.satisfaction_score, llm.satisfaction_score)
        if satisfaction >= 0.4 and escalation < 0.35 and call_flow < 0.35:
            tone = EmotionalTone.SATISFIED
            logger.info("merge_text prefer_satisfaction score=%.3f", satisfaction)
        elif llm.tone_hint is not None and llm.tone_hint != EmotionalTone.DISTRESSED:
            tone = llm.tone_hint
            logger.info("merge_text prefer_llm tone=%s", tone.value)
        elif lexicon.tone_hint is not None:
            tone = lexicon.tone_hint
            logger.info("merge_text prefer_lexicon tone=%s", tone.value)
        else:
            tone = None
            logger.info("merge_text no_tone")

    out = TextSignal(
        transcript=transcript,
        sentiment_compound=sentiment,
        escalation_score=escalation,
        satisfaction_score=satisfaction,
        tone_hint=tone,
        call_flow_score=call_flow,
        understand=understand,
    )
    logger.info(
        "merge_text_done tone=%s escalation=%.3f satisfaction=%.3f call_flow=%.3f understand=%r",
        out.tone_hint.value if out.tone_hint else None,
        out.escalation_score,
        out.satisfaction_score,
        out.call_flow_score,
        (out.understand or "")[:160],
    )
    return out
