from autoace.classifiers.hybrid import _apply_text_signal
from autoace.classifiers.text import predict_text_signal
from autoace.schema import AudioQuality, EmotionalIntensity, EmotionalTone, Prediction


def test_escalated_text_leans_upset_or_worse():
    text = (
        "This is completely unacceptable, I have called three times and it's still not "
        "fixed. I want a refund and I want to speak to a manager right now."
    )
    signal = predict_text_signal(text)
    assert signal.escalation_score > 0.0
    assert signal.tone_hint in {EmotionalTone.FRUSTRATED, EmotionalTone.UPSET, EmotionalTone.DISTRESSED}


def test_satisfied_text_leans_satisfied():
    text = (
        "Thank you so much, that solved it. I really appreciate the help, you've been "
        "wonderful and this was exactly what I needed."
    )
    signal = predict_text_signal(text)
    assert signal.satisfaction_score > 0.0
    assert signal.tone_hint == EmotionalTone.SATISFIED


def test_short_transcript_gives_no_hint():
    signal = predict_text_signal("okay sure")
    assert signal.tone_hint is None


def test_empty_transcript_gives_no_hint():
    signal = predict_text_signal("")
    assert signal.tone_hint is None
    assert signal.escalation_score == 0.0
    assert signal.satisfaction_score == 0.0
    assert signal.call_flow_score == 0.0


def test_call_flow_repeated_hello_leans_upset():
    """Stuck-line pattern: many unanswered hellos — frustration without complaint words."""
    text = (
        "Hi, I'm Erica from the dealership. How can I help? Yes, hi. Are you a real person? "
        "Hello. Hello. Hello. Hello. Hello. Hello. Hello. Hello. Yes, hello. I'm here."
    )
    signal = predict_text_signal(text)
    assert signal.call_flow_score >= 0.55
    assert signal.escalation_score >= 0.55
    assert signal.tone_hint == EmotionalTone.UPSET


def test_call_flow_confusion_phrase_alone():
    text = "Hello? Are you there? Can you hear me? I think the call dropped."
    signal = predict_text_signal(text)
    assert signal.call_flow_score > 0.0
    assert signal.tone_hint in {EmotionalTone.FRUSTRATED, EmotionalTone.UPSET}


def test_broadcast_hello_is_not_call_flow():
    text = (
        "Hi, I'm Erica. How can I help? Spanish, please. "
        "Hello, everyone. Hello. Hello, everybody. Hello, everyone. Hello, everybody. Hi, everybody."
    )
    signal = predict_text_signal(text)
    assert signal.call_flow_score == 0.0
    assert signal.tone_hint in {None, EmotionalTone.NEUTRAL}


def test_agent_boilerplate_repeat_is_not_call_flow():
    """Agent script loops must not look like customer call-flow breakdown."""
    text = (
        "Hi, I'm Erica. How can I help? Spanish, please. "
        "I'm going to help you, I'm going to help you. "
        "I'm going to help you, I'm going to help you. Okay, so I don't want to."
    )
    signal = predict_text_signal(text)
    assert signal.call_flow_score == 0.0
    assert signal.tone_hint in {None, EmotionalTone.NEUTRAL}


def test_soft_booking_satisfaction():
    text = (
        "Hi, I'm Erica. How can I help? I want an appointment for my car, please. "
        "I can help with that. Ordinary checkup on Monday. Okay, transferring you to an advisor now. Thank you."
    )
    signal = predict_text_signal(text)
    assert signal.call_flow_score == 0.0
    assert signal.satisfaction_score >= 0.4
    assert signal.tone_hint == EmotionalTone.SATISFIED


def test_normal_booking_dialog_is_not_call_flow():
    text = (
        "Hi, I'm Erica. How can I help? I want an appointment for my car, please. "
        "I can help with that. What type of service do you need? An ordinary checkup. "
        "Okay, so just to confirm. Thank you."
    )
    signal = predict_text_signal(text)
    assert signal.call_flow_score == 0.0
    assert signal.tone_hint != EmotionalTone.UPSET
    assert signal.tone_hint != EmotionalTone.DISTRESSED


def test_asr_please_please_is_not_distress():
    """Noisy ASR often emits repeated 'please' — that alone must not mean DISTRESSED."""
    text = (
        "Hi, I'm Erica. How can I help? Spanish, please. "
        "Please, please, please. I'm a good one. It's a good one."
    )
    signal = predict_text_signal(text)
    assert signal.tone_hint != EmotionalTone.DISTRESSED
    assert signal.call_flow_score == 0.0


def test_hybrid_call_flow_pulls_distressed_toward_upset():
    base = Prediction(
        emotional_tone=EmotionalTone.DISTRESSED,
        emotional_intensity=EmotionalIntensity.HIGH,
        background_noise_present=False,
        background_noise_type="",
        background_noise_severity="none",
        audio_quality=AudioQuality.CLEAR,
        speaker_overlap_present=False,
        long_silence_present=False,
        confidence=0.7,
    )
    text = predict_text_signal(
        "Are you a real person? Hello. Hello. Hello. Hello. Hello. Hello. Hello. Hello."
    )
    out = _apply_text_signal(base, text)
    assert out.emotional_tone == EmotionalTone.UPSET


def test_hybrid_satisfied_overrides_false_distressed():
    base = Prediction(
        emotional_tone=EmotionalTone.DISTRESSED,
        emotional_intensity=EmotionalIntensity.HIGH,
        background_noise_present=False,
        background_noise_type="",
        background_noise_severity="none",
        audio_quality=AudioQuality.CLEAR,
        speaker_overlap_present=False,
        long_silence_present=False,
        confidence=0.7,
    )
    text = predict_text_signal(
        "Hi, how can I help? I need a checkup appointment. You're all set for Tuesday. "
        "That works for me. Perfect, thank you so much."
    )
    assert text.tone_hint == EmotionalTone.SATISFIED
    assert text.satisfaction_score >= 0.4
    out = _apply_text_signal(base, text)
    assert out.emotional_tone == EmotionalTone.SATISFIED
    assert out.emotional_intensity == EmotionalIntensity.MEDIUM


def test_merge_prefers_lexicon_call_flow_over_llm():
    from autoace.classifiers.text import TextSignal, merge_text_signals

    lexicon = predict_text_signal(
        "Are you a real person? Hello. Hello. Hello. Hello. Hello. Hello. Hello. Hello."
    )
    llm = TextSignal(
        transcript=lexicon.transcript,
        sentiment_compound=None,
        escalation_score=0.0,
        satisfaction_score=0.0,
        tone_hint=EmotionalTone.NEUTRAL,
        call_flow_score=0.0,
        understand="Caller asking if a real person is available after many hellos.",
    )
    merged = merge_text_signals(lexicon, llm)
    assert merged is not None
    assert merged.tone_hint == EmotionalTone.UPSET
    assert merged.call_flow_score >= 0.55
    assert "real person" in merged.understand.lower() or "hello" in merged.understand.lower()


def test_lexicon_path_understand_empty():
    signal = predict_text_signal("I would like to schedule an appointment please. Thanks.")
    assert signal.understand == ""


def test_merge_prefers_lexicon_calm_satisfied_over_llm_escalation():
    """Tiny LLMs invent mild escalation on calm booking calls — must not drop satisfied."""
    from autoace.classifiers.text import TextSignal, merge_text_signals

    transcript = (
        "I want an appointment for a checkup. I will pick it up on Monday. "
        "Thank you so much."
    )
    lexicon = predict_text_signal(transcript)
    assert lexicon.tone_hint == EmotionalTone.SATISFIED
    assert lexicon.satisfaction_score >= 0.4
    assert lexicon.escalation_score < 0.35

    llm = TextSignal(
        transcript=transcript,
        sentiment_compound=None,
        escalation_score=0.5,
        satisfaction_score=0.0,
        tone_hint=EmotionalTone.FRUSTRATED,
        call_flow_score=0.0,
        understand="Caller scheduling a checkup appointment.",
    )
    merged = merge_text_signals(lexicon, llm)
    assert merged is not None
    assert merged.tone_hint == EmotionalTone.SATISFIED
    assert merged.escalation_score < 0.35
    assert merged.satisfaction_score >= 0.4
    assert "checkup" in merged.understand.lower() or "appointment" in merged.understand.lower()


def test_merge_prefers_lexicon_calm_neutral_over_llm_frustrated():
    """Language-switch / ordinary dialogs: tiny LLMs invent frustrated — keep neutral."""
    from autoace.classifiers.text import TextSignal, merge_text_signals

    transcript = (
        "Hi, I'm Erica from Toyota of Brain Tree. How can I help? Spanish, please. "
        "Ola, so I am going to the brain tree."
    )
    lexicon = predict_text_signal(transcript)
    assert lexicon.tone_hint == EmotionalTone.NEUTRAL
    assert lexicon.escalation_score < 0.35
    assert lexicon.call_flow_score < 0.35

    llm = TextSignal(
        transcript=transcript,
        sentiment_compound=None,
        escalation_score=0.4,
        satisfaction_score=0.0,
        tone_hint=EmotionalTone.FRUSTRATED,
        call_flow_score=0.0,
        understand="Caller requesting Spanish language assistance.",
    )
    merged = merge_text_signals(lexicon, llm)
    assert merged is not None
    assert merged.tone_hint == EmotionalTone.NEUTRAL
    assert merged.escalation_score < 0.35
    assert merged.call_flow_score < 0.35


def test_hybrid_calm_text_does_not_midpoint_to_upset():
    """distressed + mild frustrated must not land on upset (call_002 failure mode)."""
    from autoace.classifiers.text import TextSignal

    base = Prediction(
        emotional_tone=EmotionalTone.DISTRESSED,
        emotional_intensity=EmotionalIntensity.HIGH,
        background_noise_present=True,
        background_noise_type="TV",
        background_noise_severity="medium",
        audio_quality=AudioQuality.CLEAR,
        speaker_overlap_present=False,
        long_silence_present=False,
        confidence=0.84,
    )
    text = TextSignal(
        transcript="Spanish, please.",
        sentiment_compound=0.0,
        escalation_score=0.4,
        satisfaction_score=0.0,
        tone_hint=EmotionalTone.FRUSTRATED,
        call_flow_score=0.0,
        understand="Caller requesting Spanish.",
    )
    out = _apply_text_signal(base, text)
    assert out.emotional_tone == EmotionalTone.FRUSTRATED

    calm = TextSignal(
        transcript="Spanish, please.",
        sentiment_compound=0.0,
        escalation_score=0.0,
        satisfaction_score=0.0,
        tone_hint=EmotionalTone.NEUTRAL,
        call_flow_score=0.0,
        understand="Caller requesting Spanish.",
    )
    out2 = _apply_text_signal(base, calm)
    assert out2.emotional_tone == EmotionalTone.NEUTRAL
    assert out2.emotional_intensity == EmotionalIntensity.MEDIUM
