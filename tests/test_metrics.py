from autoace.exports import export_csv, export_json
from autoace.validation.metrics import accuracy, confusion_matrix, leave_one_call_out, macro_f1
from autoace.schema import Prediction


def _p(tone: str) -> Prediction:
    return Prediction(
        emotional_tone=tone,
        emotional_intensity="low",
        background_noise_present=False,
        background_noise_type="",
        background_noise_severity="none",
        audio_quality="clear",
        speaker_overlap_present=False,
        long_silence_present=False,
        confidence=0.5,
    )


def test_metrics_and_export():
    y_true = ["neutral", "frustrated", "neutral"]
    y_pred = ["neutral", "upset", "neutral"]
    assert accuracy(y_true, y_pred) == 2 / 3
    f1 = macro_f1(y_true, y_pred, ["neutral", "frustrated", "upset"])
    assert 0 <= f1 <= 1
    cm = confusion_matrix(y_true, y_pred, ["neutral", "frustrated", "upset"])
    assert cm["matrix"][0][0] == 2
    labeled = [
        ("call_001.wav", _p("neutral"), _p("neutral")),
        ("call_002.wav", _p("frustrated"), _p("frustrated")),
        ("call_003.wav", _p("neutral"), _p("satisfied")),
    ]
    report = leave_one_call_out(labeled)
    assert report["n"] == 3
    assert report["n_calls"] == 3
    rows = [{"name": "call_001.wav", "result_json": labeled[0][2].model_dump()}]
    js = export_json(rows)
    assert "call_001.wav" in js
    csv = export_csv(rows)
    assert csv.splitlines()[0] == "name,result_json"
    assert "call_001.wav" in csv
