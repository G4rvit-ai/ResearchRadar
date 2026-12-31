from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_ARTIFACTS = [
    ROOT / "data" / "processed" / "papers.parquet",
    ROOT / "models" / "tfidf" / "tfidf.npz",
    ROOT / "models" / "tfidf" / "vectorizer.joblib",
    ROOT / "models" / "lda" / "topic_model.joblib",
    ROOT / "artifacts" / "metadata.json",
]
requires_artifacts = pytest.mark.skipif(
    not all(path.exists() for path in REQUIRED_ARTIFACTS),
    reason="Local model artifacts are not built in this environment.",
)


def test_streamlit_app_startup():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception


def test_keyword_association_counts():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app import keyword_association_counts

    results = [
        {"keywords": ["transformer model", "attention"]},
        {"keywords": ["transformer model", "bert"]},
    ]
    assert keyword_association_counts(results, "transformer") == {"transformer model": 2}


@requires_artifacts
def test_search_save_and_saved_papers():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                            default_timeout=30).run()
    app.radio[0].set_value("⌕  Research Search").run()
    app.text_input[0].set_value("deep learning").run()
    assert not app.exception
    assert app.button
    app.button[0].click().run()
    assert not app.exception
    app.radio[0].set_value("★  Saved Papers (1)").run()
    assert not app.exception


@requires_artifacts
def test_topic_keyword_and_analytics_pages():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                            default_timeout=30).run()
    app.radio[0].set_value("◈  Topic Explorer").run()
    app.selectbox[0].set_value(app.selectbox[0].options[3]).run()
    assert not app.exception

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                            default_timeout=30).run()
    app.radio[0].set_value("✦  Keyword Explorer").run()
    app.text_input[0].set_value("transformer").run()
    assert not app.exception

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                            default_timeout=30).run()
    app.radio[0].set_value("▦  Research Analytics").run()
    assert not app.exception


@requires_artifacts
def test_rag_assistant_submits_question_and_renders_evidence():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                            default_timeout=45).run()
    app.radio[0].set_value("✧  RAG Assistant").run()
    app.text_input[0].set_value("deep learning for image classification")
    app.button[0].click().run()
    assert not app.exception
    assert any("Evidence-based answer" in str(item.value) for item in app.markdown)
    assert any("Retrieved sources" in str(item.value) for item in app.markdown)


@requires_artifacts
def test_search_expansion_and_topic_filter_render():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.radio[0].set_value("⌕  Research Search").run()
    app.text_input[0].set_value("deep learning medical imaging").run()
    app.toggle[0].set_value(True).run()
    assert not app.exception
    assert any("Query expansion added related terms" in str(item.value) for item in app.caption)
    app.selectbox[1].set_value(app.selectbox[1].options[1]).run()
    assert not app.exception


@requires_artifacts
def test_artifact_signature_tracks_file_changes(tmp_path):
    import sys
    import os

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import app

    first = app.artifact_signature()
    metadata = app.ARTIFACTS_DIR / "metadata.json"
    stat = metadata.stat()
    os.utime(metadata, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    second = app.artifact_signature()
    os.utime(metadata, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert first != second
