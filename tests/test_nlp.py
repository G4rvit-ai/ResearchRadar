import numpy as np
import pandas as pd
import pytest
import subprocess
import sys
from src.dataset_loader import clean_dataframe
from src.preprocessing import preprocess_text, combine_title_abstract
from src.tfidf_engine import TfidfIndex
from src.similarity_engine import ranked_search, similar_documents
from src.keyword_extraction import extract_keywords
from src.topic_modeling import TopicModel
from src.search_engine import SearchEngine
from src.clustering import fit_clusters, load_cluster_labels, save_clusters
from src.dataset_loader import load_huggingface_dataset
from src.rag_engine import answer_with_evidence, split_sentences
from src.highlighting import highlight_html, query_highlight_terms
from src.export import saved_papers_markdown
from src.query_expansion import expand_query


TITLES = ["Deep learning for images", "Natural language models", "Deep neural image networks", "Language classification"]
ABSTRACTS = ["cnn image classification with neural networks", "transformer language representation", "neural networks classify medical images", "language model sentiment classification"]


def test_cleaning_missing_duplicates():
    frame = pd.DataFrame({"Unnamed: 0": [1, 2, 3], "title": ["A", "A", None], "abstract": ["B", "B", "C"]})
    result = clean_dataframe(frame)
    assert len(result) == 1 and list(result.columns) == ["paper_id", "title", "abstract"]


def test_preprocessing_preserves_technical_terms():
    text = preprocess_text("BERT and CNN for NLP")
    assert "bert" in text and "cnn" in text and "nlp" in text
    assert " and " not in f" {text} "
    assert combine_title_abstract("BERT", "model").count("bert") == 2


def test_search_and_recommendations_are_ranked_and_exclude_self():
    index = TfidfIndex.fit(TITLES, ABSTRACTS, max_features=1000)
    results = ranked_search(index, "deep image networks", 2)
    assert results[0][0] in (0, 2) and results[0][1] >= results[1][1]
    recommendations = similar_documents(index, results[0][0], 3)
    assert all(row != results[0][0] for row, _ in recommendations)
    assert ranked_search(index, "quantum cryptography", 3) == []


def test_keywords_and_topics():
    assert extract_keywords("transformer transformer attention neural model", 2)[0][0] == "transformer"
    assert extract_keywords("the and or", 5) == []
    topic = TopicModel.fit(TITLES, ABSTRACTS, n_topics=2, max_documents=4, max_features=100)
    assert len(topic.topic_summary()) == 2
    assert np.all((topic.assignments >= 0) & (topic.assignments < 2))
    assignments = topic.assign(TITLES, ABSTRACTS, batch_size=2)
    assert len(assignments) == len(TITLES)


def test_tfidf_persistence_and_search_facade(tmp_path):
    papers = pd.DataFrame({"paper_id": ["1", "2", "3", "4"],
                           "title": TITLES, "abstract": ABSTRACTS})
    index = TfidfIndex.fit(TITLES, ABSTRACTS, max_features=1000)
    index.save(tmp_path / "tfidf")
    restored = TfidfIndex.load(tmp_path / "tfidf")
    engine = SearchEngine(papers, restored)
    assert engine.search("deep image", 1)[0]["paper_id"] in {"1", "3"}


def test_model_configuration_edge_cases():
    tiny_index = TfidfIndex.fit(["C++"], ["C++ code"], max_features=100)
    assert tiny_index.matrix.shape[0] == 1
    assert "c++" in tiny_index.vectorizer.vocabulary_
    two_doc_index = TfidfIndex.fit(["unique token one", "different token two"],
                                   ["alpha beta", "gamma delta"], max_features=100)
    assert two_doc_index.matrix.shape[0] == 2
    topic = TopicModel.fit(TITLES, ABSTRACTS, n_topics=20, max_documents=0, max_features=100)
    assert len(topic.topic_summary()) == len(TITLES)
    try:
        TfidfIndex.fit([], [], max_features=100)
    except ValueError as exc:
        assert "At least one document" in str(exc)
    else:
        raise AssertionError("Empty TF-IDF input must fail explicitly.")
    try:
        TopicModel.fit(TITLES, ABSTRACTS, n_topics=2, max_features=100).assign(
            TITLES, ABSTRACTS, batch_size=0
        )
    except ValueError as exc:
        assert "batch_size" in str(exc)
    else:
        raise AssertionError("Invalid topic batch size must fail explicitly.")


def test_rejects_mismatched_training_inputs_and_empty_text():
    papers = pd.DataFrame({"paper_id": [str(i) for i in range(len(TITLES))],
                           "title": TITLES, "abstract": ABSTRACTS})
    engine = SearchEngine(papers, TfidfIndex.fit(TITLES, ABSTRACTS))
    with pytest.raises(ValueError, match="same number"):
        TfidfIndex.fit(["title"], [], max_features=10)
    with pytest.raises(ValueError, match="same number"):
        TopicModel.fit(["title"], [], n_topics=1, max_features=10)
    with pytest.raises(ValueError, match="No searchable terms"):
        TfidfIndex.fit(["the and"], ["or but"], max_features=10)
    with pytest.raises(ValueError, match="positive integer"):
        ranked_search(TfidfIndex.fit(TITLES, ABSTRACTS), "deep", 0)
    with pytest.raises(ValueError, match="positive integers"):
        answer_with_evidence(engine, "deep", top_papers=1.5)
    with pytest.raises(ValueError, match="capped"):
        answer_with_evidence(engine, "deep", top_papers=1000)


def test_default_build_configuration_is_bounded():
    import os

    env = os.environ.copy()
    for key in ("RESEARCHRADAR_MAX_DOCUMENTS", "RESEARCHRADAR_LDA_DOCUMENTS",
                "RESEARCHRADAR_MAX_FEATURES"):
        env.pop(key, None)
    result = subprocess.run(
        [sys.executable, "-c",
         "from src.config import SETTINGS; print(SETTINGS.max_documents, SETTINGS.lda_documents, SETTINGS.max_features)"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert result.stdout.strip() == "5000 5000 40000"


def test_optional_clustering(tmp_path):
    index = TfidfIndex.fit(TITLES, ABSTRACTS, max_features=1000)
    model, labels = fit_clusters(index.matrix, n_clusters=2)
    assert model.n_clusters == 2
    assert len(labels) == len(TITLES)
    artifact = tmp_path / "clusters.joblib"
    save_clusters(model, labels, artifact, "corpus-a")
    assert np.array_equal(load_cluster_labels(artifact, "corpus-a"), labels)
    assert load_cluster_labels(artifact, "corpus-b") is None


def test_negative_limits_and_fractional_title_weight():
    try:
        load_huggingface_dataset(max_documents=-1)
    except ValueError as exc:
        assert "0 or a positive" in str(exc)
    else:
        raise AssertionError("Negative document limits must fail explicitly.")
    try:
        TfidfIndex.fit(TITLES, ABSTRACTS, title_weight=1.5)
    except ValueError as exc:
        assert "integer from 1 to 10" in str(exc)
    else:
        raise AssertionError("Fractional title weights must fail explicitly.")


def test_script_rejects_negative_document_limit():
    result = subprocess.run(
        [sys.executable, "scripts/build_models.py", "--max-documents", "-1"],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "must be 0 or a positive integer" in result.stderr


def test_extractive_rag_returns_ranked_cited_source_sentences():
    titles = [
        "Deep learning for medical image classification",
        "CNN models for image classification",
        "Language models for text classification",
    ]
    abstracts = [
        "Deep learning improves medical image classification. CNN features identify image patterns.",
        "CNN models support image classification in medical imaging. Deep learning methods improve accuracy.",
        "Language models classify sentiment in text. Transformer representations capture context.",
    ]
    papers = pd.DataFrame({
        "paper_id": ["p1", "p2", "p3"],
        "title": titles,
        "abstract": abstracts,
    })
    index = TfidfIndex.fit(titles, abstracts, max_features=1000)
    engine = SearchEngine(papers, index)
    result = answer_with_evidence(engine, "deep learning medical image classification", 3, 2)

    assert len(result["evidence"]) == 2
    assert result["evidence"][0]["evidence_score"] >= result["evidence"][1]["evidence_score"]
    source_numbers = {i: paper["paper_id"] for i, paper in enumerate(result["sources"], start=1)}
    for evidence in result["evidence"]:
        assert evidence["text"] in abstracts[papers.index[papers.paper_id == evidence["paper_id"]][0]]
        assert source_numbers[evidence["citation"]] == evidence["paper_id"]


def test_extractive_rag_empty_and_no_match_queries():
    index = TfidfIndex.fit(TITLES, ABSTRACTS, max_features=1000)
    engine = SearchEngine(pd.DataFrame({
        "paper_id": [str(i) for i in range(len(TITLES))],
        "title": TITLES,
        "abstract": ABSTRACTS,
    }), index)
    assert answer_with_evidence(engine, "   ")["evidence"] == []
    assert answer_with_evidence(engine, "unmatched-quantum-term")["evidence"] == []
    assert split_sentences("First sentence. Second sentence!") == [
        "First sentence.", "Second sentence!"
    ]


def test_corpus_keywords_and_topic_filtered_search():
    papers = pd.DataFrame({"paper_id": [str(i) for i in range(len(TITLES))],
                           "title": TITLES, "abstract": ABSTRACTS})
    index = TfidfIndex.fit(TITLES, ABSTRACTS, max_features=1000)
    topic = TopicModel.fit(TITLES, ABSTRACTS, n_topics=2, max_documents=4, max_features=100)
    engine = SearchEngine(papers, index, topic)
    result = engine.search("deep image", 1)[0]
    assert result["keywords"]
    assert all(" " not in term for term in result["keywords"])
    assert all(term in index.feature_names() for term in result["keywords"])
    assert [score for _, score in index.top_terms(0, 4, unigrams_only=True)]
    assert index.top_terms(0, 4, unigrams_only=True) == sorted(
        index.top_terms(0, 4, unigrams_only=True), key=lambda item: -item[1]
    )
    with pytest.raises(ValueError, match="limit"):
        index.top_terms(0, 0)

    target_topic = int(topic.assignments[0])
    filtered = engine.search("deep image", 5, topic_id=target_topic)
    assert filtered and all(item["topic_id"] == target_topic for item in filtered)
    with pytest.raises(ValueError, match="outside the fitted topic range"):
        engine.search("deep image", 5, topic_id=99)
    with pytest.raises(TypeError, match="topic_id"):
        engine.search("deep image", 5, topic_id="0")
    no_topics = SearchEngine(papers, index)
    with pytest.raises(ValueError, match="requires a fitted topic model"):
        no_topics.search("deep image", 5, topic_id=0)


def test_query_expansion_adds_feedback_terms_and_reranks():
    titles = [
        "Image classification with deep neural networks",
        "Convolutional networks for image classification",
        "Language models for text understanding",
        "Quantum cryptography protocols",
    ]
    abstracts = [
        "Deep neural networks classify images. Convolutional layers extract visual features.",
        "Convolutional networks improve image classification accuracy.",
        "Language models represent text sequences for generation.",
        "Quantum cryptography secures communication channels.",
    ]
    index = TfidfIndex.fit(titles, abstracts, max_features=1000)
    engine = SearchEngine(pd.DataFrame({
        "paper_id": [f"p{i}" for i in range(len(titles))],
        "title": titles, "abstract": abstracts,
    }), index)
    base_results, base_terms = engine.search_explained("image classification", 3, expand=False)
    expanded_results, expanded_terms = engine.search_explained("image classification", 3, expand=True)
    assert base_terms == []
    assert "convolutional" in expanded_terms
    assert len(base_results) == 2
    assert len(expanded_results) >= len(base_results)
    assert expanded_results[0]["score"] >= expanded_results[-1]["score"]
    assert engine.search_explained("   ", 3, expand=True) == ([], [])
    vector, terms = expand_query(index, "image classification", top_terms=3)
    assert terms and vector.shape == (1, index.matrix.shape[1])
    assert expand_query(index, "unmatched-quantum-term")[1] == []
    with pytest.raises(ValueError, match="positive integer"):
        expand_query(index, "image", top_terms=0)
    with pytest.raises(ValueError, match="weight"):
        expand_query(index, "image", weight=0)


def test_extractive_rag_diversifies_sources_and_reports_coverage():
    titles = ["Medical image classification with deep learning",
              "Neural networks for medical imaging"]
    abstracts = [
        "Deep learning improves medical image classification. Deep learning models classify images accurately. "
        "Medical image classification supports diagnosis.",
        "Neural networks segment medical images. Medical imaging aids diagnosis.",
    ]
    papers = pd.DataFrame({"paper_id": ["p1", "p2"], "title": titles, "abstract": abstracts})
    engine = SearchEngine(papers, TfidfIndex.fit(titles, abstracts, max_features=1000))
    result = answer_with_evidence(
        engine, "deep learning medical image classification",
        top_papers=2, top_sentences=4, max_per_paper=1,
    )
    citations = [item["citation"] for item in result["evidence"]]
    assert len(citations) == len(set(citations)) <= 2
    assert [item["evidence_score"] for item in result["evidence"]] == sorted(
        [item["evidence_score"] for item in result["evidence"]], reverse=True
    )
    assert result["query_terms"] and set(result["matched_terms"]) <= set(result["query_terms"])
    assert 0 < result["coverage"] <= 1
    with pytest.raises(ValueError, match="positive integers"):
        answer_with_evidence(engine, "deep learning", max_per_paper=0)


def test_highlighting_is_escaped_and_respects_term_boundaries():
    rendered = highlight_html(
        "<script>alert('x')</script> Deep learning for medical imaging",
        query_highlight_terms("Deep learning, medical"),
    )
    assert "<script>" not in rendered and "&lt;script&gt;" in rendered
    assert "<mark class='rr-highlight'>Deep</mark>" in rendered
    assert "<mark class='rr-highlight'>medical</mark>" in rendered
    assert rendered.count("<mark") == 3
    assert highlight_html("abcdef", ["abc"]) == "abcdef"
    truncated = highlight_html("some text that is long", ["text"], max_length=12)
    assert truncated.endswith("…") and "<mark" in truncated
    with pytest.raises(ValueError, match="max_length"):
        highlight_html("text", ["text"], max_length=0)


def test_saved_papers_markdown_export():
    frame = pd.DataFrame({"paper_id": ["p1"], "title": ["Deep learning"],
                          "abstract": ["An abstract about models."]})
    markdown = saved_papers_markdown(frame)
    assert "# Saved papers" in markdown
    assert "## Deep learning" in markdown
    assert "`p1`" in markdown and "An abstract about models." in markdown
    assert "No saved papers yet." in saved_papers_markdown(pd.DataFrame())
