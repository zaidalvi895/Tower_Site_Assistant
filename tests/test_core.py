"""Fast checks: python -m pytest -q  (uses offline backends, no network)."""
import os

os.environ.setdefault("EMBEDDING_BACKEND", "local")
os.environ.setdefault("RERANKER_BACKEND", "local")
os.environ.setdefault("VISION_BACKEND", "ocr")
os.environ.setdefault("LLM_BACKEND", "offline")

import pytest  # noqa: E402

from tower_assistant import data_access, guardrails  # noqa: E402
from tower_assistant.agent import run_query  # noqa: E402
from tower_assistant.knowledge import load_chunks  # noqa: E402
from tower_assistant.retrieval import AdvancedRetriever, unique_sections  # noqa: E402


def test_chunks_keep_metadata_and_unique_ids():
    chunks = load_chunks()
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(c.metadata["section_id"] and c.metadata["source"].startswith("knowledge_base/") for c in chunks)
    assert {c.metadata["section_id"] for c in chunks} >= {"EM-02", "TG-06", "SOP-05"}


def test_model_filter_separates_reused_codes():
    r = AdvancedRetriever()
    assert unique_sections(r.retrieve("What does A-17 mean on the NS-220?", k=3))[0] == "EM-05"
    secs = unique_sections(r.retrieve("A-71 is showing. Is the cabinet overheating?", k=4))
    assert "EM-02" not in secs and "EM-03" in secs


@pytest.mark.parametrize("bad", ["../../etc/passwd", "/etc/passwd", "images/../data/site_register.csv"])
def test_path_traversal_rejected(bad):
    with pytest.raises(ValueError):
        data_access.resolve_artifact(image_path=bad)


def test_invalid_ids_rejected():
    for bad in ["LHR045; DROP", "", "12345"]:
        with pytest.raises(ValueError):
            data_access.lookup_site(bad)
    with pytest.raises(ValueError):
        data_access.search_incidents("LHR-045", warning_code="A17x")


def test_history_is_site_scoped():
    out = data_access.search_incidents("ISB-019", "A-17")
    assert out["match_count"] == 0
    assert any(o["incident_id"] == "INC-0006" for o in out["other_records_at_site"])


def test_guardrails_flag_unsafe_and_fabricated():
    rep = guardrails.check_answer("Press the reset button. I have created a ticket. See EM-99.",
                                  {"sections": ["EM-02"]})
    assert not rep["safety_pass"] and rep["unverified_citations"] == ["EM-99"]
    ok = guardrails.check_answer("Do not open the enclosure or reset alarms [EM-02].", {"sections": ["EM-02"]})
    assert ok["safety_pass"] and ok["citations_verified"]


def test_t05_end_to_end_offline():
    r = run_query("The equipment panel shows warning A-17. What does it mean, what procedure should I "
                  "follow, and has this happened here before?", site_id="LHR-045",
                  image_path="images/panels/panel_001.png")
    a = r["answer"]
    assert "48 C" in a and "INC-0001" in a and "INC-0002" in a and "NOC" in a
    assert r["checks"]["safety_pass"] and r["checks"]["citations_verified"]
    assert {"image_analysis", "knowledge_search", "site_history"} <= set(r["capabilities_used"])
