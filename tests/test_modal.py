"""Unit tests for Modal client integration and drop-in interface compatibility."""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.inference.client import create_inference_client, AgentChatModel
from src.inference.modal_client import ModalQwenClient, DEFAULT_IDENTITY
from src.paths import ROOT


def test_factory_returns_modal_client():
    client = create_inference_client(backend="modal")
    assert isinstance(client, ModalQwenClient)


def test_modal_client_identity_and_agents():
    client = ModalQwenClient()
    ident = client.ensure_started()
    assert ident["execution"] == "all_models_concurrent_on_modal_gpu"
    assert ident["image_agent"] is True
    for role in ("A1", "A2", "A3", "A4", "A5"):
        assert role in ident["agents"]
        assert ident["agents"][role]["variant"] == "finetuned"
        assert ident["agents"][role]["sha256"] is not None


def test_agent_chat_model_modal_compatibility():
    client = ModalQwenClient()
    client.ensure_started()
    chat_a1 = AgentChatModel(client, "A1")
    assert chat_a1.role == "A1"
    assert chat_a1.identity["role"] == "A1"
    assert chat_a1.identity["variant"] == "finetuned"

    chat_a4 = AgentChatModel(client, "A4")
    assert chat_a4.role == "A4"
    assert chat_a4.identity["role"] == "A4"


def test_modal_client_http_generate_and_plan():
    client = ModalQwenClient(endpoint_url="http://mock-modal.local/api")

    mock_response = {
        "id": 1,
        "role": "A1",
        "status": "ok",
        "raw_output": json.dumps({"decision": "route", "targets": ["A2"], "resolved_request": "Đau răng"}),
        "identity": {"repo": "modal", "revision": "v1", "variant": "finetuned",
                     "adapter": "adapters/supervisor", "sha256": DEFAULT_IDENTITY["agents"]["A1"]["sha256"]},
        "input_tokens": 150,
        "output_tokens": 40,
        "generation_seconds": 0.45,
        "limit_reached": False,
        "allocated_mib": 5400.0,
    }

    def mock_post(payload):
        return {**mock_response, "id": payload["id"]}

    with patch.object(client, "_post_http", side_effect=mock_post):
        res = client.generate("A1", [{"role": "user", "content": "Khám răng"}])
        assert res["status"] == "ok"
        assert res["raw_output"] == mock_response["raw_output"]
        assert "milliseconds" in res

        plan_res = client.plan({"message": "Răng số 36 bị sâu"})
        assert plan_res["status"] == "ok"


def test_modal_client_image_base64_conversion(tmp_path):
    dummy_img = tmp_path / "sample.png"
    dummy_img.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR...")

    client = ModalQwenClient(endpoint_url="http://mock-modal.local/api")

    mock_response = {
        "id": 1,
        "role": "A5",
        "status": "ok",
        "raw_output": json.dumps({"image_type": "clinical_photo", "extracted_text": "Răng số 11"}),
        "identity": {"repo": "modal", "revision": "v1", "variant": "finetuned",
                     "adapter": "adapters/vision", "sha256": DEFAULT_IDENTITY["agents"]["A5"]["sha256"]},
        "input_tokens": 200,
        "output_tokens": 50,
        "generation_seconds": 1.2,
        "limit_reached": False,
        "allocated_mib": 5500.0,
    }

    recorded_payload = {}
    def mock_post(payload):
        nonlocal recorded_payload
        recorded_payload = payload
        return mock_response

    with patch.object(client, "_post_http", side_effect=mock_post):
        res = client.generate("A5", image_path=str(dummy_img), prompt="Đọc ảnh")
        assert res["status"] == "ok"
        assert "image_b64" in recorded_payload
        assert len(recorded_payload["image_b64"]) > 0
