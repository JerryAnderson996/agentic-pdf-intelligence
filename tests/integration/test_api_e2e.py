"""End-to-end FastAPI integration tests using httpx.AsyncClient + in-memory Qdrant."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.generate_manual import generate_banking_manual  # noqa: E402

from pdf_intel.api.dependencies import create_app_container  # noqa: E402
from pdf_intel.api.main import create_app  # noqa: E402
from pdf_intel.core.config import Settings  # noqa: E402
from pdf_intel.infrastructure.llm.provider import MockLLMProvider  # noqa: E402


async def _poll_job_until_terminal(
    client: httpx.AsyncClient,
    job_id: str,
    *,
    timeout_s: float = 15.0,
) -> dict[str, object]:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        resp = await client.get(f"/v1/extractions/{job_id}")
        assert resp.status_code == 200
        payload = resp.json()
        if payload["status"] in {"VERIFIED", "FAILED_VALIDATION", "ERROR"}:
            return dict(payload)
        await asyncio.sleep(0.05)
    raise AssertionError(f"Timed out waiting for extraction job {job_id} to complete.")


@pytest.mark.asyncio
async def test_api_end_to_end_ingest_and_verified_extraction(tmp_path: Path) -> None:
    pdf_path, gt_path = generate_banking_manual(tmp_path / "fixture", target_pages=50)
    gt = json.loads(gt_path.read_text(encoding="utf-8"))

    settings = Settings(
        app_env="test",
        upload_dir=tmp_path / "uploads",
        qdrant_mode="memory",
        embedding_provider="deterministic",
        llm_provider="mock",
        max_validation_retries=3,
    )
    app = create_app(settings=settings)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. Health readiness
        health = await client.get("/v1/health")
        assert health.status_code == 200
        health_body = health.json()
        assert health_body["status"] == "ok"
        assert health_body["qdrant"] == "ready"

        # 2. Invalid upload rejected with 400
        bad_upload = await client.post(
            "/v1/documents/ingest",
            files={"file": ("not_a_pdf.txt", b"plain text content", "text/plain")},
        )
        assert bad_upload.status_code == 400

        # 3. Ingest real synthetic SEPA specification PDF
        pdf_bytes = pdf_path.read_bytes()
        ingest = await client.post(
            "/v1/documents/ingest",
            files={"file": (pdf_path.name, pdf_bytes, "application/pdf")},
        )
        assert ingest.status_code == 201
        ingest_body = ingest.json()
        doc_id = ingest_body["doc_id"]
        assert ingest_body["total_pages"] == gt["total_pages"]
        assert len(ingest_body["toc"]) == 6

        # 4. Retrieve TOC via GET /v1/documents/{doc_id}/toc
        toc_resp = await client.get(f"/v1/documents/{doc_id}/toc")
        assert toc_resp.status_code == 200
        assert toc_resp.json()["toc"] == ingest_body["toc"]

        # 5. Unknown document returns 404
        missing_toc = await client.get("/v1/documents/doc-does-not-exist/toc")
        assert missing_toc.status_code == 404

        # 6. Trigger async extraction job
        create_job = await client.post(
            "/v1/extractions",
            json={
                "doc_id": doc_id,
                "target_record_type": "SEPA-CT-01",
                "query": "Extract complete SEPA-CT-01 fixed-width layout and Appendix codes.",
            },
        )
        assert create_job.status_code == 202
        job_id = create_job.json()["job_id"]

        # 7. Poll job until VERIFIED
        final_job = await _poll_job_until_terminal(client, job_id)
        assert final_job["status"] == "VERIFIED"

        metrics = final_job["metrics"]
        assert isinstance(metrics, dict)
        assert metrics["pages_read"] < metrics["total_pages"]
        assert metrics["token_usage"]["total_tokens"] > 0
        assert metrics["retry_count"] == 0
        assert metrics["latency_ms"] >= 0.0

        contract = final_job["contract"]
        assert isinstance(contract, dict)
        expected_ct = gt["records"]["SEPA-CT-01"]
        assert contract["total_length"] == expected_ct["total_length"]
        assert len(contract["fields"]) == expected_ct["field_count"]
        assert contract["fields"][0]["field_code"] == expected_ct["fields"][0]["field_code"]
        assert contract["fields"][-1]["field_code"] == expected_ct["fields"][-1]["field_code"]

        # 8. Unknown job_id returns 404
        missing_job = await client.get("/v1/extractions/job-unknown")
        assert missing_job.status_code == 404


@pytest.mark.asyncio
async def test_api_end_to_end_self_healing_retry_job(tmp_path: Path) -> None:
    pdf_path, gt_path = generate_banking_manual(tmp_path / "fixture", target_pages=40)
    gt = json.loads(gt_path.read_text(encoding="utf-8"))

    settings = Settings(
        app_env="test",
        upload_dir=tmp_path / "uploads",
        qdrant_mode="memory",
        embedding_provider="deterministic",
        llm_provider="mock",
        max_validation_retries=3,
    )
    container = create_app_container(
        settings,
        llm_provider=MockLLMProvider(simulate_validation_failure=True),
    )
    app = create_app(settings=settings, container=container)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        ingest = await client.post(
            "/v1/documents/ingest",
            files={"file": (pdf_path.name, pdf_path.read_bytes(), "application/pdf")},
        )
        assert ingest.status_code == 201
        doc_id = ingest.json()["doc_id"]

        create_job = await client.post(
            "/v1/extractions",
            json={
                "doc_id": doc_id,
                "target_record_type": "SEPA-DD-02",
                "query": "Extract SEPA-DD-02 direct debit layout with self-correction.",
            },
        )
        assert create_job.status_code == 202
        final_job = await _poll_job_until_terminal(client, create_job.json()["job_id"])

        assert final_job["status"] == "VERIFIED"
        metrics = final_job["metrics"]
        assert isinstance(metrics, dict)
        assert metrics["retry_count"] == 1
        contract = final_job["contract"]
        assert isinstance(contract, dict)
        assert contract["validation_attempts"] == 2
        assert len(contract["fields"]) == gt["records"]["SEPA-DD-02"]["field_count"]
