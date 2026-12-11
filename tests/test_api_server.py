"""Automated FastAPI API, security, static asset, and RAG chat verification suite."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.api.server import app


def run_api_tests() -> None:
    print("Testing FastAPI server with TestClient (including lifespan startup)...")

    with TestClient(app) as client:
        # 1. Dashboard HTML & UI controls
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "AI Project Intelligence" in r_home.text
        assert "API Docs" not in r_home.text
        assert "RiskAdvisor" in r_home.text
        assert "ProjectMind" in r_home.text
        assert "/static/projectmind-logo.png" in r_home.text
        assert "Structured Action Items" in r_home.text
        assert "switchSubTab" in r_home.text
        assert "deleteDocument" in r_home.text
        assert "filterRisksBySeverity" in r_home.text
        assert "sub-risks-identified" in r_home.text
        assert "sub-risks-forecast" in r_home.text
        assert "sub-scope-milestones" in r_home.text
        assert "clearWorkspace" in r_home.text
        assert "staleBanner" in r_home.text
        assert "copyBotMessage" in r_home.text
        assert "healthRadarChart" in r_home.text
        assert "Sprint Velocity</span>" not in r_home.text

        # 1b. Static logo & favicon assets
        assert client.get("/static/projectmind-logo.png").status_code == 200
        assert client.get("/static/projectmind-icon.png").status_code == 200

        # 2. Swagger OpenAPI /docs disabled
        assert client.get("/docs").status_code == 404

        # 3. Encapsulated Status & Dashboard snapshot
        r_status = client.get("/api/status")
        assert r_status.status_code == 200
        status_data = r_status.json()
        assert status_data["is_ready"] is True
        assert status_data["document_count"] >= 4
        assert "total_chunks" not in status_data
        assert "llm_provider" not in status_data
        assert "model_name" not in status_data

        r_dash = client.get("/api/dashboard")
        assert r_dash.status_code == 200
        dash = r_dash.json()
        assert 0.0 <= dash["health"]["overall_score"] <= 100.0
        assert len(dash["docs"]["action_items"]) >= 5

        # 4. Health score recompute
        r_hs = client.post("/api/health-score")
        assert r_hs.status_code == 200
        assert r_hs.json()["health_status"] in {"Healthy", "At Risk", "Critical"}

        # 5. Export downloads (whitelist + real files)
        r_md = client.get("/api/export/markdown")
        assert r_md.status_code == 200
        assert "Agile User Stories" in r_md.text

        r_csv = client.get("/api/export/csv")
        assert r_csv.status_code == 200
        assert "Risk_ID" in r_csv.text

        r_act_csv = client.get("/api/export/actions")
        assert r_act_csv.status_code == 200
        assert "Action_ID" in r_act_csv.text

        r_json = client.get("/api/export/json")
        assert r_json.status_code == 200
        assert "action_items" in r_json.json()

        r_health_json = client.get("/api/export/health")
        assert r_health_json.status_code == 200
        assert "overall_score" in r_health_json.json()

        assert client.get("/api/export/unknown").status_code == 404

        # 6. Upload validation guardrails (extension, magic bytes, binary txt, size limit)
        r_bad_upload = client.post(
            "/api/ingest",
            files=[("files", ("../../evil.exe", b"MZ...", "application/octet-stream"))],
        )
        assert r_bad_upload.status_code == 200
        assert r_bad_upload.json()["processed"][0]["filename"] == "evil.exe"
        assert r_bad_upload.json()["processed"][0]["status"] == "error"

        r_spoofed = client.post(
            "/api/ingest",
            files=[
                ("files", ("fake.pdf", b"MZ\x90\x00not a real pdf", "application/pdf")),
                ("files", ("fake.docx", b"NOTZIPCONTENT", "application/octet-stream")),
                ("files", ("binary.txt", b"MZ\x90\x00binary", "text/plain")),
            ],
        )
        assert r_spoofed.status_code == 200
        assert all(item["status"] == "error" for item in r_spoofed.json()["processed"])

        r_oversized = client.post(
            "/api/ingest",
            files=[("files", ("huge.txt", b"A" * (20 * 1024 * 1024 + 10), "text/plain"))],
        )
        assert r_oversized.status_code == 200
        assert r_oversized.json()["processed"][0]["status"] == "error"
        assert "20 MB" in r_oversized.json()["processed"][0]["detail"]

        # 6b. Single-document delete guardrails & upload->delete cycle
        assert client.delete("/api/documents/..%2Fmain.py").status_code in {400, 404}
        assert client.delete("/api/documents/evil.exe").status_code == 400
        assert client.delete("/api/documents/nonexistent_doc.txt").status_code == 404

        r_tmp_up = client.post(
            "/api/ingest",
            files=[("files", ("_temp_accidental_test.txt", b"Accidental unrelated upload chunk test content.", "text/plain"))],
        )
        assert r_tmp_up.status_code == 200
        assert r_tmp_up.json()["processed"][0]["status"] == "indexed"
        assert any(d["name"] == "_temp_accidental_test.txt" for d in client.get("/api/status").json()["documents"])

        r_tmp_del = client.delete("/api/documents/_temp_accidental_test.txt")
        assert r_tmp_del.status_code == 200
        assert r_tmp_del.json()["status"] == "deleted"
        assert r_tmp_del.json()["chunks_removed"] >= 1
        assert not any(d["name"] == "_temp_accidental_test.txt" for d in client.get("/api/status").json()["documents"])

        # 7. Grounded Chat & Out-of-domain guardrail
        r_chat_ok = client.post("/api/chat", json={"question": "Are we on track? What is our health score?"})
        assert r_chat_ok.status_code == 200
        assert r_chat_ok.json()["is_grounded"] is True

        r_chat_ood = client.post("/api/chat", json={"question": "Who won the FIFA World Cup in 2022?"})
        assert r_chat_ood.status_code == 200
        assert r_chat_ood.json()["is_grounded"] is False

        assert client.post("/api/chat/clear").status_code == 200

    print("ALL FastAPI API & Security assertions PASSED!")


if __name__ == "__main__":
    run_api_tests()
