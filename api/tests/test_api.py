"""API endpoint tests."""
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    """Create test client."""
    from app.main import app
    return TestClient(app)


def test_root(client):
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    assert "service" in response.json()
    assert response.json()["service"] == "SD-MLOps-Studio"


def test_health_live(client):
    """Test liveness probe."""
    response = client.get("/health/live")
    assert response.status_code == 200
    assert response.json()["status"] == "alive"


def test_generate_validation(client):
    """Test generation endpoint validation."""
    # Missing prompt should fail
    response = client.post("/api/v1/generate", json={})
    assert response.status_code == 422

    # Empty prompt should fail
    response = client.post("/api/v1/generate", json={"prompt": ""})
    assert response.status_code == 422


def test_list_workflows(client):
    """Test workflow listing."""
    response = client.get("/api/v1/workflows")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_list_models(client):
    """Test model listing."""
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    assert isinstance(response.json(), list)
