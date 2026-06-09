from fastapi.testclient import TestClient
# Note: models must be trained before running API tests


def test_healthcheck_structure():
    # Test response schema
    required_keys = ['status', 'ml_model_loaded', 'dl_model_loaded', 'db_connected', 'version']
    # Validate keys exist in HealthResponse schema
    from src.api.schemas import HealthResponse
    fields = list(HealthResponse.model_fields.keys())
    for key in required_keys:
        assert key in fields
