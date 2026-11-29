"""FastAPI microservice surface for Agentic PDF Intelligence."""

from pdf_intel.api.main import app, create_app

__all__ = ["app", "create_app"]
