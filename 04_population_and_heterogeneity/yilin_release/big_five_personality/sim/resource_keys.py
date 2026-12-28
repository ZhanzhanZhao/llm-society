"""Load API base URL and key from environment variables."""
import os


def read_section(header_prefix):
    """Return (base_url, api_key) from OPENAI_BASE_URL / OPENAI_API_KEY env vars."""
    base_url = os.environ.get("OPENAI_BASE_URL")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            f"Missing API credentials for '{header_prefix}'. "
            "Set OPENAI_BASE_URL and OPENAI_API_KEY in your environment."
        )
    return base_url, api_key
