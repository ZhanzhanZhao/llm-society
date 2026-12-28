"""Reject cloud endpoints and strip credentials from saved text."""

import re
from urllib.parse import urlparse

_CLOUD_SUFFIXES = ("openai.com", "azure.com")
_SECRET_RE = re.compile(r'(Bearer\s+)\S+|((?:api[_-]?key|authorization)["\s:=]+)[^\s,"\']+', re.I)


def assert_local_endpoint(base_url):
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or not host:
        raise RuntimeError("Model base URL is missing a host")
    if host not in ("localhost","127.0.0.1","::1") and any(host == suffix or host.endswith("." + suffix) for suffix in _CLOUD_SUFFIXES):
        raise RuntimeError("Refusing to send requests to a cloud model endpoint")
    if host not in ("127.0.0.1","localhost","::1"):
        import ipaddress
        if not ipaddress.ip_address(host).is_private:
            raise RuntimeError("Use a local inference endpoint")
    if host not in ("127.0.0.1","localhost","::1"):
        import ipaddress
        if not ipaddress.ip_address(host).is_private:
            raise RuntimeError("Use a local inference endpoint")
    return base_url.rstrip("/")


def scrub(value):
    if isinstance(value, str):
        return _SECRET_RE.sub(
            lambda match: (match.group(1) or match.group(2)) + "[redacted]", value
        )
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            if str(key).lower() in {"api_key", "authorization", "token"}:
                cleaned[key] = "[redacted]"
            else:
                cleaned[key] = scrub(item)
        return cleaned
    if isinstance(value, list):
        return [scrub(item) for item in value]
    return value
