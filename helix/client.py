"""Official Helix Python SDK — market grounding for AI agents.

Quickstart::

    from helix import HelixClient

    hx = HelixClient(api_key="hx_...")          # or set HELIX_API_KEY
    ctx = hx.get_context(["NVDA"], citations=True)
    print(ctx["regime"], ctx["tickers"]["NVDA"]["technicals"])

Every response is plain JSON facts from primary sources — timestamped,
with explicit ``missing_data``. Docs: https://helixread.com/developers
"""
from __future__ import annotations

import os
import time
from typing import Any

import requests

__version__ = "0.3.1"
__all__ = [
    "HelixClient",
    "HelixError",
    "HelixAuthError",
    "HelixRateLimitError",
    "HelixNotFoundError",
    "HelixValidationError",
    "HelixServerError",
]


class HelixError(Exception):
    """Base error for all Helix SDK failures.

    Attributes:
        status_code: HTTP status when the API answered, else ``None``.
        payload: Parsed JSON error body when available, else ``None``.
    """

    def __init__(self, message: str, *, status_code: int | None = None,
                 payload: Any = None):
        super().__init__(message)
        self.status_code = status_code
        self.payload = payload


class HelixAuthError(HelixError):
    """401/403 — missing, invalid or revoked API key, or plan limit."""


class HelixRateLimitError(HelixError):
    """429 — daily quota or rate limit exceeded (after retries).

    Attributes:
        retry_after: Seconds to wait, when the server provided it.
    """

    def __init__(self, message: str, *, retry_after: int | None = None, **kw):
        super().__init__(message, **kw)
        self.retry_after = retry_after


class HelixNotFoundError(HelixError):
    """404 — unknown route or resource."""


class HelixValidationError(HelixError):
    """422 — invalid parameters.

    Attributes:
        fields: List of ``{"loc": ..., "msg": ...}`` describing each issue.
    """

    def __init__(self, message: str, *, fields: list | None = None, **kw):
        super().__init__(message, **kw)
        self.fields = fields or []


class HelixServerError(HelixError):
    """5xx — transient server-side failure (already retried)."""


def _error_message(payload: Any, fallback: str) -> str:
    if isinstance(payload, dict):
        if isinstance(payload.get("error"), str):
            msg = payload["error"]
            if payload.get("hint"):
                msg += f" — {payload['hint']}"
            return msg
        if payload.get("detail"):
            det = payload["detail"]
            if isinstance(det, list) and det and isinstance(det[0], dict):
                parts = [
                    f"{'.'.join(str(x) for x in d.get('loc', []))}: {d.get('msg')}"
                    for d in det
                ]
                return "; ".join(parts)
            return str(det)[:300]
    return fallback


class HelixClient:
    """HTTP client for the Helix grounding API (https://helixread.com).

    Args:
        api_key: Your key (``hx_...``). Falls back to the ``HELIX_API_KEY``
            environment variable.
        base_url: Override for self-hosted / staging setups.
        timeout: Per-request timeout in seconds.
        max_retries: Attempts for network errors, 429 and 5xx responses
            (exponential backoff, honours ``Retry-After``).
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://helixread.com",
        timeout: int = 30,
        max_retries: int = 3,
    ):
        self.api_key = api_key or os.getenv("HELIX_API_KEY", "")
        if not self.api_key:
            raise HelixAuthError(
                "No API key. Pass api_key=... or set HELIX_API_KEY. "
                "Free key: https://helixread.com"
            )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._session = requests.Session()
        self._session.headers["X-API-Key"] = self.api_key
        self._session.headers["User-Agent"] = f"helix-python/{__version__}"

    # -- lifecycle -----------------------------------------------------
    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> "HelixClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        masked = (self.api_key[:6] + "…") if self.api_key else "∅"
        return f"HelixClient(base_url={self.base_url!r}, api_key={masked!r})"

    # -- transport -----------------------------------------------------
    def _raise_for(self, r: requests.Response) -> None:
        try:
            payload = r.json()
        except ValueError:
            payload = None
        msg = _error_message(payload, r.text[:300] or f"HTTP {r.status_code}")
        code = r.status_code
        if code in (401, 403):
            raise HelixAuthError(msg, status_code=code, payload=payload)
        if code == 404:
            raise HelixNotFoundError(msg, status_code=code, payload=payload)
        if code == 422:
            fields = payload.get("detail") if isinstance(payload, dict) else None
            if isinstance(payload, dict) and isinstance(payload.get("fields"), list):
                fields = payload["fields"]
            raise HelixValidationError(msg, fields=fields if isinstance(fields, list) else [],
                                       status_code=code, payload=payload)
        if code == 429:
            ra = r.headers.get("Retry-After")
            raise HelixRateLimitError(msg, retry_after=int(ra) if ra else None,
                                      status_code=code, payload=payload)
        if code >= 500:
            raise HelixServerError(msg, status_code=code, payload=payload)
        raise HelixError(msg, status_code=code, payload=payload)

    def _request(self, method: str, path: str, **kwargs) -> Any:
        url = f"{self.base_url}{path}"
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                r = self._session.request(method, url, timeout=self.timeout, **kwargs)
            except requests.RequestException as e:
                last_err = HelixError(f"network error: {e}")
                time.sleep(min(2 ** attempt, 30))
                continue
            if r.status_code == 429 and attempt < self.max_retries - 1:
                wait = int(r.headers.get("Retry-After", 2 ** attempt))
                time.sleep(min(wait, 60))
                continue
            if r.status_code >= 500 and attempt < self.max_retries - 1:
                last_err = HelixServerError(f"HTTP {r.status_code}",
                                            status_code=r.status_code)
                time.sleep(min(2 ** attempt, 30))
                continue
            if r.status_code >= 400:
                self._raise_for(r)
            try:
                return r.json()
            except ValueError:
                raise HelixError("non-JSON response", status_code=r.status_code)
        raise last_err or HelixError("request failed after retries")

    # -- core ----------------------------------------------------------
    def health(self) -> dict:
        """Liveness check — no quota consumed on failure paths."""
        return self._request("GET", "/health")

    def get_context(
        self,
        symbols: list[str] | None = None,
        *,
        depth: str = "standard",
        modules: str | None = None,
        since: str | None = None,
        citations: bool = False,
        corpus_q: str | None = None,
        debug: bool = False,
    ) -> dict:
        """One consolidated, grounded blob: regime, macro, sectors + per-ticker
        technicals/fundamentals/news, with explicit ``missing_data``.

        Args:
            symbols: Tickers to include (e.g. ``["NVDA", "AMD"]``).
            depth: ``minimal`` | ``standard`` | ``deep``.
            modules: Comma list to restrict sections (e.g. ``"regime,tickers"``).
            since: ISO date/datetime — adds a ``diff`` of what changed since.
            citations: Wrap fields with ``{value, source, as_of}`` provenance.
            corpus_q: Optional corpus search folded into the context.
            debug: Include server-side assembly timings per phase.
        """
        params: dict[str, Any] = {"depth": depth}
        if symbols:
            params["symbols"] = ",".join(symbols)
        if modules:
            params["modules"] = modules
        if since:
            params["since"] = since
        if citations:
            params["citations"] = "true"
        if corpus_q:
            params["corpus_q"] = corpus_q
        if debug:
            params["debug"] = "true"
        return self._request("GET", "/agent/context", params=params)

    def ticker(self, symbol: str) -> dict:
        """Everything on one symbol: quote, technicals, fundamentals, news,
        earnings, insiders — plus ``missing_sections`` when data is absent."""
        return self._request("GET", f"/ticker/{symbol.upper()}")

    def search(self, query: str) -> dict:
        """Full-text search over the live document corpus (Fed, SEC, press)."""
        return self._request("GET", "/search", params={"q": query})

    def read(self, url: str) -> dict:
        """Fetch and extract a single article/document as clean text."""
        return self._request("GET", "/read", params={"url": url})

    # -- agent sessions & guard -----------------------------------------
    def create_session(
        self, symbols: list[str], *, depth: str = "standard",
        modules: str | None = None,
    ) -> dict:
        """Create a grounding session: versioned context your agent can
        refresh and validate LLM output against."""
        body: dict[str, Any] = {"symbols": symbols, "depth": depth}
        if modules:
            body["modules"] = modules
        return self._request("POST", "/agent/session", json=body)

    def refresh_session(self, session_id: str) -> dict:
        """Refresh a session's context (returns the diff since last version)."""
        return self._request("GET", f"/agent/session/{session_id}/refresh")

    def guard_validate(
        self, llm_output: str, *, session_id: str | None = None,
        context: dict | None = None,
    ) -> dict:
        """Check an LLM sentence against real data: numbers not present in
        the grounded context are flagged/blocked (anti-hallucination)."""
        body: dict[str, Any] = {"llm_output": llm_output}
        if session_id:
            body["session_id"] = session_id
        if context:
            body["context"] = context
        return self._request("POST", "/guard/validate", json=body)

    # -- alerts, briefs, research ---------------------------------------
    def register_webhook(self, url: str, events: list[str]) -> dict:
        """Subscribe to events (e.g. regime change) via webhook POSTs."""
        return self._request("POST", "/webhooks", json={"url": url, "events": events})

    def set_watchlist(self, symbols: list[str], *, email: str = "",
                      webhook_url: str = "") -> dict:
        """Save a watchlist for the personal morning brief (email/webhook)."""
        body: dict[str, Any] = {"symbols": symbols}
        if email:
            body["email"] = email
        if webhook_url:
            body["webhook_url"] = webhook_url
        return self._request("POST", "/brief/watchlist", json=body)

    def personal_brief(self, symbols: list[str] | None = None) -> dict:
        """Render the personal brief for a watchlist (paid plans)."""
        params: dict[str, Any] = {}
        if symbols:
            params["symbols"] = ",".join(symbols)
        return self._request("GET", "/brief/personal", params=params)

    def pricing_plans(self) -> dict:
        """Machine-readable plans/quotas."""
        return self._request("GET", "/pricing/plans")

    def regime_history(self, days: int = 365) -> dict:
        """Historical regime labels (research helper)."""
        return self._request("GET", "/research/regime-history", params={"days": days})
