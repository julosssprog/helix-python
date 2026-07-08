"""Official Helix Python SDK — market grounding for AI agents."""
from __future__ import annotations

import time
from typing import Any

import requests


class HelixError(Exception):
    pass


class HelixClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://helixread.com",
        timeout: int = 30,
        max_retries: int = 3,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._session = requests.Session()
        self._session.headers["X-API-Key"] = api_key

    def _request(self, method: str, path: str, **kwargs) -> Any:
        url = f"{self.base_url}{path}"
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                r = self._session.request(method, url, timeout=self.timeout, **kwargs)
                if r.status_code == 429:
                    wait = int(r.headers.get("Retry-After", 2 ** attempt))
                    time.sleep(min(wait, 60))
                    continue
                if r.status_code >= 400:
                    raise HelixError(f"{r.status_code}: {r.text[:500]}")
                return r.json()
            except requests.RequestException as e:
                last_err = e
                time.sleep(2 ** attempt)
        raise HelixError(str(last_err))

    def health(self) -> dict:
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
    ) -> dict:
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
        return self._request("GET", "/agent/context", params=params)

    def ticker(self, symbol: str) -> dict:
        return self._request("GET", f"/ticker/{symbol.upper()}")

    def search(self, query: str) -> dict:
        return self._request("GET", "/search", params={"q": query})

    def read(self, url: str) -> dict:
        return self._request("GET", "/read", params={"url": url})

    def create_session(
        self, symbols: list[str], *, depth: str = "standard", modules: str | None = None,
    ) -> dict:
        body = {"symbols": symbols, "depth": depth}
        if modules:
            body["modules"] = modules
        return self._request("POST", "/agent/session", json=body)

    def refresh_session(self, session_id: str) -> dict:
        return self._request("GET", f"/agent/session/{session_id}/refresh")

    def guard_validate(self, llm_output: str, *, session_id: str | None = None, context: dict | None = None) -> dict:
        body: dict[str, Any] = {"llm_output": llm_output}
        if session_id:
            body["session_id"] = session_id
        if context:
            body["context"] = context
        return self._request("POST", "/guard/validate", json=body)

    def register_webhook(self, url: str, events: list[str]) -> dict:
        return self._request("POST", "/webhooks", json={"url": url, "events": events})

    def set_watchlist(self, symbols: list[str], *, email: str = "", webhook_url: str = "") -> dict:
        body: dict = {"symbols": symbols}
        if email:
            body["email"] = email
        if webhook_url:
            body["webhook_url"] = webhook_url
        return self._request("POST", "/brief/watchlist", json=body)

    def personal_brief(self, symbols: list[str] | None = None) -> dict:
        params = {}
        if symbols:
            params["symbols"] = ",".join(symbols)
        return self._request("GET", "/brief/personal", params=params)

    def pricing_plans(self) -> dict:
        return self._request("GET", "/pricing/plans")

    def regime_history(self, days: int = 365) -> dict:
        return self._request("GET", "/research/regime-history", params={"days": days})