# helix-python

Official Python SDK for [Helix](https://helixread.com) — market grounding for AI agents.

## Install

```bash
pip install helix-python
```

Grab a free API key (250 requests/day, no card) at [helixread.com](https://helixread.com).

## Quickstart

```python
from helix import HelixClient

hx = HelixClient(api_key="hx_...", base_url="https://helixread.com")
ctx = hx.get_context(["NVDA", "AMD"], depth="deep", citations=True)
print(ctx["regime"], ctx.get("peers"))
```

## Features (v0.2.0)

- `get_context()` — depth, modules, since-diff, citations
- `create_session()` / `refresh_session()` — versioned grounding
- `guard_validate()` — Helix Guard anti-hallucination
- `register_webhook()`, `set_watchlist()`, `personal_brief()`
- `regime_history()` — Research API tier

## Starter agents

Download agent zips from [helixread.com/agents](https://helixread.com/agents) (free API key required).

## Docs

- API reference: https://helixread.com/developers
- OpenAPI: https://helixread.com/docs