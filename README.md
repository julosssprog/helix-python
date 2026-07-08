# helix-python

Official Python SDK for [Helix](https://helixread.com) — market grounding for AI agents.

## Install

```bash
pip install helix-python
```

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

Open-source templates: [github.com/julosssprog/helix-agents](https://github.com/julosssprog/helix-agents)

```bash
git clone https://github.com/julosssprog/helix-agents.git
export HELIX_API_KEY=hx_...
python helix-agents/regime-sentinel/run.py
```

## Docs

- API reference: https://helixread.com/developers
- OpenAPI: https://helixread.com/docs