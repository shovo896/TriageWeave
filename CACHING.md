# Three-layer response caching

Run `./run_api.ps1`; use http://127.0.0.1:8000/docs to submit tickets.
Inspect http://127.0.0.1:8000/api/v1/cache for counts and settings.

1. **Memory LRU:** up to 256 recent responses, default freshness one hour.
2. **SQLite:** up to 2,048 cached generations, survives API restart, same freshness.
3. **Recent response history:** exact-match snapshots associated with triage logs.
   If layers 1–2 miss, a matching generation less than 24 hours old can be served
   immediately with `stale: true`. One deduplicated refresh is queued in the
   background. Older responses trigger a new generation instead.

Layers 2 and 3 are separate lookup sources in the existing SQLite database;
Redis or a separate server is not required. Layer 3 starts with responses saved
after installing this feature; older logs without a generation snapshot are not
silently treated as valid cached results. History belongs to the retained request
audit and is not capped by the 2,048-entry response-cache limit.

Keys preserve case, numbers, punctuation and internal whitespace; only outer
whitespace is trimmed. Similar tickets are not assumed equivalent. Model path,
variant, local model/config file timestamps, prompt and relevant inference
settings identify each cache namespace. A model/prompt configuration change
therefore cannot accidentally reuse another model's responses.

The expensive **Qwen generation** is cached. On every hit, the small student runs
again with its current weights, using the original teacher result as fallback.
Thus sleep or online learning immediately affects eligible student labels without
invalidating all cached generations. The summary always comes from Qwen.
These are pseudo-label learners: cached or replayed mistakes can remain mistakes.

Hits and refreshes do not increment the number of learned examples. Simultaneous
identical cache misses generate and learn once. Each HTTP request still receives
its own new SQLite `log_id`; cache data does not contain an old request ID.
Malformed generations and failed online updates are not inserted into the cache.

Response metadata:

- `cache.hit`, `cache.layer`: `memory`, `sqlite`, `history`, or `miss`.
- `cache.stale`, `age_seconds`, `refresh_queued`: history freshness/refresh state.
- `cache.original_generation_latency_ms`: original Qwen generation duration.
- `response_time_ms`: server processing including caching, inference and logging.
- On hits, `tokens_generated` and `tokens_per_sec` are zero; `latency_ms` is cache
  serving time including current student inference. On misses, existing Qwen
  generation timing is retained. Client network time is additional.
- `continual_learning.prediction_revision`: student update revision used for labels.

Repeated hits never extend a generation's original timestamp. Background refresh
uses no learning and has a queue limit of 32. Invalid refreshes leave the older
entry until its hard expiry. A cold request can wait for an already-running model
generation; hits bypass that generation lock. Cache failures fall back to model
generation; core database logging errors still cause a failed API request.

Settings: `CACHE_TTL_SECONDS=3600`, `CACHE_STALE_SECONDS=86400`. TTL must be positive
and at most the history window. The background worker is managed by FastAPI's
lifespan. Use one API worker, as required by the continual-learning checkpoint.
