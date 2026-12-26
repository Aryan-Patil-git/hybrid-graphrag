# redis-cache

## Overview

redis-cache is a single-node Redis 7 cache shared by token-service and auth-service.
redis-cache stores rate-limit counters, token revocation lists and session lookups in memory.
token-service depends on redis-cache for low-latency token lookups.

## Capacity and eviction

redis-cache is configured with a 512 MB memory limit and the allkeys-lru eviction policy.
When memory usage reaches maxmemory, redis-cache evicts least-recently-used keys and logs a warning.
redis-cache rejects writes with ERR_REDIS_OOM once memory is exhausted and no evictable keys remain.
redis-cache returns ERR_REDIS_CONN when a client connection is reset or times out.

## Failure cascade

ERR_REDIS_OOM causes ERR_TOKEN_TIMEOUT in token-service because token lookups cannot complete.
When the outage outlasts the token-service retry budget, callers ultimately observe ERR_AUTH_503.

## Remediation

Increase the maxmemory limit to 1 GB or move session lookups to session-store.
Restarting redis-cache clears the eviction pressure but loses rate-limit counters.
