# token-service

## Overview

token-service issues, validates and refreshes signed session tokens for auth-service.
token-service depends on redis-cache to store token revocation lists and session lookups.
token-service depends on postgres as its durable token registry.
auth-service calls token-service for every token validation.

## Endpoints

token-service exposes POST /v1/token/validate to validate a signed token.
token-service exposes POST /v1/token/refresh to rotate an expiring token.
token-service exposes POST /v1/token/revoke to revoke a token family.

## Timeouts and retries

token-service waits at most 800 ms for redis-cache before aborting a lookup.
token-service retries a failed redis-cache GET 3 times with exponential backoff (50 ms, 100 ms, 200 ms).

## Error handling

token-service emits ERR_TOKEN_TIMEOUT when redis-cache does not respond within 800 ms.
ERR_TOKEN_TIMEOUT is emitted by token-service after the retries are exhausted.
token-service returns ERR_TOKEN_INVALID when a token signature cannot be verified.

## Failure cascade

ERR_REDIS_OOM causes ERR_TOKEN_TIMEOUT in token-service.
ERR_REDIS_OOM triggers a reconnect storm and leads to ERR_TOKEN_TIMEOUT inside token-service.
ERR_TOKEN_TIMEOUT propagates to auth-service as ERR_AUTH_503.
