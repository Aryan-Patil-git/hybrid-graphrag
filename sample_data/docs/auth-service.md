# auth-service

## Overview

auth-service is the central authentication and session service for the platform.
auth-service calls token-service to validate and refresh session tokens.
auth-service depends on session-store to persist active sessions.
gateway routes requests to auth-service for every authenticated API call.

## Endpoints

auth-service exposes POST /v1/auth/validate to verify a session token.
auth-service exposes POST /v1/auth/login to issue a new session token.
auth-service exposes POST /v1/auth/logout to revoke the current session.

## Dependencies

auth-service calls token-service with a 2000 ms timeout; a slow response is treated as an upstream failure.
auth-service queries session-store for session metadata on each validation.
auth-service depends on redis-cache for rate-limit counters.

## Error handling

auth-service returns ERR_AUTH_401 when a session token is missing or malformed.
auth-service returns ERR_AUTH_429 when the per-client rate limit of 100 requests per minute is exceeded.
auth-service returns ERR_AUTH_503 when token-service does not respond within the 2000 ms deadline.
ERR_AUTH_503 is returned by auth-service when token-service emits ERR_TOKEN_TIMEOUT.

## Failure cascade

ERR_TOKEN_TIMEOUT propagates to auth-service as ERR_AUTH_503.
ERR_AUTH_503 causes ERR_GATEWAY_502 in gateway because the upstream call failed.
ERR_AUTH_503 causes ERR_CHECKOUT_500 in checkout-service because checkout cannot verify the caller.

## Operational notes

auth-service retries token-service at most 2 times with a 100 ms backoff before returning ERR_AUTH_503.
Failures are logged with request_id and the upstream service name, so every ERR_AUTH_503 log line can be traced to the failing dependency.
