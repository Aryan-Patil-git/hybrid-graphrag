# gateway

## Overview

gateway is the public API gateway and edge router for the platform.
gateway routes requests to auth-service and checkout-service.
gateway calls auth-service to authenticate every request before forwarding it downstream.
gateway depends on redis-cache for distributed rate-limit counters.

## Endpoints

gateway exposes POST /v1/checkout to start a checkout flow.
gateway exposes POST /v1/auth/validate as a pass-through to auth-service.
gateway exposes GET /v1/health for liveness checks.

## Error handling

gateway returns ERR_GATEWAY_502 when auth-service returns a 5xx response or closes the connection.
gateway returns ERR_GATEWAY_504 when checkout-service exceeds the 10 second gateway timeout.
gateway returns ERR_GATEWAY_429 when a client exceeds 100 requests per minute.
ERR_GATEWAY_502 is returned by gateway when auth-service emits ERR_AUTH_503.
ERR_GATEWAY_504 is returned by gateway when checkout-service times out because payment-service emits ERR_PAYMENT_TIMEOUT.
gateway returns Retry-After headers with every ERR_GATEWAY_429 response.

## Failure cascade

ERR_AUTH_429 causes ERR_GATEWAY_429 in gateway when auth-service rate-limits the client.
ERR_AUTH_503 causes ERR_GATEWAY_502 in gateway.
ERR_PAYMENT_TIMEOUT causes ERR_GATEWAY_504 in gateway.

## Client guidance

Clients should retry ERR_GATEWAY_502 and ERR_GATEWAY_504 with exponential backoff and jitter.
Clients must not retry ERR_GATEWAY_429 until the Retry-After interval has elapsed.
