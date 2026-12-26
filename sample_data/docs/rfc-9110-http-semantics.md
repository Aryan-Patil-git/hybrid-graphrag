# RFC 9110 Excerpt: HTTP Semantics for Unavailable Services

Status: Informational excerpt for the platform error-handling guide.

1. Introduction

This excerpt summarizes the HTTP status codes that gateway, auth-service and checkout-service use when an upstream dependency fails.
A client receiving a 5xx response should treat the request as potentially retryable, while a 4xx response indicates a client-side problem.

2. HTTP Status Codes

2.1. 503 Service Unavailable

The 503 (Service Unavailable) status code indicates that the server is currently unable to handle the request due to a temporary overload or scheduled maintenance.
A 503 (Service Unavailable) response is retryable after a backoff interval.
gateway maps an upstream ERR_AUTH_503 from auth-service to a 503 (Service Unavailable) response for external clients.

2.2. 502 Bad Gateway

The 502 (Bad Gateway) status code indicates that the server, while acting as a gateway or proxy, received an invalid response from an upstream server.
gateway returns HTTP 502 to clients when auth-service closes the connection before sending a response.

2.3. 504 Gateway Timeout

The 504 (Gateway Timeout) status code indicates that the server did not receive a timely response from an upstream server.
checkout-service and gateway return HTTP 504 when payment-service exceeds its 5000 ms deadline.

2.4. 429 Too Many Requests

The 429 (Too Many Requests) status code indicates that the client has sent too many requests in a given amount of time.
A 429 (Too Many Requests) response includes a Retry-After header that tells the client how long to wait before retrying.

3. Retry-After

The Retry-After header field indicates how long a client should wait before making a follow-up request.
When Retry-After is sent with a 503 (Service Unavailable) response, the value is the number of seconds to delay.
When Retry-After is sent with a 429 (Too Many Requests) response, the value may be an HTTP-date instead of a number of seconds.
gateway returns Retry-After headers with every ERR_GATEWAY_429 response so clients can honor the backoff interval.

4. Idempotency

The PUT, DELETE and GET methods are idempotent; repeating them has the same effect as a single request.
The POST method is neither safe nor idempotent, so clients should not automatically retry POST /v1/checkout after a 504 (Gateway Timeout) response without an idempotency key.
Clients should retry idempotent GET /v1/checkout/{order_id} requests after a 503 (Service Unavailable) response with exponential backoff and jitter.

5. Security Considerations

Error responses must not leak internal service names, stack traces or upstream error codes such as ERR_AUTH_503 to untrusted clients.
