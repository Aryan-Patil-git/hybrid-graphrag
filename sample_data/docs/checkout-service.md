# checkout-service

## Overview

checkout-service owns the checkout workflow: cart validation, payment authorization and order confirmation.
checkout-service calls auth-service to verify the caller's session before every checkout.
checkout-service calls payment-service to charge the customer's card.
checkout-service calls inventory-service to reserve stock for each order item.
checkout-service depends on postgres for durable order storage.
gateway routes requests to checkout-service.

## Endpoints

checkout-service exposes POST /v1/checkout to place an order.
checkout-service exposes GET /v1/checkout/{order_id} to read order status.
checkout-service exposes POST /v1/checkout/{order_id}/cancel to cancel a pending order.

## Error handling

checkout-service returns ERR_CHECKOUT_500 when auth-service returns ERR_AUTH_503 or payment-service returns ERR_PAYMENT_TIMEOUT.
checkout-service returns ERR_CHECKOUT_409 when inventory-service reports insufficient stock.
checkout-service returns ERR_PAYMENT_DECLINED when payment-service declines the card.
ERR_CHECKOUT_500 is returned by checkout-service when auth-service emits ERR_AUTH_503.

## Failure cascade

ERR_AUTH_503 causes ERR_CHECKOUT_500 in checkout-service.
ERR_PAYMENT_TIMEOUT causes ERR_CHECKOUT_500 in checkout-service.
ERR_GATEWAY_502 does not affect checkout-service directly; the failure originates in the checkout-service call to auth-service.

## Timeouts

checkout-service applies a 3000 ms timeout to auth-service and a 5000 ms timeout to payment-service.
