# payment-service

## Overview

payment-service authorizes and captures card payments for checkout-service.
payment-service calls bank-gateway to authorize every card transaction.
payment-service depends on postgres for the payment ledger.
checkout-service calls payment-service for every checkout.

## Endpoints

payment-service exposes POST /v1/payments/charge to authorize and capture a payment.
payment-service exposes POST /v1/payments/refund to refund a captured payment.
payment-service exposes GET /v1/payments/{payment_id} to read payment status.

## Error handling

payment-service returns ERR_PAYMENT_DECLINED when the issuing bank declines the card.
payment-service returns ERR_PAYMENT_TIMEOUT when bank-gateway does not answer within 5000 ms.
ERR_PAYMENT_TIMEOUT is returned by payment-service when bank-gateway emits ERR_BANK_TIMEOUT.
payment-service returns HTTP 504 to checkout-service whenever bank-gateway times out.

## Failure cascade

ERR_BANK_TIMEOUT causes ERR_PAYMENT_TIMEOUT in payment-service.
ERR_PAYMENT_TIMEOUT causes ERR_GATEWAY_504 in gateway when checkout-service exceeds the gateway timeout.
ERR_PAYMENT_TIMEOUT causes ERR_CHECKOUT_500 in checkout-service.

## Retry policy

payment-service retries bank-gateway once after 250 ms, and payment-service returns ERR_PAYMENT_TIMEOUT if the retry also fails.
payment-service never retries ERR_PAYMENT_DECLINED because declines are terminal.
