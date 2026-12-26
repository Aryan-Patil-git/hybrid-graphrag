# session-store

## Overview

session-store is a PostgreSQL-backed session database used by auth-service.
session-store persists session metadata, device fingerprints and logout timestamps.
auth-service depends on session-store for durable session records.
session-store returns ERR_SESSION_DB_UNAVAILABLE when the primary database is unreachable.

## Operations

session-store keeps a 30 minute idle timeout for session rows.
session-store replicates to a standby with 1 second asynchronous lag.
