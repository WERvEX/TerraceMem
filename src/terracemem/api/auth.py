"""Optional API key authentication and tenant-boundary enforcement helpers."""

from __future__ import annotations

import hmac
from collections.abc import Mapping
from dataclasses import dataclass

from fastapi import HTTPException, Request


@dataclass(frozen=True)
class AuthPrincipal:
    """Authenticated API caller and optional tenant restriction."""

    key_id: str
    allowed_tenant: str | None


def parse_api_keys(raw: str) -> dict[str, str | None]:
    """Parse comma-separated ``key`` or ``key:tenant_id`` (``*`` = all tenants) specs."""
    parsed: dict[str, str | None] = {}
    for entry in raw.split(","):
        item = entry.strip()
        if not item:
            continue
        if ":" in item:
            key, scope = item.rsplit(":", 1)
            clean_key = key.strip()
            clean_scope = scope.strip()
            if not clean_key:
                continue
            parsed[clean_key] = None if clean_scope in ("", "*") else clean_scope
        else:
            parsed[item] = None
    return parsed


def extract_api_key(headers: Mapping[str, str]) -> str | None:
    """Extract an API key from ``X-API-Key`` or ``Authorization: Bearer <token>``."""
    lowered = {k.lower(): v for k, v in headers.items()}
    direct = lowered.get("x-api-key", "").strip()
    if direct:
        return direct
    auth_header = lowered.get("authorization", "").strip()
    if auth_header:
        parts = auth_header.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1].strip()
            if token:
                return token
    return None


def verify_api_key(
    candidate: str | None,
    key_map: Mapping[str, str | None],
) -> AuthPrincipal | None:
    """Constant-time verification of a candidate API key against configured keys."""
    if not candidate or not key_map:
        return None
    matched: AuthPrincipal | None = None
    for idx, (configured_key, allowed_tenant) in enumerate(key_map.items()):
        if hmac.compare_digest(candidate, configured_key) and matched is None:
            matched = AuthPrincipal(key_id=f"key_{idx}", allowed_tenant=allowed_tenant)
    return matched


def enforce_tenant(
    request: Request,
    requested_tenant: str | None,
    *,
    allow_none: bool = False,
) -> str | None:
    """Ensure a tenant-scoped API key cannot access another tenant's resources."""
    principal: AuthPrincipal | None = getattr(request.state, "auth_principal", None)
    if principal is None or principal.allowed_tenant is None:
        return requested_tenant
    if requested_tenant is None and allow_none:
        return principal.allowed_tenant
    if requested_tenant != principal.allowed_tenant:
        raise HTTPException(
            status_code=403,
            detail=f"API key is restricted to tenant '{principal.allowed_tenant}'",
        )
    return principal.allowed_tenant


def resolve_tenant(request: Request, requested_tenant: str) -> str:
    """Typed non-optional wrapper around :func:`enforce_tenant`."""
    resolved = enforce_tenant(request, requested_tenant, allow_none=False)
    return requested_tenant if resolved is None else resolved
