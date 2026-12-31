"""Dependency wiring."""

import secrets
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request

from app.core.config import Settings
from app.repositories.database import Database
from app.services.chat import ChatService
from app.services.ingestion import IngestionService
from app.services.rate_limit import RateLimiter


@dataclass
class Container:
    settings: Settings
    db: Database
    ingestion: IngestionService
    chat: ChatService
    limiter: RateLimiter


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


ContainerDep = Annotated[Container, Depends(get_container)]


def get_tenant(container: ContainerDep, x_api_key: Annotated[str | None, Header()] = None) -> str:
    """Map the API key to the tenant that owns the request's data."""
    pairs = [p.strip().split(":", 1) for p in container.settings.api_keys.split(",") if p.strip()]
    if not pairs:
        return "public"
    supplied = (x_api_key or "").encode()
    for tenant, key in pairs:
        if secrets.compare_digest(supplied, key.encode()):
            return tenant
    raise HTTPException(status_code=401, detail="Invalid API key.")


TenantDep = Annotated[str, Depends(get_tenant)]


async def _enforce(
    request: Request, container: Container, tenant: str, scope: str, limit: int
) -> str:
    if limit <= 0:
        return tenant
    client = request.client.host if request.client else "unknown"
    who = tenant if container.settings.api_keys else client
    if wait := await container.limiter.retry_after(f"{scope}:{who}", limit):
        raise HTTPException(
            status_code=429, detail="Too many requests.", headers={"Retry-After": str(wait)}
        )
    return tenant


async def chat_tenant(request: Request, container: ContainerDep, tenant: TenantDep) -> str:
    limit = container.settings.chat_rate_limit
    return await _enforce(request, container, tenant, "chat", limit)


async def upload_tenant(request: Request, container: ContainerDep, tenant: TenantDep) -> str:
    limit = container.settings.upload_rate_limit
    return await _enforce(request, container, tenant, "upload", limit)


ChatTenantDep = Annotated[str, Depends(chat_tenant)]
UploadTenantDep = Annotated[str, Depends(upload_tenant)]
