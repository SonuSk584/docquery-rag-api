from fastapi import APIRouter

from app.api.deps import ChatTenantDep, ContainerDep
from app.schemas.api import ChatRequest, ChatResponse

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
async def chat(
    request: ChatRequest, container: ContainerDep, tenant: ChatTenantDep
) -> ChatResponse:
    return await container.chat.handle(
        tenant, request.session_id, request.message, request.document_ids
    )
