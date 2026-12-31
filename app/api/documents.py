from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, UploadFile

from app.api.deps import ContainerDep, UploadTenantDep
from app.core.errors import FileTooLargeError
from app.schemas.api import ChunkingStrategy, DocumentOut

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


@router.post("", response_model=DocumentOut, status_code=201)
async def upload_document(
    container: ContainerDep,
    tenant: UploadTenantDep,
    file: Annotated[UploadFile, File()],
    strategy: Annotated[ChunkingStrategy, Form()] = ChunkingStrategy.RECURSIVE,
) -> DocumentOut:
    limit = container.settings.max_upload_bytes
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise FileTooLargeError(f"File exceeds {limit} bytes.")
    filename = Path(file.filename or "upload").name[-255:]
    document = await container.ingestion.ingest(tenant, filename, data, strategy)
    return DocumentOut.model_validate(document)
