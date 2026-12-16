from pydantic import BaseModel
from uuid import UUID
from datetime import datetime
from typing import Optional

class ReportResponse(BaseModel):
    id: UUID
    user_id: UUID
    # None once the upload has been extracted and the bytes deleted, which
    # is the normal state. Kept in the response because older rows still
    # carry a path, not because a client should do anything with it.
    file_url: Optional[str] = None
    file_type: str
    uploaded_at: datetime
    page_count: Optional[int] = None
    extracted_at: Optional[datetime] = None
    
    class Config:
        from_attributes = True
