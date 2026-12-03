from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

router = APIRouter(tags=["demo"])
DEMO_PAGE = Path(__file__).parent / "templates" / "index.html"


@router.get("/demo", include_in_schema=False)
async def demo_page():
    return FileResponse(DEMO_PAGE, media_type="text/html")
