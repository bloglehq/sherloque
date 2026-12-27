from fastapi import APIRouter

from . import indexes

router = APIRouter(prefix="/v1")
router.include_router(indexes.router)
