from collections.abc import AsyncIterator

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession


def get_session_dependency(*, commit: bool = False):
    async def dependency(request: Request) -> AsyncIterator[AsyncSession]:
        async with request.app.state.session_factory() as session:
            yield session
            if commit:
                await session.commit()

    return dependency
