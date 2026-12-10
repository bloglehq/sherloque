"""Backfill synthetic metadata on public.document for testing metadata filters.

The ConditionalQA documents carry no real metadata, so this derives:
  topic   str   from title keywords (first matching rule wins, else "other")
  length  int   the document's token count (the existing ``len`` column)
  long    bool  length > 2000

Usage: DATABASE_URL=postgresql+asyncpg://... uv run python scratchpad/scripts/backfill_metadata.py
Idempotent: it recomputes every row each run.
"""

import asyncio
import json
import os
import re
from collections import Counter

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import create_async_engine

# Order matters: "Health and Care Worker visa" is immigration, not employment.
TOPIC_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("immigration", ("visa", "visas", "immigration", "settlement", "passport", "citizenship",
                     "asylum", "sponsor", "residence", "refugee", "nationality",
                     "eea", "eu", "travel document")),
    ("driving", ("driving", "driver", "vehicle", "motorcycle", "mot", "licence",
                 "instructor", "car", "cars", "road", "number plates", "bus", "buses", "drivers", "lorry", "lorries",
                 "traffic", "seat belts", "speed", "drink-drive", "vessels")),
    ("tax", ("tax", "vat", "income", "expenses", "paye", "self assessment", "duty")),
    ("benefits", ("benefit", "benefits", "allowance", "pension", "credit", "support",
                  "disability", "carer", "payment", "payments", "compensation",
                  "pensions", "disabled", "bonus", "financial help", "savings")),
    ("employment", ("employer", "employers", "employee", "worker", "workers", "work",
                    "working", "employment", "wage", "redundancy", "statutory",
                    "parental", "maternity", "paternity", "leave", "apprenticeship",
                    "apprentice", "payroll", "industrial action", "strikes", "dismissal", "dismissing", "holiday entitlement")),
    ("housing", ("property", "land", "home", "housing", "rent", "council",
                 "planning", "tenant", "landlord", "mortgage", "renting",
                 "landlords", "building", "flooding", "deposit")),
    ("business", ("business", "company", "limited", "trade", "trademark",
                  "partnership", "registration")),
    ("legal", ("appeal", "tribunal", "court", "decision", "will", "probate",
               "guardian", "deed poll", "jury", "sentences", "attorney",
               "solicitor", "election", "death", "law", "prison", "probation", "crime")),
    ("education", ("school", "student", "university", "education", "childcare")),
]


def topic_for(title: str) -> str:
    lowered = title.lower()
    for topic, keywords in TOPIC_RULES:
        if any(re.search(rf"\b{re.escape(k)}\b", lowered) for k in keywords):
            return topic
    return "other"


async def main() -> None:
    engine = create_async_engine(os.environ["DATABASE_URL"])
    async with engine.begin() as conn:
        rows = (await conn.execute(text("SELECT _id, title, len FROM public.document"))).all()
        updates = [
            {"id": _id, "metadata": {"topic": topic_for(title or ""), "length": length,
                                     "long": length > 2000}}
            for _id, title, length in rows
        ]
        await conn.execute(
            text("UPDATE public.document SET metadata = :metadata WHERE _id = :id")
            .bindparams(bindparam("metadata", type_=JSONB)),
            updates,
        )
    await engine.dispose()

    counts = Counter(u["metadata"]["topic"] for u in updates)
    print(f"updated {len(updates)} documents")
    print(json.dumps(dict(counts.most_common()), indent=2))


if __name__ == "__main__":
    asyncio.run(main())
