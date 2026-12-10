import asyncio
import sys
import os

# Ensure the app folder is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.db.session import engine
from app.db.base_class import Base
# Import the models so Base knows about them. Importing the module is what
# registers every table on Base.metadata, so the names listed here are
# documentation rather than the mechanism - which is why this list had gone
# stale (it predates EmergencyContact, Medication and AgentLog, all of which
# were created anyway).
from app.db.models import (  # noqa: F401
    User, Report, HealthMetric, EmergencyContact, Medication, AgentLog,
    ApiToken, Alert,
)

async def init_tables():
    async with engine.begin() as conn:
        print("Creating tables...")
        await conn.run_sync(Base.metadata.create_all)
        print("Tables created successfully!")
    await engine.dispose()

if __name__ == "__main__":
    asyncio.run(init_tables())
