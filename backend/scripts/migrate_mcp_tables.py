"""
Migration: Create api_tokens and alerts tables.

Both back the MCP server (app/mcp/). api_tokens holds the per-user
credentials it authenticates with; alerts records that a HIGH-risk alert was
raised, which nothing persisted before - see app/db/models.py::Alert.

Run: python scripts/migrate_mcp_tables.py
"""
import asyncio
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy import text
from app.core.config import settings


async def migrate():
    print("Running MCP tables migration...")
    engine = create_async_engine(settings.DATABASE_URL)

    async with engine.begin() as conn:
        await conn.execute(text("""
            CREATE TABLE IF NOT EXISTS api_tokens (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                name VARCHAR NOT NULL,
                token_hash VARCHAR(64) NOT NULL UNIQUE,
                prefix VARCHAR(12) NOT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT NOW(),
                last_used_at TIMESTAMP,
                revoked_at TIMESTAMP
            );
        """))
        await conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_api_tokens_user_id "
            "ON api_tokens(user_id);"
        ))
        # Every authenticated MCP call is a lookup by exactly this column.
        # UNIQUE already creates an index on Postgres, so this is belt and
        # braces for a backend where it would not.
        await conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_api_tokens_token_hash "
            "ON api_tokens(token_hash);"
        ))

        await conn.execute(text("""
            CREATE TABLE IF NOT EXISTS alerts (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                report_id UUID REFERENCES reports(id) ON DELETE SET NULL,
                risk_level VARCHAR NOT NULL,
                reason VARCHAR,
                channels VARCHAR,
                delivery VARCHAR NOT NULL DEFAULT 'mock',
                created_at TIMESTAMP NOT NULL DEFAULT NOW()
            );
        """))
        await conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_alerts_user_id ON alerts(user_id);"
        ))
        await conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_alerts_report_id ON alerts(report_id);"
        ))
        # get_latest_alerts orders by created_at DESC within one user.
        await conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_alerts_created_at ON alerts(created_at);"
        ))

    await engine.dispose()
    print("Migration complete: api_tokens and alerts tables ready.")
    print()
    print("ON DELETE SET NULL on alerts.report_id is deliberate: deleting a")
    print("report must not erase the record that its owner was warned.")


if __name__ == "__main__":
    asyncio.run(migrate())
