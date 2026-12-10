"""
Mint an API token for the MCP server without going through the web app.

Run: python scripts/mint_token.py <email> [--name "Claude Desktop"]

The plaintext is printed once. It is not stored and cannot be recovered;
losing it means revoking the token and minting another.

Printing a credential to a terminal puts it in your shell history file and in
any scrollback the terminal keeps. That is an acceptable trade for a local
development credential over synthetic data, and a bad habit to carry to a
real one. POST /api/v1/tokens is the path that does not touch a terminal.
"""
import argparse
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import select

from app.core.api_tokens import create_token
from app.db.models import User
from app.db.session import async_session_maker, engine


async def mint(email: str, name: str) -> int:
    async with async_session_maker() as db:
        result = await db.execute(select(User).where(User.email == email))
        user = result.scalars().first()
        if user is None:
            print(f"No user with email {email!r}.", file=sys.stderr)
            return 1

        _row, plaintext = await create_token(db, user, name)

    print(f"Token for {email} ({name}):")
    print()
    print(f"    {plaintext}")
    print()
    print("Add it to your MCP client's configuration, for example in")
    print("claude_desktop_config.json:")
    print()
    print('    "careai": {')
    print('      "command": "python",')
    print('      "args": ["-m", "app.mcp"],')
    print(f'      "cwd": "{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}",')
    print('      "env": { "CAREAI_API_TOKEN": "<the token above>" }')
    print('    }')
    print()
    print("Shown once. Revoke with DELETE /api/v1/tokens/{id}.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("email", help="The user to mint a token for.")
    parser.add_argument("--name", default="mint_token.py",
                        help="Label for the token, shown when listing them.")
    args = parser.parse_args()

    try:
        return asyncio.run(mint(args.email, args.name))
    finally:
        asyncio.run(engine.dispose())


if __name__ == "__main__":
    raise SystemExit(main())
