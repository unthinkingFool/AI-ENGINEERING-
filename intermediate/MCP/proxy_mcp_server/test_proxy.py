
import asyncio
import logging
import traceback
from fastmcp import Client

logging.basicConfig(level=logging.DEBUG)

async def main():
    url = "https://difficult-orange-finch.fastmcp.app/mcp"

    try:
        async with Client(url) as client:
            print("Connected!")

            tools = await client.list_tools()
            print("Tools:", tools)

    except Exception as e:
        print("\n--- ERROR DETAILS ---")
        print("Type:", type(e).__name__)
        print("Repr:", repr(e))
        print("Attributes:", vars(e))

        if hasattr(e, "error"):
            print("MCP error:", e.error)

        traceback.print_exc()

asyncio.run(main())
