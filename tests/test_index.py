#!/usr/bin/env python3
"""Test script to reproduce the indexing error"""
import asyncio
import httpx

async def test_indexing():
    """Test document indexing endpoint"""
    async with httpx.AsyncClient() as client:
        try:
            # Test health first
            health = await client.get("http://localhost:8001/health", timeout=10.0)
            print(f"Health check: {health.status_code} - {health.json()}")

            # Try to index a simple document
            response = await client.post(
                "http://localhost:8001/documents",
                json={
                    "title": "test_doc",
                    "content": "This is a test document for debugging."
                },
                timeout=120.0
            )

            print(f"\nStatus: {response.status_code}")
            print(f"Response: {response.text}")

            if response.status_code == 200:
                print("\n✓ Success!")
                print(response.json())
            else:
                print(f"\n✗ Error {response.status_code}")

        except Exception as e:
            print(f"Exception: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_indexing())
