import asyncio
import websockets
import json

async def test_ws():
    uri = "ws://210.117.175.69:4080/ws"
    async with websockets.connect(uri) as ws:
        await ws.send(json.dumps({"cmd": "start", "n_pages": 0}))
        while True:
            msg = await ws.recv()
            print("RECV:", msg)

asyncio.run(test_ws())
