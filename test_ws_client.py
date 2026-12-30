import asyncio
import json
import numpy as np
import websockets
from faster_whisper.audio import decode_audio

WS_URL = "ws://localhost:8000/ws/stt?lang=hi"
AUDIO_FILE = "test_audio.mp3"


async def main():
    audio = decode_audio(AUDIO_FILE, sampling_rate=16000)
    pcm16 = (audio * 32768.0).astype(np.int16).tobytes()

    # Send in 100ms network packets (server internally 32ms frames me todta hai)
    packet_bytes = int(16000 * 0.1) * 2

    async with websockets.connect(WS_URL) as ws:
        print(f"Connected to {WS_URL}")
        for i in range(0, len(pcm16), packet_bytes):
            await ws.send(pcm16[i:i + packet_bytes])
            await asyncio.sleep(0.05)  # simulate real-time streaming

        # Add 1 second silence to flush final speech segment
        silence = b"\x00" * (int(16000 * 1.0) * 2)
        await ws.send(silence)
        await ws.send("END")

        while True:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=15)
                print("\n--- SERVER RESPONSE ---")
                print(json.dumps(json.loads(msg), ensure_ascii=False, indent=2))
            except Exception:
                break


if __name__ == "__main__":
    asyncio.run(main())