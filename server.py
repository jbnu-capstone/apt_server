# server.py

import os
import json
import asyncio
from queue import Queue, Empty

from fastapi import FastAPI, WebSocket, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import random

from page_turner.convert_to_npz import convert_to_npz

import wave
import pyaudio
import numpy as np
from datetime import datetime
from page_turner.realtime_test import RealTimeScoreAudioPrediction
import page_turner.global_queue as global_queue




app = FastAPI()

# CORS 설정 (필요한 경우)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Flutter 앱에서 접속 가능하도록 허용
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

uploaded_score = {
    "score_path": None,
    "orig_size": None
}


@app.post("/upload")
async def upload_score(file: UploadFile = File(...)):
    dest_pdf = os.path.join("scores", file.filename)
    os.makedirs("scores", exist_ok=True)
    with open(dest_pdf, "wb") as f:
        f.write(await file.read())

    npz_path, orig_size = convert_to_npz(dest_pdf)
    
    uploaded_score["score_path"] = npz_path
    uploaded_score["orig_size"]  = orig_size

    return {"status": "uploaded"}


score_path_test, score_orig_size_test = convert_to_npz('/home/aisec/junseo/lab/page_turner/fur_elise_split.pdf')

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()

    send_task = None
    # coord_queue = Queue()
    try:
        # predictor_thread 즉시 시작
        if global_queue.predictor_thread and global_queue.predictor_thread.is_alive():
            global_queue.predictor_thread.stop_playing()

        global_queue.predictor_thread = RealTimeScoreAudioPrediction(
            param_path="models/test_model/best_model.pt",
            audio_path=None,
            score_path='/home/aisec/junseo/lab/page_turner/temp.npz',
            # score_orig_size=None,
            n_pages=0,  # 고정값 또는 외부에서 설정
            # coord_queue = global_queue.coord_queue,
        )
        global_queue.predictor_thread.start()
        print("tracking_started")

        async def send_coords():
            print("📡 좌표 전송 코루틴 시작됨")
            try:
                while True:
                    print("!")
                    try:
                        print(global_queue.coord_queue.queue)
                        x1, y1, x2, y2, page_number = global_queue.coord_queue.get(timeout=0.5)
                        print(f"📍 좌표 전송 중: ({x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f})")
                        await ws.send_text(json.dumps({
                            "x1": float(round(x1, 2)),
                            "y1": float(round(y1, 2)),
                            "x2": float(round(x2, 2)),
                            "y2": float(round(y2, 2)),
                            "page_number": float(round(page_number,2)),
                        }))
                    except Empty:
                        print("⌛ 큐에서 좌표 없음 — 대기 중")

                    # 쓰레드 종료 감지
                    if global_queue.predictor_thread and not global_queue.predictor_thread.is_alive():
                        print("⚠️ predictor_thread 종료 감지됨 (좌표 전송 중단)")
                        break

                    await asyncio.sleep(0.05)
            except Exception as e:
                print("🚨 send_coords 최상위 예외:", e)

            finally:
                try:
                    await ws.send_text("coords_streaming_ended")
                    print("✅ coords_streaming_ended 전송 완료")
                except:
                    print("⚠️ coords_streaming_ended 전송 실패")

        send_task = asyncio.create_task(send_coords())

        # 연결 유지를 위한 대기 루프
        while True:
            await asyncio.sleep(1)

    except Exception as e:
        print("WebSocket 연결 종료:", e)

    finally:
        if global_queue.predictor_thread and global_queue.predictor_thread.is_alive():
            global_queue.predictor_thread.stop_playing()
        if send_task:
            send_task.cancel()
            await asyncio.sleep(0)
        await ws.close()


# # 오디오 설정
# SAMPLE_RATE = 44100
# CHANNELS = 1
# SAMPLE_WIDTH = 2  # 16-bit PCM
# FRAME_DURATION = 10  # 5초 단위 저장
# BUFFER_LIMIT = SAMPLE_RATE * SAMPLE_WIDTH * CHANNELS * FRAME_DURATION  # 5초 분량

# audio_buffer = bytearray()
# save_count = 0

@app.websocket("/audio_ws")
async def audio_ws(ws: WebSocket):
    await ws.accept()
    
    try:
        while global_queue.predictor_thread is None or not global_queue.predictor_thread.is_alive():
            print("⏳ predictor_thread 활성화 대기 중...")
            await asyncio.sleep(0.1)
        while True:
            data = await ws.receive_bytes()
            now = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            print(f"[{now}] 🔉 데이터 {len(data)} bytes 수신됨")

            if len(data) == 0:
                continue

            pcm_np = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0

            if global_queue.predictor_thread and global_queue.predictor_thread.is_alive():
                global_queue.predictor_thread.add_audio_frame(pcm_np)
            else:    print("처리 오류임")

    except Exception as e:
        print("WebSocket 종료:", e)

    finally:
        if ws.application_state.name != "DISCONNECTED":
            await ws.close()


