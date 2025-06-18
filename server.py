# server.py

import os
import json
import asyncio
from queue import Queue, Empty

from fastapi import FastAPI, WebSocket, UploadFile, File, Response, status
from fastapi.middleware.cors import CORSMiddleware
import random

from page_turner.convert_to_npz import convert_to_npz

import wave
import pyaudio
import numpy as np
from datetime import datetime
from page_turner.realtime import RealTimeScoreAudioPrediction
import page_turner.global_queue as global_queue
from pydantic import BaseModel
import base64
import uuid
from fastapi import Body, HTTPException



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
    "score": None,
    "orig_score": None
}

class UploadPdfRequest(BaseModel):
    binary: str  # 클라이언트에서 보낸 Base64 문자열

@app.post("/upload_pdf")
async def upload_pdf(req: UploadPdfRequest = Body(...)):
    try:
        # 1) Base64 문자열 디코딩
        pdf_bytes = base64.b64decode(req.binary)
    except Exception:
        raise HTTPException(status_code=400, detail="Base64 디코딩 실패")

    os.makedirs("scores", exist_ok=True)
    filename = f"{uuid.uuid4()}.pdf"
    dest_pdf = os.path.join("scores", filename)
    with open(dest_pdf, "wb") as f:
        f.write(pdf_bytes)

    score, orig_score = convert_to_npz(dest_pdf)
    
    uploaded_score["score"] = score
    uploaded_score["orig_score"]  = orig_score

    return {"status": "uploaded"}


#score_path_test, score_orig_size_test = convert_to_npz('/home/aisec/junseo/lab/page_turner/fur_elise_split.pdf')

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
            score_path=uploaded_score["score"], #'/home/aisec/junseo/lab/page_turner/fur_elise_split.npz', #score_path_test, # uploaded_score["score_path"]
            n_pages=0,  # 고정값 또는 외부에서 설정
        )
        global_queue.predictor_thread.start()
        print("tracking_started")

        async def send_coords():
            print("📡 좌표 전송 코루틴 시작됨")
            try:
                while True:
                    try:
                        print(global_queue.coord_queue.queue)
                        x1, y1, x2, y2, page_number = global_queue.coord_queue.get(timeout=0.5)
                        print(f"📍 좌표 전송 중: ({x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f}, {page_number:.2f})")
                        orig_x, orig_y = uploaded_score["orig_score"][page_number]
                        # resized_x1 = x1 * orig_x / (835)
                        # resized_y1 = y1 * orig_y / (1181)
                        # resized_x2 = x2 * orig_x / (835)
                        # resized_y2 = y2 * orig_y / (1181)
                        print("페이지 수 : ", int(page_number), " | ", float(round(x1 / 835, 2)), float(round(y1 / 1181, 2)) + float(round(page_number,2)), float(round(x2 / 835, 2)), float(round(y2 / 1181, 2)) + float(round(page_number,2)), "prediction 좌표 출력")  # 좌표 변환 해야함

                        # 0 ~ 1 값으로 보내기.
                        await ws.send_text(json.dumps({
                            "x1": float(round(x1 / 835, 2)),
                            "y1": float(round(y1 / 1181, 2)) + float(round(page_number,2)),
                            "x2": float(round(x2 / 835, 2)),
                            "y2": float(round(y2 / 1181, 2)) + float(round(page_number,2)),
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
            global_queue.predictor_thread.join(timeout=1.0)
        if send_task:
            send_task.cancel()
            await asyncio.sleep(0)
        await ws.close()


# # 오디오 설정
# SAMPLE_RATE = 22050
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
                print(f"[{now}] 수신된 audio frame 길이: {pcm_np.shape[0]}")
                #global_queue.predictor_thread.add_audio_frame(pcm_np)
                global_queue.audio_queue.put(pcm_np)
            else:
                print("처리 오류임")

    except Exception as e:
        print("WebSocket 종료:", e)

    finally:
        if ws.application_state.name != "DISCONNECTED":
            await ws.close()


