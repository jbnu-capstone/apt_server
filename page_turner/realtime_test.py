import copy
from queue import Queue, Empty
import cv2
import serial
import torch
import threading

import matplotlib.cm as cm
import numpy as np

from collections import deque
from cyolo_score_following.models.yolo import load_pretrained_model
from cyolo_score_following.utils.data_utils import SAMPLE_RATE, FPS, FRAME_SIZE, HOP_SIZE
from cyolo_score_following.utils.general import xywh2xyxy
from cyolo_score_following.utils.video_utils import plot_box, create_video

from page_turner.config import *
from page_turner.image_stream import ImageStream
import time
from page_turner.global_queue import coord_queue

class RealTimeScoreAudioPrediction(threading.Thread):

    def __init__(self, param_path, audio_path=None, score_path=None, original_score_path=None, n_pages=None, score_fraction=0.5, external_audio_stream=None):
        threading.Thread.__init__(self)

        self.audio_path = audio_path
        self.score_path = score_path
        self.org_scores, self.score, self.pad, self.scale_factor = [None] * 4

        self.score_img, self.spec_img = None, None
        self.previous_prediction = None

        self.audio_stream = external_audio_stream  # 외부에서 주입된 오디오 스트림 (WebSocket 등)
        self.image_stream = ImageStream(self.score_path, n_pages)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.network, criterion = load_pretrained_model(param_path)

        print(f"Putting model to {self.device} ...")
        self.network.to(self.device)
        self.network.eval()

        self.actual_page = 0
        self.start_ = None
        self.vis_spec = None
        self.is_piece_end = False
        self.score_fraction = score_fraction

        self.coord_queue = coord_queue

        self.signal_buffer = None
        self.hidden = None

        # 수정 0609
        self.curr_y = deque(np.zeros(5), maxlen=5)
        self.curr_x = deque(np.zeros(5), maxlen=5)
        self.page_turner_cooldown = 0
        self.start_from_top = True
    
    def run(self):
        # 아무것도 하지 않도록 만들어도 최소한 쓰레드가 죽지 않음
        while not self.is_piece_end:
            time.sleep(1)

    def get_next_images(self):
        return self.score_img, self.spec_img

    def add_audio_frame(self, frame_np):
        self.signal_buffer = np.concatenate((self.signal_buffer, frame_np)) if self.signal_buffer is not None else frame_np

        if len(self.signal_buffer) < FRAME_SIZE:
            return

        org_score, score, system_ys = self.image_stream.get(self.actual_page)

        score_tensor = torch.from_numpy(score).unsqueeze(0).unsqueeze(0).to(self.device)
        sig_excerpt = torch.from_numpy(self.signal_buffer[:FRAME_SIZE]).float().to(self.device)

        with torch.no_grad():
            spec_frame = self.network.compute_spec([sig_excerpt], tempo_aug=False)[0]
            z, self.hidden = self.network.conditioning_network.get_conditioning(spec_frame, hidden=self.hidden)
            inference_out, pred = self.network.predict(score_tensor, z)

        filtered_inference_out = inference_out[0, inference_out[0, :, -1] == 0]
        best_prediction = self.get_best_prediction(filtered_inference_out, system_ys)

        if best_prediction is not None:
            x1, y1, x2, y2 = best_prediction

            # 평균 중심 좌표 누적
            self.curr_y.append(y1 + (y2 - y1) / 2)
            self.curr_x.append(x1 + (x2 - x1) / 2)

            # 마지막 시스템이고, 페이지 끝에 가까워지면 자동 넘김
            in_last_system = len(system_ys) > 0 and system_ys[-1][0] <= np.mean(self.curr_y) <= system_ys[-1][1]
            if in_last_system and np.mean(self.curr_x) > self.score_fraction * SCORE_WIDTH:
                if self.image_stream.more_pages(self.actual_page) and self.page_turner_cooldown <= 0:
                    print(f"📖 Turn page → {self.actual_page + 1}")
                    self.actual_page += 1
                    self.previous_prediction = None
                    self.curr_y = deque(np.zeros(5), maxlen=5)
                    self.curr_x = deque(np.zeros(5), maxlen=5)
                    self.page_turner_cooldown = 40
                    self.start_from_top = True

            self.coord_queue.put((x1, y1, x2, y2, self.actual_page))
            print("페이지 수 : ", self.actual_page, " | ", x1, y1, x2, y2, "prediction 좌표 출력")  # 좌표 변환 해야함
            #0608 bc 몇 페이지인지 전송

        self.previous_prediction = best_prediction
        self.signal_buffer = self.signal_buffer[HOP_SIZE:]  # 슬라이딩 윈도우

        if self.page_turner_cooldown > 0:
            self.page_turner_cooldown -= 1
            
        self.start_from_top = False

    def get_best_prediction(self, predictions, systems, start_from_top=False):
        if self.previous_prediction is None:
            try:
                x1, y1, x2, y2 = xywh2xyxy(predictions[:, :4])[0].cpu().numpy()
                return [x1, y1, x2, y2]
            except:
                print("⚠️ 예측 불가: predictions 비어 있음 또는 초기 상태")
                return None
        _, idx = torch.sort(predictions[:, 4], descending=True)
        sorted_predictions = predictions[idx]
        sorted_predictions[:, :4] *= self.image_stream.scale_factor
        sorted_predictions[:, 0] -= self.image_stream.pad

        confidence = sorted_predictions[:, 4].cpu().numpy()
        best = self.previous_prediction

        x, y = sorted_predictions[:, :2].cpu().numpy().T
        x1, y1, x2, y2 = xywh2xyxy(sorted_predictions[:, :4]).cpu().numpy().T

        try:
            in_first_system = (y >= systems[0][0]) & (y <= systems[0][1])
            start_in_front = (x < SCORE_WIDTH * 0.3)

            if start_from_top:
                indices = in_first_system & start_in_front & start_from_top
                if any(indices):
                    x1, x2, y1, y2 = x1[indices], x2[indices], y1[indices], y2[indices]
                    best = [x1[0], y1[0], x2[0], y2[0]]
            else:
                previous_y = self.previous_prediction[1] + (self.previous_prediction[3] - self.previous_prediction[1]) / 2
                curr_system_idx = np.argwhere((systems[:, 0] <= previous_y) & (systems[:, 1] >= previous_y)).item()
                prev_system_idx = max(0, curr_system_idx - 1)
                next_system_idx = min(curr_system_idx + 1, len(systems) - 1)

                curr_system = systems[curr_system_idx]
                prev_system = systems[prev_system_idx]
                next_system = systems[next_system_idx]

                stay_within_system = (y >= curr_system[0]) & (y <= curr_system[1])
                move_to_prev_system = (y >= prev_system[0]) & (y <= prev_system[1]) & (confidence > 0.5)
                move_to_next_system = (y >= next_system[0]) & (y <= next_system[1])

                indices = stay_within_system | move_to_next_system | move_to_prev_system

                if any(indices):
                    x1, x2, y1, y2 = x1[indices], x2[indices], y1[indices], y2[indices]
                    best = [x1[0], y1[0], x2[0], y2[0]]
        except ValueError:
            best = [x1[0], y1[0], x2[0], y2[0]]

        return best

    def stop_playing(self):
        self.is_piece_end = True
