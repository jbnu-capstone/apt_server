import copy
import cv2
import serial
import torch
import threading

import matplotlib.cm as cm
import numpy as np

from cyolo_score_following.models.yolo import load_pretrained_model
from cyolo_score_following.utils.data_utils import SAMPLE_RATE, FPS, FRAME_SIZE, HOP_SIZE
from cyolo_score_following.utils.general import xywh2xyxy
from cyolo_score_following.utils.video_utils import plot_box, create_video

from page_turner.audio_stream import AudioStream
from page_turner.config import *
from page_turner.image_stream import ImageStream


class ScoreAudioPrediction(threading.Thread):

    def __init__(self, param_path,  audio_path=None, score_path=None, n_pages=None):
        """
        This function initializes an instance of the class.
        :param param_path: full path to the model loaded
        :param audio_path: None or full path to the .wav file of the audio chosen
        :param score_path: None or full path to the .npz file of the score chosen
        :param n_pages: Number of pages to track if the score is coming from a camera input
        """
        threading.Thread.__init__(self)

        self.audio_path = audio_path
        self.score_path = score_path
        self.org_scores, self.score, self.systems, self.interpol_fnc, \
            self.pad, self.scale_factor, self.n_pages = [None] * 7
        self.org_scores, self.score, self.signal_np, self.systems, self.interpol_fnc, self.pad, self.scale_factor = [None] * 7

        self.score_img, self.spec_img = None, None

        self.audio_stream = AudioStream(self.audio_path)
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

    def load_essentials(self):
        """
        This function loads all essential variables for running.
        Either from .wav files or live audio and either from .npz files
        or live score images.
        :return:
        """
        self.pa = pyaudio.PyAudio()
        if self.audio_path is not None:
            # read from file
            self.wave_file = wave.open(self.audio_path, 'rb')
            self.audio_stream = self.pa.open(format=self.pa.get_format_from_width(self.wave_file.getsampwidth()),
                                             channels=self.wave_file.getnchannels(),
                                             rate=self.wave_file.getframerate(),
                                             output=True)
        else:
            # live audio input
            self.audio_stream = self.pa.open(format=pyaudio.paInt16, channels=1, rate=SAMPLE_RATE,
                                             input=True, frames_per_buffer=FRAME_SIZE // 2)

        if self.score_path is not None:
            self.org_scores, self.score, self.systems, self.interpol_fnc, self.pad, self.scale_factor, self.n_pages = \
                self.load_score()
        else:
            self.p_output, self.p_input = Pipe()
            self.camera = Camera(pipe=self.p_output)
            self.camera.start()

            self.pad = PADDING
            self.scale_factor = SCALE_FACTOR

            org_score, scaled_score = self.p_input.recv()
            self.org_scores = np.asarray([org_score])
            self.score = np.asarray([scaled_score])

    def load_score(self):
        """
        This function loads all variables required from the score.
        :return:
        """
        npzfile = np.load(self.score_path, allow_pickle=True)

        org_scores = npzfile["sheets"]
        coords, systems = list(npzfile["coords"]), list(npzfile['systems'])

        n_pages, h, w = org_scores.shape
        dim_diff = np.abs(h - w)
        pad1, pad2 = dim_diff // 2, dim_diff - dim_diff // 2

        # Determine padding
        pad = ((0, 0), (0, 0), (pad1, pad2))

        # Add padding
        padded_scores = np.pad(org_scores, pad, mode="constant", constant_values=255)

        onsets = []
        for i in range(len(coords)):
            coords[i]['note_x'] += pad1

            # onset time to frame
            coords[i]['onset'] = int(coords[i]['onset'] * FPS)
            onsets.append(coords[i]['onset'])

        for i in range(len(systems)):
            systems[i]['x'] += pad1

        onsets = np.asarray(onsets, dtype=np.int)

        onsets = np.unique(onsets)
        coords_new = []
        for onset in onsets:
            onset_coords = list(filter(lambda x: x['onset'] == onset, coords))

            onset_coords_merged = {}
            for entry in onset_coords:
                for key in entry:
                    if key not in onset_coords_merged:
                        onset_coords_merged[key] = []
                    onset_coords_merged[key].append(entry[key])

            # get system and page with most notes in it
            system_idx = int(Counter(onset_coords_merged['system_idx']).most_common(1)[0][0])
            note_x = np.mean(
                np.asarray(onset_coords_merged['note_x'])[np.asarray(onset_coords_merged['system_idx']) == system_idx])
            page_nr = int(Counter(onset_coords_merged['page_nr']).most_common(1)[0][0])

            # set y to staff center
            note_y = systems[system_idx]['y']
            coords_new.append([note_y, note_x, system_idx, page_nr])

        coords_new = np.asarray(coords_new)

        # we want to match the frames to the coords of the previous onset, as the notes at the next coord position
        # aren't played yet
        interpol_fnc = interpolate.interp1d(onsets, coords_new.T, kind='previous', bounds_error=False,
                                            fill_value=(coords_new[0, :], coords_new[-1, :]))

        scores = 1 - np.array(padded_scores, dtype=np.float32) / 255.

        # scale scores
        scaled_score = []
        scale_factor = scores[0].shape[0] / SCALE_WIDTH

        for score in scores:
            scaled_score.append(cv2.resize(score, (SCALE_WIDTH, SCALE_WIDTH), interpolation=cv2.INTER_AREA))

        score = np.stack(scaled_score)

        org_scores_rgb = []
        for org_score in org_scores:
            org_score = np.array(org_score, dtype=np.float32) / 255.

            org_scores_rgb.append(cv2.cvtColor(org_score, cv2.COLOR_GRAY2BGR))

        return org_scores_rgb, score, systems, interpol_fnc, pad1, scale_factor, n_pages

    def load_audio(self):
        """
        This function loads all variables required from the audio.
        :return:
        """
        signal = load_wav(self.audio_path, sr=SAMPLE_RATE)
        return signal

    def load_page_plots(self):
        """
        This function loads the plots for all score pages,
        which will be shown in a grid in the main application.
        :return: page_plots: numpy arrays for each score page
        """
        page_plots = []

        if self.n_pages is not None:
            for curr_page in range(self.n_pages):
                img_pred = cv2.cvtColor(self.org_scores[curr_page], cv2.COLOR_RGB2BGR)
                page_plots.append(np.array((img_pred * 255), dtype=np.uint8))

        return page_plots

    def end_of_piece(self):
        # return self.to_ > self.signal_np.shape[-1]
        return False

    def get_next_images(self):
        return self.score_img, self.spec_img

    def get_best_prediction(self, predictions, systems, th=0.5, start_from_top=False):
        _, idx = torch.sort(predictions[:, 4], descending=True)
        sorted_predictions = predictions[idx]

        sorted_predictions[:, :4] *= self.image_stream.scale_factor
        sorted_predictions[:, 0] -= self.image_stream.pad



        # x1, y1, x2, y2 = xywh2xyxy(sorted_predictions[:, :4]).cpu().numpy().T
        # return [x1[0], y1[0], x2[0], y2[0]]

        # filtered_predictions = sorted_predictions[sorted_predictions[:, 4] > th]
        # filtered_predictions = sorted_predictions[sorted_predictions[:, 4] > th]
        filtered_predictions = sorted_predictions
        # filtered_predictions = sorted_predictions
        # filtered_predictions = sorted_predictions[:]

        best = self.previous_prediction
        try:
            if filtered_predictions.shape[0] > 0:

                x1, y1, x2, y2 = xywh2xyxy(filtered_predictions[:, :4]).cpu().numpy().T

                y_means = y1 + (y2 - y1) / 2
                in_first_system = (y_means >= systems[0][0]) & (y_means <= systems[0][1])
                start_in_front = (x1 < SCORE_WIDTH*0.3)
                # if self.previous_prediction is not None:
                if not start_from_top and self.previous_prediction is not None:
                    previous_y_mean = self.previous_prediction[1] \
                                      + (self.previous_prediction[3] - self.previous_prediction[1])/2

                    curr_system_idx = np.argwhere((systems[:, 0] <= previous_y_mean) & (systems[:, 1] >= previous_y_mean)).item()
                    curr_system = systems[curr_system_idx]

                    next_system = systems[min(curr_system_idx + 1, len(systems) - 1)]
                    # only move to the right
                    # move_right = (x1 >= self.previous_prediction[0] - 20)
                    move_right = True #(x1 >= self.previous_prediction[0] - 100) #& (x1 <= self.previous_prediction[0] + 100)
                    # stay_within_system = (self.previous_prediction[1] - 20 <= y1) & (self.previous_prediction[1] + 20 >= y1)
                    stay_within_system = (y_means >= curr_system[0]) & (y_means <= curr_system[1])
                    # move_to_next_system = (self.previous_prediction[1] + 20 <= y1)

                    # only allow jump if prediction is past certain x-location
                    allow_move_to_next = SCORE_WIDTH*0.7 < self.previous_prediction[0] and (next_system != curr_system_idx).all()
                    move_to_next_system = allow_move_to_next & (y_means >= next_system[0]) & (y_means <= next_system[1])

                    indices = (move_right & stay_within_system) | (move_to_next_system & start_in_front)

                    if any(indices):
                        x1 = x1[indices]
                        x2 = x2[indices]
                        y1 = y1[indices]
                        y2 = y2[indices]
                        best = [x1[0], y1[0], x2[0], y2[0]]

                else:

                    indices = (in_first_system & start_in_front) & start_from_top
                    if any(indices):
                        x1 = x1[indices]
                        x2 = x2[indices]
                        y1 = y1[indices]
                        y2 = y2[indices]
                        # best = [x1[0], y1[0], x2[0], y2[0]]

                        best = [x1[0], y1[0], x2[0], y2[0]]

        except:
            x1, y1, x2, y2 = xywh2xyxy(sorted_predictions[:, :4]).cpu().numpy().T
            best = [x1[0], y1[0], x2[0], y2[0]]


        # if filtered_predictions.shape[0] == 0 or best is None:
        #     # else:
        #
        #     th -= 0.1
        #
        #     if th <= 0:
        #         self.previous_prediction = None
        #     # if self.previous_prediction is None:
        #     #     th -= 0.1
        #     # self.previous_prediction = None
        #
        #     best = self.get_best_prediction(predictions, systems, th, start_from_top=start_from_top)

        # else:
        #     self.cooldown += 1
        #
        #     if self.cooldown > 20:
        #         x1, y1, x2, y2 = xywh2xyxy(sorted_predictions[:, :4]).cpu().numpy().T
        #         best = [x1[0], y1[0], x2[0], y2[0]]
        #         self.cooldown = 0

        return best

    def run(self):
        self.is_piece_end = False
        signal = None

        from_ = 0
        to_ = FRAME_SIZE

        org_score, score, system_ys = self.image_stream.get(self.actual_page)

        hidden = None
        frame_idx = 0

        curr_y = 0
        curr_x = 0
        observations = []

        self.previous_prediction = None
        self.cooldown = 0
        page_turner_cooldown = 0
        start_from_top = True
        while not self.is_piece_end:

            frame = self.audio_stream.get()

            if frame is None:
                break

            signal = np.concatenate((signal, frame)) if signal is not None else frame

            if len(signal[from_:to_]) != FRAME_SIZE:
                continue

            if len(system_ys) > 0 and system_ys[-1][0] <= curr_y <= system_ys[-1][1] and curr_x > SCORE_WIDTH / 2:

                if self.image_stream.more_pages(self.actual_page) and page_turner_cooldown <= 0:
                    print('Turn page')
                    hidden = None
                    self.actual_page += 1
                    self.previous_prediction = None
                    page_turner_cooldown = 10
                    start_from_top = True

                    if self.image_stream.camera_input:
                        try:
                            with serial.Serial('/dev/ttyUSB0', 9600, timeout=1) as ser:
                                ser.write(serial.to_bytes([0xA0, 0x01, 0x01, 0xA2]))
                                ser.write(serial.to_bytes([0xA0, 0x01, 0x00, 0xA1]))
                        except:
                            print("Physical page turning not possible. Did you run sudo chown <user> /dev/ttyUSB0 ?")

            org_score, score, system_ys = self.image_stream.get(self.actual_page)

            # add channel and batch dimension
            score_tensor = torch.from_numpy(score).unsqueeze(0).unsqueeze(0).to(self.device)

            if page_turner_cooldown > 0:
                page_turner_cooldown -= 1
                print('cool down')
                hidden = None
                self.previous_prediction = None
                start_from_top = True

            with torch.no_grad():
                sig_excerpt = torch.from_numpy(signal[from_:to_]).float().to(self.device)
                spec_frame = self.network.compute_spec([sig_excerpt], tempo_aug=False)[0]

                z, hidden = self.network.conditioning_network.get_conditioning(spec_frame, hidden=hidden)
                inference_out, pred = self.network.predict(score_tensor, z)

            filtered_inference_out = inference_out[0, inference_out[0, :, -1] == 0].unsqueeze(0)

            best_prediction = self.get_best_prediction(filtered_inference_out[0], system_ys, start_from_top=start_from_top)

            if best_prediction is not None:
                x1, y1, x2, y2 = best_prediction
                curr_y = y1 + (y2 - y1) / 2
                curr_x = x1 + (x2 - x1) / 2

            start_from_top = False

            self.previous_prediction = best_prediction

            self.score_img, self.spec_img = self.prepare_visualization(org_score, spec_frame, best_prediction)

            observations.append(self.score_img)

            from_ += HOP_SIZE
            to_ += HOP_SIZE
            frame_idx += 1

        self.write_video(observations, signal)

        self.audio_stream.close()
        self.image_stream.close()

        self.is_piece_end = True

    def prepare_visualization(self, score, spec_frame, prediction):

        if self.vis_spec is not None:
            self.vis_spec = np.roll(self.vis_spec, -1, axis=1)
        else:
            self.vis_spec = np.zeros((spec_frame.shape[-1], 400))

        self.vis_spec[:, -1] = spec_frame[0].cpu().numpy()

        img_pred = copy.copy(score)

        if prediction is not None:
            x1, y1, x2, y2 = prediction
            plot_box([x1, y1, x2, y2], img_pred, label="Pred", color=(1, 0, 0), line_thickness=2)

        score_img = np.array((img_pred * 255), dtype=np.uint8)

        spec_excerpt = cv2.resize(np.flipud(self.vis_spec),
                                  (round(self.vis_spec.shape[1] * self.image_stream.scale_factor),
                                   round(self.vis_spec.shape[0] * self.image_stream.scale_factor)))
        spec_excerpt = cm.viridis(spec_excerpt)[:, :, :3]
        spec_img = np.array((spec_excerpt * 255), dtype=np.uint8)

        return score_img, spec_img

    def stop_playing(self):
        self.is_piece_end = True

    def write_video(self, observations, audio):
        print('Storing Video...')
        observations = [cv2.cvtColor(o, cv2.COLOR_RGB2BGR) for o in observations]

        if self.audio_path is None:
            fname = "Live"
        else:
            fname = os.path.splitext(os.path.basename(self.audio_path))[0]

        if self.score_path is None:
            fname += "_camera"

        create_video(observations, audio, fname, FPS, SAMPLE_RATE, tag="", path="../videos")
        print('Done!')
