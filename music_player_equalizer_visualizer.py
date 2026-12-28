lazy import os
lazy import numpy as np
lazy import subprocess
lazy import wave

lazy from io import BytesIO
lazy from multiprocessing import Process, Queue, freeze_support
lazy from enum import Enum
lazy from collections import deque
lazy from concurrent.futures import ProcessPoolExecutor


# visualization FFT configuration
# A larger window improves frequency resolution. The smaller hop preserves
# approximately the same number of visualization frames per second as before.
FFT_SIZE = 8192
VIS_HOP_SIZE = 256
VIS_NUM_BINS = 257
VIS_MIN_FREQ = 16.0
VIS_MAX_FREQ = 22050.0

# Adjacent logarithmic bands and their geometric center frequencies.
VIS_BAND_EDGES = np.geomspace(VIS_MIN_FREQ, VIS_MAX_FREQ, VIS_NUM_BINS + 1)
VIS_FREQUENCIES = np.sqrt(VIS_BAND_EDGES[:-1] * VIS_BAND_EDGES[1:]).astype(np.float32)
# Original linear visualization: 512-sample rfft -> 257 linear bins.
# Audio is resampled to 44100 Hz before visualization processing.
LINEAR_FFT_SIZE = 512
LINEAR_VIS_FREQUENCIES = np.fft.rfftfreq(LINEAR_FFT_SIZE,d=1.0 / 44100.0).astype(np.float32)

# Number of processes used for spectrum calculation. get_vis_data() itself
# already runs in its own process, so using every CPU core is usually excessive.
SPECTRUM_WORKERS = min(2, max(1, (os.cpu_count() or 2) - 1))
# Several windows are sent to a worker as one job. This substantially reduces
# process communication overhead compared with one job per FFT.
SPECTRUM_WINDOWS_PER_JOB = 64


class LogSpectrumMapper:
    """
    Aggregates linear rfft bins into logarithmically spaced bands.

    Bands containing FFT bins use RMS power. Bands narrower than the FFT
    resolution are interpolated instead of copying the nearest FFT bin.
    This removes the repeated low-frequency plateaus visually, but does not
    create additional real frequency resolution.
    """

    def __init__(self, fft_size: int, rate: int):
        self.fft_frequencies = np.fft.rfftfreq(fft_size, d=1.0 / rate)

        self.valid_mask = ((self.fft_frequencies >= VIS_MIN_FREQ) & (self.fft_frequencies <= VIS_MAX_FREQ))

        valid_frequencies = self.fft_frequencies[self.valid_mask]

        log_position = (np.log(valid_frequencies / VIS_MIN_FREQ) / np.log(VIS_MAX_FREQ / VIS_MIN_FREQ))

        self.band_map = np.clip((log_position * VIS_NUM_BINS).astype(np.int32), 0, VIS_NUM_BINS - 1)

        self.band_counts = np.bincount(self.band_map, minlength=VIS_NUM_BINS).astype(np.float64)

        self.non_empty = self.band_counts > 0

    def transform(self, magnitudes: np.ndarray) -> np.ndarray:
        """
        Convert a linear spectrum into 257 logarithmic bands.
        """

        valid_magnitudes = magnitudes[self.valid_mask]

        band_power = np.bincount(self.band_map, weights=valid_magnitudes * valid_magnitudes, minlength=VIS_NUM_BINS)

        mean_power = np.divide(band_power, self.band_counts, out=np.zeros(VIS_NUM_BINS, dtype=np.float64), where=self.non_empty)

        result = np.sqrt(mean_power)

        # Instead of assigning the same nearest FFT bin to several bands,
        # interpolate its neighbours. Adjacent display lines consequently
        # receive intermediate values rather than forced identical values.
        empty = ~self.non_empty

        if np.any(empty):
            result[empty] = np.interp(VIS_FREQUENCIES[empty], self.fft_frequencies, magnitudes)

        return result.astype(np.float32, copy=False)


def load_frames_folder(path: str) -> list:
    """
    Loads .png files from a folder, changes their size and returns them sorted.
    Used to load all frames for an animation.
    """

    frames = []
    files = os.listdir(path)
    files.sort(key=lambda f: int(f.split(".")[0]))

    for filename in files:
        if filename.endswith(".png"):
            img = pg.image.load(os.path.join(path, filename)).convert_alpha()
            img = pg.transform.smoothscale(img, (200, 200))
            frames.append(img)

    return frames


def compute_gains(frequencies: np.ndarray, center_freqs: np.ndarray, gains: np.ndarray, active: np.ndarray, q: float) -> np.ndarray:
    """
    Calculates visualization gains at the supplied frequencies.

    frequencies now contains logarithmically spaced band centers rather than
    257 linearly spaced FFT frequencies.
    """

    q_sq = q * q
    r = frequencies[:, None] / center_freqs[None, :]
    detuning = r - (1.0 / (r + 1e-12))

    band_gains = gains / (10.0 * (1.0 + q_sq * (detuning ** 2)))
    band_gains[:, ~active] = 0.0

    return band_gains.sum(axis=1)


def normalize_audio(samples: np.ndarray) -> np.ndarray:
    """
    Uses peak normalization to normalize audio data.
    """

    target = 1.0
    sabs = np.abs(samples)
    max_val = np.max(sabs)

    if max_val <= 1e-12:
        return samples

    scale = target / max_val
    return samples * scale


def calculate_magnitudes(datas: np.ndarray, window: np.ndarray) -> np.ndarray:
    """
    Transforms one window from the time domain into the frequency domain.

    The input is normally FFT_SIZE samples long, so the unaggregated rfft
    result contains FFT_SIZE // 2 + 1 values.
    """

    data = datas * window
    fft_complex = np.fft.rfft(data)
    magnitudes = np.abs(fft_complex)
    magnitudes[magnitudes < 0.05] = 0

    return magnitudes


# Per-process spectrum worker state. These are initialized once per process,
# rather than rebuilding the Hann window and logarithmic mapper for every job.
_spectrum_mapper = None
_spectrum_fft_window = None
_linear_fft_window = None
_spectrum_fft_size = 0
_spectrum_hop_size = 0


def _init_spectrum_worker(fft_size: int, rate: int, hop_size: int) -> None:
    """
    Initializes reusable data in one spectrum worker process.
    """

    global _spectrum_mapper
    global _spectrum_fft_window
    global _linear_fft_window
    global _spectrum_fft_size
    global _spectrum_hop_size

    _spectrum_mapper = LogSpectrumMapper(fft_size, rate)
    _spectrum_fft_window = np.hanning(fft_size)
    _linear_fft_window = np.hanning(LINEAR_FFT_SIZE)

    _spectrum_fft_size = fft_size
    _spectrum_hop_size = hop_size


def _process_spectrum_job(segment: np.ndarray, window_count: int) -> tuple:
    """
    Processes a consecutive batch of visualization windows.

    Returns:
        logarithmic mono spectra
        logarithmic per-channel spectra
        linear mono spectra
        linear per-channel spectra
    """

    fft_size = _spectrum_fft_size
    hop_size = _spectrum_hop_size

    required_samples = ((window_count - 1) * hop_size + fft_size)

    # Normally only needed for files shorter than FFT_SIZE.
    if len(segment) < required_samples:
        segment = np.pad(segment, ((0, required_samples - len(segment)), (0, 0)))

    segment = segment.astype(np.float32, copy=False)
    channels = segment.shape[1]

    if channels == 1:
        mono_data = segment[:, 0]
    else:
        mono_data = np.mean(segment, axis=1, dtype=np.float32)

    # Logarithmic output arrays.
    mono_result = np.empty((window_count, VIS_NUM_BINS), dtype=np.float32)
    channel_result = np.empty((channels, window_count, VIS_NUM_BINS), dtype=np.float32)

    # Original 512-sample FFT produces 257 linear bins.
    linear_bin_count = LINEAR_FFT_SIZE // 2 + 1

    linear_mono_result = np.empty((window_count, linear_bin_count), dtype=np.float32)
    linear_channel_result = np.empty((channels, window_count, linear_bin_count), dtype=np.float32)

    for output_index in range(window_count):
        start = output_index * hop_size
        end = start + fft_size
        linear_end = start + LINEAR_FFT_SIZE

        # Logarithmic mono spectrum.
        mono_magnitudes = calculate_magnitudes(mono_data[start:end], _spectrum_fft_window)
        mono_result[output_index] = (_spectrum_mapper.transform(mono_magnitudes))

        # Original linear mono spectrum.
        linear_mono_result[output_index] = (calculate_magnitudes(mono_data[start:linear_end], _linear_fft_window))

        if channels == 1:
            # Mono and channel zero are identical; avoid duplicate FFTs.
            channel_result[0, output_index] = (mono_result[output_index])
            linear_channel_result[0, output_index] = (linear_mono_result[output_index])
            continue

        for channel_index in range(channels):
            channel_data = segment[:, channel_index]

            # Logarithmic channel spectrum.
            channel_magnitudes = calculate_magnitudes(channel_data[start:end], _spectrum_fft_window)
            channel_result[channel_index, output_index] = (_spectrum_mapper.transform(channel_magnitudes))

            # Original linear channel spectrum.
            linear_channel_result[channel_index, output_index ] = calculate_magnitudes(channel_data[start:linear_end],
                                                                                       _linear_fft_window)

    return (mono_result, channel_result, linear_mono_result, linear_channel_result)


def any_audio_to_wav(path: str) -> bytes:
    """
    Using FFmpeg, transcodes a supported file to 16-bit PCM WAVE at 44100 Hz.
    Returns the raw bytes of the WAVE file.
    """

    cmd = [
        "ffmpeg",
        "-i", path,
        "-f", "wav",
        "-acodec", "pcm_s16le",
        "-ar", "44100",
        "-loglevel", "error",
        "pipe:1"
    ]

    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW
        )
    except FileNotFoundError:
        print("FFmpeg is required in order to use this app!\nExiting now...")
        raise SystemExit

    return result.stdout


def get_vis_data(curr_audio_file: str, retval: Queue) -> None:
    """
    Calculates the data needed for visualizing and playing audio.

    FFmpeg decoding and normalization remain sequential. Spectrum windows are
    divided into overlapping PCM segments and processed in parallel. Results
    are consumed in submission order, so visualization synchronization and
    the returned data structure remain unchanged.
    """

    if not curr_audio_file.endswith(".wav"):
        wave_bytes = any_audio_to_wav(curr_audio_file)
        wave_audio_file = BytesIO(wave_bytes)
    else:
        wave_audio_file = curr_audio_file
        temp = wave.open(wave_audio_file, "rb")

        if temp.getframerate() != 44100:
            wave_bytes = any_audio_to_wav(curr_audio_file)
            wave_audio_file = BytesIO(wave_bytes)

        temp.close()

    with wave.open(wave_audio_file, "rb") as wf:
        channels = wf.getnchannels()
        rate = wf.getframerate()
        frame_count = wf.getnframes()
        raw_data = wf.readframes(frame_count)

    if not raw_data:
        raise ValueError(f"The audio file contains no PCM data: {curr_audio_file}")

    data = np.frombuffer(raw_data, dtype=np.int16)
    complete_frames = len(data) // channels

    if complete_frames == 0:
        raise ValueError(f"The audio file contains no complete frames: {curr_audio_file}")

    # Discard a possible incomplete final PCM frame.
    data = data[:complete_frames * channels]
    frames = data.reshape(-1, channels)

    # Playback data; sounddevice needs shape (samples, channels) + float32.
    if channels == 1:
        playback_data = np.repeat(frames, repeats=2, axis=1)
    else:
        playback_data = frames

    sound_data = playback_data.astype(np.float32, copy=False)
    sound_data = normalize_audio(sound_data)

    freq = (VIS_MIN_FREQ, VIS_MAX_FREQ)
    ret_data = []
    ret_data_divided = [[] for _ in range(channels)]
    linear_ret_data = []
    linear_ret_data_divided = [[] for _ in range(channels)]

    if complete_frames < FFT_SIZE:
        total_windows = 1
    else:
        total_windows = (1 + (complete_frames - FFT_SIZE) // VIS_HOP_SIZE)

    job_count = (total_windows + SPECTRUM_WINDOWS_PER_JOB - 1) // SPECTRUM_WINDOWS_PER_JOB

    worker_count = min(SPECTRUM_WORKERS, job_count)

    def make_job(job_index: int) -> tuple:
        """
        Creates one overlapping PCM segment.

        Only the segment required by this batch is copied and sent to the
        worker, rather than sending the complete audio file with every job.
        """
        first_window = job_index * SPECTRUM_WINDOWS_PER_JOB

        windows_in_job = min(SPECTRUM_WINDOWS_PER_JOB, total_windows - first_window)

        first_sample = first_window * VIS_HOP_SIZE

        required_samples = ((windows_in_job - 1) * VIS_HOP_SIZE + FFT_SIZE)

        last_sample = min(complete_frames, first_sample + required_samples)

        segment = frames[first_sample:last_sample].copy()
        return segment, windows_in_job

    def store_result(result: tuple) -> None:
        """Stores one job result while preserving visualization order."""
        
        (mono_result, channel_result, linear_mono_result, linear_channel_result) = result

        # Logarithmic representation.
        ret_data.extend(mono_result)

        for channel_index in range(channels):
            ret_data_divided[channel_index].extend(channel_result[channel_index])

        # Original linear representation.
        linear_ret_data.extend(linear_mono_result)

        for channel_index in range(channels):
            linear_ret_data_divided[channel_index].extend(linear_channel_result[channel_index])

    if worker_count <= 1:
        # Avoid process-pool startup overhead for very short files or machines
        # where only one spectrum worker was selected.
        _init_spectrum_worker(FFT_SIZE, rate, VIS_HOP_SIZE)

        for job_index in range(job_count):
            segment, windows_in_job = make_job(job_index)
            result = _process_spectrum_job(segment, windows_in_job)
            store_result(result)

    else:
        with ProcessPoolExecutor(max_workers=worker_count,
                                 initializer=_init_spectrum_worker,
                                 initargs=(FFT_SIZE, rate, VIS_HOP_SIZE)) as executor:
            pending = deque()
            next_job = 0

            # Bound the number of queued jobs. Without this limit, all PCM
            # segments and completed results for a long file could accumulate
            # in memory before the main process consumes them.
            max_in_flight = worker_count * 2

            while next_job < job_count or pending:
                while (next_job < job_count and len(pending) < max_in_flight):
                    segment, windows_in_job = make_job(next_job)

                    future = executor.submit(_process_spectrum_job, segment, windows_in_job)
                    pending.append(future)
                    next_job += 1

                # Always consume the oldest submitted job. Later jobs may
                # finish earlier in their workers, but output order is kept.
                future = pending.popleft()
                store_result(future.result())

    # Indices 0–5 contain playback and logarithmic visualization data.
    # Indices 6 and 7 contain the original linear representation.
    retval.put((rate, VIS_HOP_SIZE, freq, ret_data, sound_data, ret_data_divided, linear_ret_data, linear_ret_data_divided))


class State(Enum):
    """
    Enum for app state.
    """

    PLAYING = 1
    DATA_LOADING = 2
    INITIAL = 3
    PAUSED = 4


class App:
    def __init__(self):
        # circular import prevention
        from gui_classes import MusicControlPanel, VisPanel, VisControlPanel

        self.output_device = AudioUtilities.GetSpeakers()

        # remembered config state
        try:
            with open("config.json", "r", encoding="utf-8") as f:
                config_data = json.load(f)
        except FileNotFoundError:
            config_data = None

        get = config_data.get if config_data is not None else lambda key, default: default

        self.screen_width = get("width", 1300)
        self.screen_height = get("height", 790)

        # Do not check every saved path synchronously here. Network paths can
        # otherwise prevent the first window from appearing.
        self.queue = get("queue", []).copy()
        self.original_queue = get("original_queue", self.queue).copy()

        self._startup_saved_queue = self.queue.copy()
        self._startup_saved_original_queue = self.original_queue.copy()
        self._startup_restore_pending = bool(self.original_queue)

        self.missing_files = []
        self.missing_flag = False

        freqs_gain_values = list(get("freqs_gain_values", [0] * 10))
        freqs_gain_values = (freqs_gain_values + [0] * 10)[:10]

        keys = [25, 50, 110, 230, 490, 1020, 2150, 4530, 9500, 20000]
        self.freqs = dict(zip(keys, freqs_gain_values))

        self.theme = get("theme", 1)  # 0=dark, 1=light
        self.shuffle = get("shuffle", False)
        self.repeat_one = get("repeat_one", False)
        self.repeat_queue = get("repeat_queue", False)
        self.volume = get("volume", 0.5)
        self.vis_type = get("vis_type", 1)
        self.spectrum_mode = get("spectrum_mode", "log")
        if self.spectrum_mode not in ("linear", "log"):
            self.spectrum_mode = "log"
        self.language = get("language", "en")

        self.currently_played_queue_index = 0
        self.vis_start = 650

        # pygame init
        pg.init()
        self.display = pg.display.init()
        icon = pg.image.load("icons/darkChartBig.png")
        pg.display.set_icon(icon)
        self.clock = pg.time.Clock()
        self.font = pg.font.Font("font/Inter-VariableFont_opsz,wght.ttf", 12)

        # audio player and eq
        self.curr_audio_file = ""
        self.player = AudioPlayer([], volume=self.volume)
        self.eq_q_factor = 3
        self.equalizer_board = Pedalboard([*[PeakFilter(cutoff_frequency_hz=key, q=self.eq_q_factor, gain_db=0) for key in keys],
                                           Gain(gain_db=-6.0),
                                           Limiter(threshold_db=-0.1)])
        self.player.set_board(self.equalizer_board)

        # EQ gain lookup at logarithmic visualization band centers.
        self.vis_frequencies = (VIS_FREQUENCIES if self.spectrum_mode == "log" else LINEAR_VIS_FREQUENCIES)
        center_freqs = np.array(list(self.freqs.keys()), dtype=np.float32)
        gains = np.array(list(self.freqs.values()), dtype=np.float32)
        active = np.abs(gains) > 1e-12
        self.vis_gains = compute_gains(self.vis_frequencies, center_freqs, gains, active, self.eq_q_factor)

        # pygame window/display things; splits the display into 2 parts
        self.display = pg.display.set_mode((self.screen_width, self.screen_height))
        controls_rect = pg.Rect(0, 0, self.vis_start, self.screen_height)
        drawing_rect = pg.Rect(self.vis_start, 55,
                               self.screen_width - self.vis_start,
                               self.screen_height - 55)
        vis_control_rect = pg.Rect(self.vis_start, 0,
                                   self.screen_width - self.vis_start, 55)

        theme = "theme.json" if self.theme == 0 else "light_theme.json"
        self.manager = ThreadSafeUIManager((self.screen_width, self.screen_height),
                                           enable_live_theme_updates=True,
                                           starting_language=self.language,
                                           translation_directory_paths=["translations"],
                                           update_drain_budget=0.004,
                                           event_drain_budget=0.001)

        raw_ui = self.manager.raw
        self.switch_language(self.language)
        raw_ui.add_font_paths(font_name="Inter", regular_path="font/Inter-VariableFont_opsz,wght.ttf")
        raw_ui.get_theme().get_font_dictionary().preload_font(font_name="Inter", font_size=18, bold=False, italic=False, antialiased=True)
        raw_ui.get_theme().load_theme(theme)

        # The saved queue is restored asynchronously in __run().
        self.control_panel = MusicControlPanel(controls_rect, self.manager, self.freqs, [], self.volume, self.shuffle, self.repeat_one, self.repeat_queue)
        self.vis_panel = VisPanel(drawing_rect, self.manager)
        self.vis_control_panel = VisControlPanel(vis_control_rect, self.manager, self.spectrum_mode)

        # loading animation
        icon_path = "icons/loadingDark" if self.theme == 1 else "icons/loadingLight"
        self.loading_frames = load_frames_folder(icon_path)

        self.vis_num = 7
        #self.fps = 44100 / VIS_HOP_SIZE
        self.fps = 44100 / 512
        self.running = True
        self.state = State.INITIAL

        self.__run()

    def __visualize(self, freq_interval: tuple, working_data: list) -> None:
        """
        Creates one frame of the basic visualization.
        """

        f_min = freq_interval[0]
        f_max = freq_interval[1]
        factor = self.vis_panel.surface.get_width() / 261
        height = self.vis_panel.surface.get_height()

        for j, v in enumerate(working_data):
            f = self.vis_frequencies[j]

            if f < f_min or f > f_max:
                continue

            vis_gain = self.vis_gains[j]
            vis_gain_multiplier = 10 ** (vis_gain / 20)

            color = np.clip((255 - j, 1 + j, 0), 0, 255)
            x = j * factor + 5
            y = height - (v * vis_gain_multiplier)
            y = height if y >= height else 0 if y <= 0 else y
            x, y = int(round(x)), int(round(y))

            pg.draw.line(self.vis_panel.surface, color, (x, height - 15), (x, y - 15), width=2)

    def __visualize_3d(self, freq_interval: tuple, data: list, position: int, vis_num: int, scale_value: float) -> None:
        """
        Creates one frame of the 3D-type visualization.
        """

        f_min = freq_interval[0]
        f_max = freq_interval[1]
        factor = self.vis_panel.rect.width / 261
        level_offset = self.vis_panel.rect.width / 90

        for iteration in range(vis_num, 0, -1):
            source_index = position + iteration

            if not 0 <= source_index < len(data):
                source_index = max(0, min(len(data) - 1, position - vis_num))

            working_data = data[source_index] * scale_value * 1.5

            r = max(0, 255 - iteration * 5)
            g = 20
            b = min(255, 100 + iteration * 3)
            a = min(255, 255 // iteration + 40)
            color = (r, g, b, a)

            current_y = self.vis_panel.surface.get_height() - 35 * iteration

            for j, v in enumerate(working_data):
                f = self.vis_frequencies[j]

                if f < f_min or f > f_max:
                    continue

                vis_gain = self.vis_gains[j]
                vis_gain_multiplier = 10 ** (vis_gain / 20)

                x = j * factor + level_offset * (iteration - 1) + 5
                y = current_y - (v * vis_gain_multiplier)
                y = current_y if y >= current_y else 0 if y <= 0 else y
                x, y = int(round(x)), int(round(y))

                # DO NOT change the width; massively impacts performance.
                pg.draw.line(self.vis_panel.surface, color, (x, current_y), (x, y), width=1)

    def __visualize_circle(self, freq_interval: tuple, working_data: list, pos: int) -> None:
        """
        Creates one frame of the circle visualization.
        """

        counter = 0
        f_min = freq_interval[0]
        f_max = freq_interval[1]

        x_start = self.vis_panel.surface.get_width() // 2
        y_start = self.vis_panel.surface.get_height() // 2

        lines_num = 258
        angles_rad = np.linspace(0, 2 * np.pi, lines_num, endpoint=False)
        sin_table = np.sin(angles_rad)
        cos_table = np.cos(angles_rad)

        for j, v in enumerate(working_data):
            f = self.vis_frequencies[j]

            if f < f_min or f > f_max:
                counter += 1
                continue

            vis_gain = self.vis_gains[j]
            vis_gain_multiplier = 10 ** (vis_gain / 20)

            color = np.clip((1 + j, 0, 255 - j), 0, 255)
            line_length = max(0, v * vis_gain_multiplier)
            index = (counter + pos // 4) % len(sin_table)

            x_s = x_start + 35 * sin_table[index]
            y_s = y_start + 35 * cos_table[index]
            x = line_length * sin_table[index]
            y = line_length * cos_table[index]
            e_x, e_y = int(round(x_s + x)), int(round(y_s + y))

            pg.draw.aaline(self.vis_panel.surface, color,
                           (x_s, y_s), (e_x, e_y), width=3)
            counter += 1

    def __visualize_circle_n_channels(self, freq_interval: tuple, channels_data: tuple, pos: int, channels: int) -> None:
        """
        Creates connected peaks for one or more channels.
        """

        def draw_one_channel(channel_data: list, mid_x, mid_y, size_specifier=35, lines_num=129, length_multiplication=1, color=None, gradient_index=0):
            if color is None: color = [30, 255, 1]

            counter = 0
            f_min = freq_interval[0]
            f_max = freq_interval[1]

            angles_rad = np.linspace(0, 2 * np.pi, lines_num, endpoint=False)
            sin_table = np.sin(angles_rad)
            cos_table = np.cos(angles_rad)

            prev_x, prev_y = mid_x, mid_y
            last_x, last_y = 0, 0

            length = len(channel_data)
            step = max(1, round(257 / lines_num))
            channel_data_filtered = channel_data[0:length:step]

            for j, v in enumerate(channel_data_filtered):
                # j indexes the reduced drawing list. source_index indexes the
                # original 257 logarithmic bands and must be used for f/EQ.
                source_index = min(j * step, len(self.vis_frequencies) - 1)
                f = self.vis_frequencies[source_index]

                if (f < f_min or f > f_max) or (self.spectrum_mode == "log" and j == 0):
                    counter += 1
                    continue

                vis_gain = self.vis_gains[source_index]
                vis_gain_multiplier = 10 ** (vis_gain / 20)

                out_color = color.copy()
                out_color[0] = color[0] + j
                out_color[1] = color[1] - j
                out_color[2] = color[2] + j
                out_color[gradient_index] = color[gradient_index]
                out_color = np.clip(out_color, 0, 255)

                line_length = max(0, v * vis_gain_multiplier * length_multiplication)
                index = (counter + pos // 4) % len(sin_table)

                x_s = mid_x + size_specifier * sin_table[index]
                y_s = mid_y + size_specifier * cos_table[index]
                x = line_length * sin_table[index]
                y = line_length * cos_table[index]
                e_x, e_y = int(round(x_s + x)), int(round(y_s + y))

                if j == 1:
                    prev_x, prev_y = e_x, e_y
                    last_x, last_y = e_x, e_y
                if j == lines_num - 1:
                    e_x, e_y = last_x, last_y

                pg.draw.line(self.vis_panel.surface, out_color, (prev_x, prev_y), (e_x, e_y), width=3)
                prev_x, prev_y = e_x, e_y
                counter += 1

        width = self.vis_panel.surface.get_width()
        height = self.vis_panel.surface.get_height()

        if channels == 1:
            draw_one_channel(channels_data, width // 2, height // 2,
                             50, 257, 1.5, [1, 255, 0], 2)
        if channels == 2:
            draw_one_channel(channels_data[0], width // 4, height // 2)
            draw_one_channel(channels_data[1], width // 4 * 3, height // 2)
        elif channels == 6:  # ["L", "R", "C", "Sub", "BL", "BR"]
            draw_one_channel(channels_data[0], width // 4, height // 4)
            draw_one_channel(channels_data[1], width // 4 * 3, height // 4)
            draw_one_channel(channels_data[2], width // 2, height // 4, 15)
            draw_one_channel(channels_data[3], width // 5 * 3, height // 2, 10)
            draw_one_channel(channels_data[4], width // 4, height // 4 * 3, 15)
            draw_one_channel(channels_data[5], width // 4 * 3, height // 4 * 3, 15)

    def __visualize_circle_3d(self, freq_interval: tuple, data: list, position: int, scale_value: float) -> None:
        """
        Creates one frame of the 3D-circle visualization.
        """

        f_min = freq_interval[0]
        f_max = freq_interval[1]

        x_start = self.vis_panel.surface.get_width() // 2
        y_start = self.vis_panel.surface.get_height() // 2

        lines_num = 258
        angles_rad = np.linspace(0, 2 * np.pi, lines_num, endpoint=False)
        sin_table = np.sin(angles_rad)
        cos_table = np.cos(angles_rad)

        for iteration in range(11, 0, -1):
            source_index = position - 4 * iteration if position > 4 * iteration else 0
            working_data = data[source_index] * scale_value * 1.5
            counter = 0

            r = 30
            g = max(0, 170 - iteration * 5)
            b = min(255, 200 + iteration * 3)
            a = min(255, 255 // iteration + 30)
            color = (r, g, b, a)

            for j, v in enumerate(working_data):
                f = self.vis_frequencies[j]

                if f < f_min or f > f_max:
                    counter += 1
                    continue

                vis_gain = self.vis_gains[j]
                vis_gain_multiplier = 10 ** (vis_gain / 20)

                line_length = max(0, v * vis_gain_multiplier)
                index = (counter + position // 4) % len(sin_table)

                x_s = x_start + (30 + 22 * iteration) * sin_table[index]
                y_s = y_start + (30 + 22 * iteration) * cos_table[index]
                x = line_length * sin_table[index]
                y = line_length * cos_table[index]
                e_x, e_y = int(round(x_s + x)), int(round(y_s + y))

                pg.draw.aaline(self.vis_panel.surface, color,
                               (x_s, y_s), (e_x, e_y), width=2)
                counter += 1

    def __run(self) -> None:
        """
        Contains the main pygame and event loop.
        """

        self.vis_data = tuple()
        self.worker_process = None
        self.initial_data_loaded = True

        # App and MusicControlPanel queues sync.
        self.control_panel.queue = self.queue.copy()

        if self.original_queue:
            self.control_panel.restore_queue_async(self.original_queue, self)

        current_frame = 0
        accum_time = 0
        frame_delay = 25

        missing_files_labels = []
        missing_file_label = None

        while self.running:
            # check for device change
            device = AudioUtilities.GetSpeakers()
            if device.id != self.output_device.id:
                self.output_device = device
                playing = self.player.get_busy()
                self.player.restart_player(playing)

            self.control_panel.currently_played_queue_index = self.currently_played_queue_index

            # event handling + UI update
            self.manager.update(1 / self.fps)

            for event in pg.event.get():
                if event.type == pg.QUIT:
                    self.running = False
                    self.control_panel.shutdown()
                    self.player.terminate_player()

                    if self.worker_process is not None and self.worker_process.is_alive():
                        self.worker_process.terminate()
                        self.worker_process.join()

                    save_config = {
                        "width": self.screen_width,
                        "height": self.screen_height,
                        "queue": self.queue,
                        "original_queue": self.original_queue,
                        "freqs_gain_values": list(self.freqs.values()),
                        "theme": self.theme,
                        "shuffle": self.shuffle,
                        "repeat_one": self.repeat_one,
                        "repeat_queue": self.repeat_queue,
                        "volume": self.volume,
                        "vis_type": self.vis_type,
                        "spectrum_mode": self.spectrum_mode,
                        "language": self.language
                    }

                    with open("config.json", "w", encoding="utf-8") as f:
                        json.dump(save_config, f)

                    pg.quit()
                    raise SystemExit

                if event.type in (pygame_gui.UI_BUTTON_PRESSED,
                                  pygame_gui.UI_HORIZONTAL_SLIDER_MOVED,
                                  pg.MOUSEBUTTONDOWN):
                    self.control_panel.handle_event(event, self)
                    self.vis_control_panel.handle_event(event, self)

                if event.type == pg.MOUSEWHEEL:
                    if self.control_panel.queue_panel.hover_point(*pg.mouse.get_pos()):
                        self.control_panel.handle_scrolling(event)
                        continue

                self.manager.process_events(event)

            dt = self.clock.tick(self.fps)

            self.control_panel.service_ui_jobs()
            self.control_panel.update_ui(self.state, self.player.get_position_s(), self.player.get_song_length_s())
            self.manager.draw_ui(self.display)

            if self.state == State.DATA_LOADING and not self.process_retval.empty():
                self.vis_data = self.process_retval.get()
                if len(self.vis_data) != 8:
                    raise RuntimeError("get_vis_data() must return 8 values for linear/log mode; "
                                       f"received {len(self.vis_data)}")

                self.processed_vis_data_max_val = {
                    "log": max((np.max(chunk) for outer in self.vis_data[5] for chunk in outer), default=0.0),
                    "linear": max((np.max(chunk) for outer in self.vis_data[7] for chunk in outer), default=0.0)
                }

                self.player.set_audio(self.vis_data[4])
                self.worker_process.join()

                if not self.initial_data_loaded:
                    self.state = State.PLAYING
                    self.player.play()

            elif self.state == State.INITIAL:
                if self.missing_flag:
                    files = ", ".join(os.path.basename(path) for path in self.missing_files)

                    missing_file_label = pygame_gui.elements.UILabel(
                        relative_rect=pg.Rect(self.vis_panel.panel.get_relative_rect().x / 2, 0, -1, -1),
                        text="translations.missing_files",
                        manager=self.manager.raw,
                        container=self.vis_panel.panel,
                        anchors={"leftx": "leftx", "centery": "centery"},
                        object_id=pygame_gui.core.ObjectID(class_id="@SongItem_labels",
                                                           object_id="#big_label"))
                    files_list = files.split()
                    for f in range(len(files_list)):
                        missing_files_labels.append(
                        pygame_gui.elements.UILabel(
                            relative_rect=pg.Rect(missing_file_label.get_relative_rect().right + 2, f * 28, -1, -1),
                            text=f": {files_list[f]}" if f==0 else f" {files_list[f]}",
                            manager=self.manager.raw,
                            container=self.vis_panel.panel,
                            anchors={"leftx": "leftx", "centery": "centery"},
                            object_id=pygame_gui.core.ObjectID(class_id="@SongItem_labels",
                                                               object_id="#big_label")))
                    self.missing_flag = False

            elif self.state == State.DATA_LOADING:
                if missing_file_label is not None:
                    missing_file_label.set_text("")
                    for label in missing_files_labels:
                        label.set_text("")

                self.vis_panel.surface.fill((232, 241, 242) if self.theme == 1 else (10, 12, 16))

                accum_time += dt
                if accum_time >= frame_delay:
                    accum_time = 0
                    current_frame = (current_frame + 1) % len(self.loading_frames)

                frame_surface = self.loading_frames[current_frame]
                frame_rect = frame_surface.get_rect()
                frame_rect.center = (self.vis_panel.rect.width // 2, self.vis_panel.rect.height // 2)
                self.vis_panel.surface.blit(frame_surface, frame_rect)

            elif self.state == State.PLAYING or self.state == State.PAUSED:
                self.vis_panel.surface.fill((232, 241, 242) if self.theme == 1 else (10, 12, 16))

                rate, chunk, freq_interval, log_vis_data, _, log_vis_data_divided, linear_vis_data, linear_vis_data_divided = self.vis_data

                if self.spectrum_mode == "log":
                    processed_vis_data = log_vis_data
                    processed_vis_data_divided = log_vis_data_divided
                else:
                    processed_vis_data = linear_vis_data
                    processed_vis_data_divided = linear_vis_data_divided

                processed_vis_data_max_val = (self.processed_vis_data_max_val[self.spectrum_mode])

                fps = rate / chunk

                if self.state == State.PAUSED:
                    curr = self.player.get_position_s(True)
                else:
                    curr = self.player.get_position_s()

                i = int(curr * fps - 30)
                if i > len(processed_vis_data) - 1 or self.player.get_finished():
                    self.continue_in_queue()
                    continue
                elif i < 0:
                    i = 0

                working_data_divided = [channel[i] for channel in processed_vis_data_divided]

                scale_value = 0.0

                if processed_vis_data_max_val > 0.0:
                    scale_value = (self.vis_panel.surface.get_height() / processed_vis_data_max_val)
                    working_data_divided = [channel * (scale_value / 2) for channel in working_data_divided]

                working_data_mono = list(np.mean(working_data_divided, axis=0))

                # basic
                if self.vis_type == 1:
                    self.__visualize(freq_interval, working_data_mono)

                # 3D-ish
                elif self.vis_type == 2:
                    vis_num = 12
                    self.__visualize_3d(freq_interval, processed_vis_data, i, vis_num, scale_value)

                # circle
                elif self.vis_type == 3:
                    self.__visualize_circle(freq_interval, working_data_mono, i)

                # circle 3D
                elif self.vis_type == 4:
                    self.__visualize_circle_3d(freq_interval, processed_vis_data, i, scale_value)

                # circle peaks
                elif self.vis_type == 5:
                    self.__visualize_circle_n_channels(freq_interval, working_data_mono, i, 1)

                # peaks stereo
                elif self.vis_type == 6:
                    if len(working_data_divided) == 1:
                        self.__visualize_circle_n_channels(freq_interval, (working_data_mono, working_data_mono), 180, 2)
                    else:
                        self.__visualize_circle_n_channels(freq_interval, (working_data_divided[0], working_data_divided[1]), 180, 2)

                # peaks surround (6 ch)
                elif self.vis_type == 7:
                    working_data_divided = list(working_data_divided)

                    if len(working_data_divided) < 6:
                        if len(working_data_divided) == 1:
                            working_data_divided.append(working_data_divided[0])

                        for _ in range(6 - len(working_data_divided)):
                            working_data_divided.append([0] * len(working_data_divided[0]))

                    self.__visualize_circle_n_channels(freq_interval, tuple(working_data_divided[:6]), 180, 6)

            # blit and flip; order of operations must be preserved.
            self.display.blit(self.vis_panel.surface, self.vis_panel.rect.topleft)
            self.display.blit(self.control_panel.surface, self.control_panel.rect.topleft)
            self.display.blit(self.vis_control_panel.surface, self.vis_control_panel.rect.topleft)
            pg.display.flip()

    def startup_queue_loaded(self, accessible_original_queue: list[str]) -> None:
        """
        Main-thread callback after saved paths have been checked in workers.
        """

        if not self._startup_restore_pending:
            return

        self._startup_restore_pending = False
        accessible = set(accessible_original_queue)

        self.original_queue = [path for path in self._startup_saved_original_queue if path in accessible]
        self.queue = [path for path in self._startup_saved_queue if path in accessible]

        saved = list(dict.fromkeys(self._startup_saved_original_queue + self._startup_saved_queue))
        self.missing_files = [path for path in saved if path not in accessible]
        self.missing_flag = bool(self.missing_files)

        self.currently_played_queue_index = 0
        self.control_panel.queue = self.queue.copy()

    def __set_song(self, path: str, bypass_loading=False) -> None:
        """
        Sets a new audio file for processing and playback.
        """

        self.curr_audio_file = path

        if not bypass_loading:
            self.process_retval = Queue()

            if self.worker_process is not None and self.worker_process.is_alive():
                self.worker_process.terminate()
                self.worker_process.join()

            self.worker_process = Process(target=get_vis_data,args=(self.curr_audio_file, self.process_retval))
            self.worker_process.start()
        else:
            self.player.seek(0)
            self.player.play()

    def change_song(self, path: str, bypass_loading=False, clicked=False) -> None:
        """
        Changes the currently playing audio file.
        """

        if path not in self.queue:
            return

        self.player.stop()
        self.currently_played_queue_index = self.queue.index(path)

        if not bypass_loading:
            self.state = State.DATA_LOADING
        if clicked:
            self.initial_data_loaded = False

        self.__set_song(path, bypass_loading)

    def change_eq(self, frequency: int, value: float) -> None:
        """
        Changes the gain of one equalizer band.
        """

        for filter_ in self.equalizer_board:
            if type(filter_) is PeakFilter and filter_.cutoff_frequency_hz == frequency:
                filter_.gain_db = value / 10
                self.freqs[frequency] = value

                center_freqs = np.array(list(self.freqs.keys()), dtype=np.float32)
                gains = np.array(list(self.freqs.values()), dtype=np.float32)
                active = np.abs(gains) > 1e-12

                self.vis_gains = compute_gains(self.vis_frequencies, center_freqs, gains, active, self.eq_q_factor)
                break

    def change_volume(self, value: float) -> None:
        """
        Sets volume of playback.
        """

        self.volume = value
        self.player.set_volume(value)

    def set_vis_type(self, type: int) -> None:
        """
        Sets currently displayed visualization type.
        """

        self.vis_type = type

    def toggle_spectrum_mode(self) -> None:
        """
        Switches between logarithmic and original linear spectrum data.
        """

        self.spectrum_mode = ("linear" if self.spectrum_mode == "log" else "log")

        self.vis_frequencies = (VIS_FREQUENCIES if self.spectrum_mode == "log" else LINEAR_VIS_FREQUENCIES)

        # Recalculate the EQ lookup for the newly selected frequency scale.
        center_freqs = np.array(list(self.freqs.keys()), dtype=np.float32)
        gains = np.array(list(self.freqs.values()), dtype=np.float32)
        active = np.abs(gains) > 1e-12

        self.vis_gains = compute_gains(self.vis_frequencies, center_freqs, gains, active, self.eq_q_factor)

        # Keep the button synchronized if this method is called elsewhere.
        if hasattr(self, "vis_control_panel"):
            self.vis_control_panel.set_spectrum_mode(self.spectrum_mode)

    def continue_in_queue(self, clicked_back=False, clicked_next=False) -> None:
        """
        Finds the next audio file to play and plays it.
        """

        if not self.queue:
            self.state = State.INITIAL
            return

        self.player.stop()

        if clicked_back or clicked_next:
            if self.repeat_one:
                self.change_song( self.curr_audio_file, bypass_loading=True)
                return

            if clicked_back:
                next_index = self.currently_played_queue_index - 1
            else:
                next_index = self.currently_played_queue_index + 1

            if next_index >= len(self.queue) - 1:
                next_index %= len(self.queue)
        else:
            if self.repeat_one:
                self.change_song( self.curr_audio_file, bypass_loading=True)
                return
            elif self.repeat_queue:
                next_index = (self.currently_played_queue_index + 1) % len(self.queue)
            else:
                if self.currently_played_queue_index == len(self.queue) - 1:
                    self.state = State.INITIAL
                    return

                next_index = self.currently_played_queue_index + 1

        if next_index < 0:
            next_index = len(self.queue) + next_index

        self.curr_audio_file = self.queue[next_index]
        self.currently_played_queue_index = next_index

        self.control_panel.currently_played_queue_index = next_index
        self.control_panel.mark_played()
        self.change_song(self.curr_audio_file)

    def play_pause(self) -> None:
        """
        Toggle playback.
        """

        if not self.curr_audio_file or self.state == State.INITIAL:
            return

        self.player.toggle_playback()
        self.state = State.PLAYING if self.player.get_busy() else State.PAUSED

    def queue_changed(self, new_queue: list, added: bool = False) -> None:
        """
        Notify the application that the audio queue has changed.
        """

        self._startup_restore_pending = False

        if added:
            self.original_queue += new_queue.copy()
            self.queue += new_queue.copy()

            if self.shuffle:
                random.shuffle(self.queue)
        else:
            self.player.stop()
            self.queue = new_queue.copy()
            self.original_queue = new_queue.copy()

            if self.shuffle:
                random.shuffle(self.queue)

            self.state = State.INITIAL
            self.initial_data_loaded = True
            self.currently_played_queue_index = 0

        self.control_panel.queue = self.queue.copy()

    def set_player_position(self, position: int) -> None:
        """
        Sets playback position based on a percentage in the range 0–100.
        """

        length = self.player.get_song_length_s()
        self.player.pause()
        self.player.seek((length / 100) * position)

        if self.state == State.PLAYING:
            self.player.play()

    def change_queue_behaviour(self, shuffle: int | None = None, repeat: int | None = None) -> None:
        """
        Changes repeat and shuffle behaviour.
        """

        if shuffle is not None:
            if shuffle == 1:
                self.shuffle = True
                self.original_queue = self.queue.copy()
                random.shuffle(self.queue)
            elif shuffle == 0:
                self.shuffle = False
                self.queue = self.original_queue.copy()

            self.control_panel.queue = self.queue.copy()

            if not self.initial_data_loaded and self.curr_audio_file in self.queue:
                self.currently_played_queue_index = self.queue.index(self.curr_audio_file)
                self.control_panel.currently_played_queue_index = (self.currently_played_queue_index)

            self.control_panel.mark_played()

        if repeat is not None:
            self.repeat_one = repeat == 1
            self.repeat_queue = repeat == 2

    def switch_theme(self) -> None:
        """
        Changes the application theme and rebuilds the UI.
        """

        self.theme = 1 - self.theme
        theme_path = "theme.json" if self.theme == 0 else "light_theme.json"

        self.manager.raw.get_theme().load_theme(theme_path)
        self.manager.raw.rebuild_all_from_changed_theme_data()

        icon_path = "icons/loadingDark" if self.theme == 1 else "icons/loadingLight"
        self.loading_frames = load_frames_folder(icon_path)

    def switch_language(self, language: str) -> None:
        """
        Changes the language of the application.
        """

        self.language = language
        self.manager.raw.set_locale(language)

        if language == "sk":
            pg.display.set_caption("Hudobný prehrávač")
        elif language == "en":
            pg.display.set_caption("Music player")

    def change_window_size(self, width: int, height: int) -> None:
        """
        Changes the Pygame window size.
        """

        if self.control_panel.is_loading:
            return

        self.screen_width = width
        self.screen_height = height
        self.display = pg.display.set_mode((width, height))

        self.manager.raw.clear_and_reset()
        self.manager.raw.set_window_resolution((width, height))

        self.control_panel.redraw(self.vis_start, self.screen_height, self.original_queue.copy())
        self.vis_panel.redraw(self.screen_width - self.vis_start, self.screen_height - 55)
        self.vis_control_panel.redraw(self.screen_width - self.vis_start, 55)

        self.control_panel.queue = self.queue.copy()
        self.control_panel.mark_played()


if __name__ == "__main__":
    freeze_support()

    # Imports here prevent them from initializing the application again
    # whenever multiprocessing spawns a child process.
    import pygame as pg
    import pygame_gui
    import random
    lazy import ctypes
    import json
    from pycaw.pycaw import AudioUtilities
    from pedalboard import Pedalboard, PeakFilter, Limiter, Gain
    from audio_player import AudioPlayer
    from thread_safe_ui_manager import ThreadSafeUIManager

    # The window should not scale automatically.
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    App()
