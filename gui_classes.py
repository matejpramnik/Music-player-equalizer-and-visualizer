from __future__ import annotations

lazy import os
lazy import threading
lazy import time
lazy import traceback
lazy from concurrent.futures import ThreadPoolExecutor
lazy from dataclasses import dataclass
lazy from io import BytesIO
lazy from typing import TYPE_CHECKING, Callable

import easygui
import pygame as pg
import pygame_gui
from tinytag import TinyTag

from music_player_equalizer_visualizer import State
from thread_safe_ui_manager import ThreadSafeUIManager

if TYPE_CHECKING:
    from music_player_equalizer_visualizer import App


@dataclass(frozen=True)
class SongData:
    """
    Metadata read in a worker; contains no pygame objects.
    """

    path: str
    title: str = "None"
    artist: str = "None"
    album: str = "None"
    image_data: bytes | None = None


def read_song_data(path: str) -> SongData | None:
    """
    Read one file outside the UI thread. Never touch pygame here.
    """

    try:
        if not os.path.exists(path):
            return None

        try:
            tag = TinyTag.get(path, image=True)
            image = tag.images.any

            return SongData(path=path,
                            title=f"{tag.title}",
                            artist=f"{tag.artist}",
                            album=f"{tag.album}",
                            image_data=image.data if image is not None else None,)
        except Exception as exc:
            # Keep an otherwise playable file, using its filename as the title.
            #print(f"Could not read metadata for {path!r}: {exc}")
            return SongData(path=path)

    except (OSError, ValueError) as exc:
        #print(f"Could not access {path!r}: {exc}")
        return None


@dataclass
class _UIBuildJob:
    generation: int
    records: list[SongData]
    index: int = 0
    y: int = 0


class Panel:
    def __init__(self, rect: pg.Rect, manager: ThreadSafeUIManager,):
        self.supported_extensions = [".wav", ".mp3", ".mp2", ".flac", ".ogg", ".m4a", ".aiff", ".wma",]

        self.rect = rect
        self.surface = pg.Surface((rect.width, rect.height), pg.SRCALPHA,)

        # Workers may use only thread_safe_manager. The raw manager and every
        # widget are used exclusively on pygame's main thread.
        self.thread_safe_manager = manager
        self.manager = manager.raw

        self.panel = pygame_gui.elements.UIPanel(relative_rect=rect,
                                                 manager=self.manager,
                                                 starting_height=1,
                                                 object_id=pygame_gui.core.ObjectID(class_id="@main_panels"),)

    def build_ui(self) -> None:
        pass

    def handle_event(self, event, app):
        pass

    def open_directory(self) -> str | None:
        return easygui.diropenbox("Choose a folder containing your audio", default=".",)

    def scan_directory(self, path: str | None) -> list[str]:
        """
        Worker-safe directory scan.

        This method does not access pygame objects.
        """

        result: list[str] = []

        if path is None:
            return result

        with os.scandir(path) as entries:
            for entry in entries:
                if entry.is_dir() or entry.is_symlink():
                    continue

                _, ext = os.path.splitext(entry.path)

                if ext.lower() in self.supported_extensions:
                    result.append(entry.path)

        return result

    def open_file(self) -> list[str]:
        paths = easygui.fileopenbox("Choose an audio file to add to your queue",
                                    filetypes=[["*.wav", "*.mp3", "*.mp2", "*.flac", "*.ogg", "*.m4a", "*.aiff", "*.wma", "Audio files",]],
                                    multiple=True,
                                    default="*.wav",)

        return [] if paths is None else paths

    def redraw(self, width: int, height: int) -> None:
        self.rect.update(self.rect.left, self.rect.top, width, height,)

        self.surface = pg.Surface((width, height), pg.SRCALPHA,)

        self.panel.kill()

        self.panel = pygame_gui.elements.UIPanel(relative_rect=self.rect,
                                                 manager=self.manager,
                                                 starting_height=1,
                                                 object_id=pygame_gui.core.ObjectID(class_id="@main_panels"),)


class MusicControlPanel(Panel):
    def __init__(self, rect: pg.Rect, manager: ThreadSafeUIManager, freqs: dict,
                 orig_queue: list, volume: float, shuffle: bool, repeat_one: bool, repeat_queue: bool,):
        super().__init__(rect, manager)

        self._queue = orig_queue.copy()
        self.freqs = freqs
        self.shuffle = shuffle
        self.repeat_one = repeat_one
        self.repeat_queue = repeat_queue
        self.volume = volume

        self._currently_played_queue_index = 0
        self.last_volume = volume
        self.playing_SongItem: SongItem | None = None

        self._displayed_paths: list[str] = []
        self._song_items: dict[str, SongItem] = {}
        self._record_cache: dict[str, SongData] = {}

        # One coordinator preserves queue order. Four readers make tag/artwork
        # I/O concurrent. Neither executor constructs pygame objects.
        self._coordinator = ThreadPoolExecutor(max_workers=1, thread_name_prefix="queue-loader",)

        self._metadata_readers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="metadata-reader",)

        self._generation_lock = threading.Lock()
        self._generation = 0
        self._closing = False

        self._load_active = False
        self._load_is_startup = False
        self._ui_job: _UIBuildJob | None = None

        # Pass [] at application startup. Saved paths are restored
        # asynchronously after the application can start drawing frames.
        self.build_ui(orig_queue)

    @property
    def queue(self) -> list:
        return self._queue

    @queue.setter
    def queue(self, q: list) -> None:
        self._queue = q.copy()

    @property
    def currently_played_queue_index(self) -> int:
        return self._currently_played_queue_index

    @currently_played_queue_index.setter
    def currently_played_queue_index(self, index: int) -> None:
        self._currently_played_queue_index = index

    @property
    def is_loading(self) -> bool:
        return self._load_active or self._ui_job is not None

    def _is_current(self, generation: int) -> bool:
        with self._generation_lock:
            return (not self._closing and generation == self._generation)

    def cancel_async_loading(self) -> None:
        """
        Main thread: invalidate worker callbacks and any partial UI job.
        """

        with self._generation_lock:
            self._generation += 1

        self._load_active = False
        self._load_is_startup = False
        self._ui_job = None

    def shutdown(self) -> None:
        with self._generation_lock:
            self._closing = True
            self._generation += 1

        self._load_active = False
        self._ui_job = None

        self._coordinator.shutdown(wait=False, cancel_futures=True,)

        self._metadata_readers.shutdown(wait=False, cancel_futures=True,)

    def load_directory_async(self, path: str, app: App, *, added: bool,) -> bool:
        return self._start_async_load(lambda: self.scan_directory(path), app, added=added,)

    def load_files_async(self, paths: list[str], app: App, *, added: bool,) -> bool:
        selected = [path for path in paths if os.path.splitext(path)[1].lower() in self.supported_extensions]

        return self._start_async_load(lambda: selected, app, added=added,)

    def restore_queue_async(self, paths: list[str], app: App,) -> bool:
        saved = list(paths)

        return self._start_async_load(lambda: saved, app, added=False, startup=True,)

    def _start_async_load(self, path_producer: Callable[[], list[str]], app: App, *, added: bool, startup: bool = False,) -> bool:
        """
        Main thread: start I/O and return immediately.
        """

        if self._closing or self._ui_job is not None:
            return False

        if self._load_active:
            # A user request may supersede startup restoration. Avoid
            # overlapping two ordinary user requests.
            if self._load_is_startup and not startup:
                self.cancel_async_loading()
            else:
                return False

        with self._generation_lock:
            self._generation += 1
            generation = self._generation

        self._load_active = True
        self._load_is_startup = startup

        try:
            self._coordinator.submit(self._coordinate_load, generation, path_producer, app, added, startup,)
        except RuntimeError:
            self._load_active = False
            return False

        return True

    def _coordinate_load(self, generation: int, path_producer: Callable[[], list[str]], app: App, added: bool, startup: bool,) -> None:
        """
        Worker thread: scan and read tags, then marshal results to the UI.
        """

        try:
            paths = path_producer()

            # Stable de-duplication prevents submitting the same slow file
            # more than once.
            paths = list(dict.fromkeys(paths))

            futures = [self._metadata_readers.submit(read_song_data, path,) for path in paths]

            records: list[SongData] = []

            for future in futures:
                if not self._is_current(generation):
                    # Cancel work that has not started. Already-running reads
                    # must finish before their worker becomes available again.
                    for pending in futures:
                        pending.cancel()
                    return

                try:
                    record = future.result()
                except Exception:
                    traceback.print_exc()
                    continue

                if record is not None:
                    records.append(record)

            if not self._is_current(generation):
                for pending in futures:
                    pending.cancel()
                return

            self.thread_safe_manager.run_on_main_thread(lambda: self._records_ready(generation, records, app, added, startup,))

        except Exception:
            traceback.print_exc()

            if self._is_current(generation):
                self.thread_safe_manager.run_on_main_thread(lambda: self._load_failed(generation))

    def _load_failed(self, generation: int) -> None:
        if self._is_current(generation):
            self._load_active = False
            self._load_is_startup = False

    def _records_ready(self, generation: int, records: list[SongData], app: App, added: bool, startup: bool,) -> None:
        """
        Main thread, entered through ThreadSafeUIManager's queue.
        """

        if not self._is_current(generation):
            return

        self._load_active = False
        self._load_is_startup = False

        for record in records:
            self._record_cache[record.path] = record

        if added:
            existing = set(self._displayed_paths)
            unique: list[SongData] = []

            for record in records:
                if record.path not in existing:
                    unique.append(record)
                    existing.add(record.path)

            records = unique

        accepted = [record.path for record in records]

        if not accepted:
            if startup:
                app.startup_queue_loaded([])
                self._clear_queue_items()
            return

        # Update application/playback state before exposing clickable items.
        if startup:
            app.startup_queue_loaded(accepted)
        else:
            app.queue_changed(accepted, added=added,)

        if not added:
            self._clear_queue_items()

        first_new_y = 87 * len(self._displayed_paths)
        self._displayed_paths.extend(accepted)

        self._ui_job = _UIBuildJob(generation=generation, records=records, y=first_new_y,)

    def service_ui_jobs(self, time_budget: float = 0.004,) -> None:
        """
        Main thread: create at most a frame's worth of SongItem widgets.
        """

        job = self._ui_job

        if job is None:
            return

        if not self._is_current(job.generation):
            self._ui_job = None
            return

        started = time.perf_counter()

        # Always create one item, then use the remaining budget. This
        # guarantees progress even if one item exceeds the budget.
        while job.index < len(job.records):
            record = job.records[job.index]

            item = self._create_song_item(record, job.y,)

            self._song_items[record.path] = item

            job.index += 1
            job.y += 87

            if time.perf_counter() - started >= time_budget:
                break

        self.queue_panel.update_containing_rect_position()

        if job.index >= len(job.records):
            self._ui_job = None

    def _create_song_item(self, record: SongData, y: int,) -> SongItem:
        return SongItem(rect=pg.Rect(0, y, self.surface.get_width() - 90, 85),
                        manager=self.manager,
                        song_name=record.title,
                        artist=record.artist,
                        album=record.album,
                        container=self.queue_panel.get_container(),
                        object_id="#SongItem_panel",
                        file_path=record.path,
                        image_data=record.image_data)

    def _new_queue_panel(self) -> None:
        self.queue_panel = (pygame_gui.elements.UIScrollingContainer(relative_rect=pg.Rect(65,
                                                                                           8,
                                                                                           self.surface.get_width() - 70,
                                                                                           self.surface.get_height() - 320),
                                                                    manager=self.manager,
                                                                    allow_scroll_y=True,
                                                                    allow_scroll_x=False,
                                                                    should_grow_automatically=True,
                                                                    container=self.panel,
                                                                    starting_height=1))

    def _clear_queue_items(self) -> None:
        if hasattr(self, "queue_panel"):
            self.queue_panel.kill()

        self._new_queue_panel()

        self._displayed_paths = []
        self._song_items = {}
        self.playing_SongItem = None

    def redraw(self, width, height, queue,):
        self.cancel_async_loading()
        super().redraw(width, height)
        self.build_ui(queue)

    def build_ui(self, queue: list) -> None:
        self.play_stop_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(0, self.surface.get_height() - 80, 60, 60),
            text="",
            manager=self.manager,
            container=self.panel,
            anchors={"centerx": "centerx"},
            object_id=pygame_gui.core.ObjectID(class_id="@control_buttons",
                                            object_id="#play_button"))

        self.next_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(55, self.surface.get_height() - 70, 40, 40),
            text="",
            manager=self.manager,
            container=self.panel,
            anchors={"centerx": "centerx"},
            object_id=pygame_gui.core.ObjectID(class_id="@control_buttons",
                                               object_id="#next_button"))

        self.previous_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(-55, self.surface.get_height() - 70, 40, 40),
            text="",
            manager=self.manager,
            container=self.panel,
            anchors={"centerx": "centerx"},
            object_id=pygame_gui.core.ObjectID(class_id="@control_buttons",
                                               object_id="#previous_button"))

        self.shuffle_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(160, self.surface.get_height() - 70, 40, 40),
            text="",
            manager=self.manager,
            container=self.panel,
            anchors={"centerx": "centerx"},
            object_id=pygame_gui.core.ObjectID(class_id="@control_buttons",
                                               object_id=("#shuffle_enabled_button"
                                                          if self.shuffle
                                                          else "#shuffle_disabled_button")))

        self.repeat_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(215, self.surface.get_height() - 70, 40, 40),
            text="",
            manager=self.manager,
            container=self.panel,
            anchors={"centerx": "centerx"},
            object_id=pygame_gui.core.ObjectID(class_id="@control_buttons",
                                               object_id=("#repeat_one_button"
                                                          if self.repeat_one else "#repeat_enabled_button"
                                                          if self.repeat_queue else "#repeat_disabled_button")))

        self.volume_slider = Slider(
            relative_rect=pg.Rect(-180, self.surface.get_height() - 60, 85, 20),
            manager=self.manager,
            container=self.panel,
            start_value=self.volume,
            value_range=(0, 1),
            click_increment=0.01,
            anchors={"centerx": "centerx"},
            object_id=pygame_gui.core.ObjectID(object_id="#volume_slider",
                                               class_id="@sliders"))

        self.volume_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(-240, self.surface.get_height() - 70, 40, 40),
            text="",
            manager=self.manager,
            container=self.panel,
            anchors={"centerx": "centerx"},
            object_id=pygame_gui.core.ObjectID(class_id="@control_buttons",
                                               object_id="#volume_button"))

        self.song_name_label = pygame_gui.elements.UILabel(
            relative_rect=pg.Rect(0, self.play_stop_btn.rect.top - 125, -1, -1),
            text="",
            manager=self.manager,
            container=self.panel,
            anchors={"centerx": "centerx"},
            object_id=pygame_gui.core.ObjectID(class_id="@SongItem_labels",
                                               object_id="#huge_label"))

        self.artist_album_label = pygame_gui.elements.UILabel(
            relative_rect=pg.Rect(0, self.song_name_label.rect.bottom + 10, -1, -1),
            text="",
            manager=self.manager,
            container=self.panel,
            anchors={"centerx": "centerx"},
            object_id=pygame_gui.core.ObjectID(class_id="@SongItem_labels",
                                               object_id="#big_label"))

        self.file_progress = Slider(
            relative_rect=pg.Rect(0, self.artist_album_label.rect.bottom + 20, 320, 25),
            container=self.panel,
            manager=self.manager,
            value_range=(0, 10000),
            click_increment=5,
            start_value=0,
            anchors={"centerx": "centerx"},
            object_id=pygame_gui.core.ObjectID(object_id="#audio_file_progress_slider",
                                               class_id="@sliders"))

        self.time_progress_label = TimeUILabel(
            relative_rect=pg.Rect(-200, self.artist_album_label.rect.bottom + 20, 120, 25),
            container=self.panel,
            manager=self.manager,
            anchors={"centerx": "centerx"},
            object_id=pygame_gui.core.ObjectID(object_id="#normal_label"))

        self.full_time_label = TimeUILabel(
            relative_rect=pg.Rect(200, self.artist_album_label.rect.bottom + 20, 120, 25),
            container=self.panel,
            manager=self.manager,
            anchors={"centerx": "centerx"},
            object_id=pygame_gui.core.ObjectID(object_id="#normal_label"))

        self._new_queue_panel()

        if queue:
            # Synchronous compatibility/redraw path. No tag or filesystem I/O:
            # cached metadata is reused where available.
            self._rebuild_queue_items_from_cache(queue)

        # ------------------------------------------------------------- #
        # Burger menu
        # ------------------------------------------------------------- #

        self.burger_menu_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(12, 12, 40, 40),
            text="",
            manager=self.manager,
            starting_height=11,
            container=self.panel,
            object_id=pygame_gui.core.ObjectID(class_id="@control_buttons",
                                               object_id="#burger_menu_button"))

        self.burger_menu_panel = pygame_gui.elements.UIPanel(
            relative_rect=pg.Rect(0, 0, 390, 480),
            manager=self.manager,
            starting_height=10,
            container=self.panel,
            object_id=pygame_gui.core.ObjectID(class_id="@menu_panels",
                                               object_id="#burger_menu_panel"))

        self.burger_menu_panel.hide()

        self.open_dir_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(70, 12, self.burger_menu_panel.rect.width - 80, 60),
            text="translations.open_dir_btn",
            manager=self.manager,
            container=self.burger_menu_panel,
            object_id=pygame_gui.core.ObjectID(class_id="@menu_choice_buttons",
                                               object_id="#open_dir_choice"))

        self.add_dir_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(70, self.open_dir_btn.rect.bottom, self.burger_menu_panel.rect.width - 80, 60),
            text="translations.add_dir_btn",
            manager=self.manager,
            container=self.burger_menu_panel,
            object_id=pygame_gui.core.ObjectID(class_id="@menu_choice_buttons",
                                               object_id="#add_dir_choice"))

        self.open_file_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(70, self.add_dir_btn.rect.bottom, self.burger_menu_panel.rect.width - 80, 60),
            text="translations.open_file_btn",
            manager=self.manager,
            container=self.burger_menu_panel,
            object_id=pygame_gui.core.ObjectID(class_id="@menu_choice_buttons",
                                               object_id="#open_file_choice"))

        self.toggle_eq_panel_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(70, self.open_file_btn.rect.bottom, self.burger_menu_panel.rect.width - 80, 60),
            text="translations.toggle_eq_panel_btn",
            manager=self.manager,
            container=self.burger_menu_panel,
            object_id=pygame_gui.core.ObjectID(class_id="@menu_choice_buttons",
                                               object_id="#eq_choice"))

        self.switch_theme_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(70, self.toggle_eq_panel_btn.rect.bottom, self.burger_menu_panel.rect.width - 80, 60),
            text="translations.switch_theme_btn",
            manager=self.manager,
            container=self.burger_menu_panel,
            object_id=pygame_gui.core.ObjectID(class_id="@menu_choice_buttons",
                                               object_id="#switch_theme_choice"))

        self.window_size_menu_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(70, self.switch_theme_btn.rect.bottom, self.burger_menu_panel.rect.width - 80, 60),
            text="translations.window_size_menu_btn",
            manager=self.manager,
            container=self.burger_menu_panel,
            object_id=pygame_gui.core.ObjectID(class_id="@menu_choice_buttons",
                                               object_id="#window_size_menu_choice"))

        self.window_size_menu_panel = pygame_gui.elements.UIPanel(
            relative_rect=pg.Rect(self.burger_menu_panel.rect.right, self.window_size_menu_btn.rect.top, 200, 190),
            manager=self.manager,
            starting_height=10,
            container=self.panel,
            object_id=pygame_gui.core.ObjectID(class_id="@menu_panels",
                                               object_id="#submenu_panel"))

        self.window_size_menu_panel.hide()

        self.small_window_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(10, 12, self.window_size_menu_panel.rect.width - 25, 50),
            text="translations.small_window_btn",
            manager=self.manager,
            container=self.window_size_menu_panel,
            object_id=pygame_gui.core.ObjectID(class_id="@menu_choice_buttons",
                                               object_id="#small_win_choice"))

        self.medium_window_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(10, self.small_window_btn.get_relative_rect().bottom + 5, self.window_size_menu_panel.rect.width - 25, 50),
            text="translations.medium_window_btn",
            manager=self.manager,
            container=self.window_size_menu_panel,
            object_id=pygame_gui.core.ObjectID(class_id="@menu_choice_buttons",
                                               object_id="#med_win_choice"))

        self.large_window_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(10, self.medium_window_btn.get_relative_rect().bottom + 5, self.window_size_menu_panel.rect.width - 25, 50),
            text="translations.large_window_btn",
            manager=self.manager,
            container=self.window_size_menu_panel,
            object_id=pygame_gui.core.ObjectID(class_id="@menu_choice_buttons",
                                               object_id="#large_win_choice"))

        self.language_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(70, self.window_size_menu_btn.rect.bottom, self.burger_menu_panel.rect.width - 80, 60),
            text="translations.language_btn",
            manager=self.manager,
            container=self.burger_menu_panel,
            object_id=pygame_gui.core.ObjectID(class_id="@menu_choice_buttons",
                                               object_id="#language_choice"))

        self.language_menu_panel = pygame_gui.elements.UIPanel(
            relative_rect=pg.Rect(self.burger_menu_panel.rect.right, self.language_btn.rect.top, 200, 130),
            manager=self.manager,
            starting_height=10,
            container=self.panel,
            object_id=pygame_gui.core.ObjectID(class_id="@menu_panels",
                                               object_id="#submenu_panel"))

        self.language_menu_panel.hide()

        self.english_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(10,  12, self.language_menu_panel.rect.width - 25, 50),
            text="translations.english_btn",
            manager=self.manager,
            container=self.language_menu_panel,
            object_id=pygame_gui.core.ObjectID(class_id="@menu_choice_buttons",
                                               object_id="#english_choice"))

        self.slovak_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(10, self.english_btn.get_relative_rect().bottom + 5,  self.language_menu_panel.rect.width - 25, 50),
            text="translations.slovak_btn",
            manager=self.manager,
            container=self.language_menu_panel,
            object_id=pygame_gui.core.ObjectID(class_id="@menu_choice_buttons",
                                               object_id="#slovak_choice"))

        # ------------------------------------------------------------- #
        # Equalizer panel
        # ------------------------------------------------------------- #

        self.eq_panel = pygame_gui.elements.UIPanel(
            relative_rect=pg.Rect(15, 0, self.surface.get_width() - 20, self.surface.get_height() - 230),
            manager=self.manager,
            container=self.panel,
            starting_height=5,
            object_id=pygame_gui.core.ObjectID(class_id="@main_panels",
                                               object_id="#eq_panel"))

        self.eq_panel.hide()

        self.eq_cross_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(40, 12, 40, 40),
            text="",
            manager=self.manager,
            container=self.eq_panel,
            starting_height=2,
            object_id=pygame_gui.core.ObjectID(class_id="@control_buttons",
                                               object_id="#cross_button"))

        self.flat_preset_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(0, 115, 75, 40),
            text="translations.flat_preset_btn",
            manager=self.manager,
            container=self.eq_panel,
            starting_height=2,
            object_id=pygame_gui.core.ObjectID(class_id="@text_buttons"))

        self.v_shape_preset_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(0, self.flat_preset_btn.rect.bottom + 20, 75, 40),
            text="translations.v_shape_preset_btn",
            manager=self.manager,
            container=self.eq_panel,
            starting_height=2,
            object_id=pygame_gui.core.ObjectID(class_id="@text_buttons"))

        self.clarity_preset_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(0, self.v_shape_preset_btn.rect.bottom + 20, 75, 40),
            text="translations.clarity_preset_btn",
            manager=self.manager,
            container=self.eq_panel,
            starting_height=2,
            object_id=pygame_gui.core.ObjectID(class_id="@text_buttons"))

        self.bass_preset_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(0, self.clarity_preset_btn.rect.bottom + 20, 75, 40),
            text="translations.bass_preset_btn",
            manager=self.manager,
            container=self.eq_panel,
            starting_height=2,
            object_id=pygame_gui.core.ObjectID(class_id="@text_buttons"))

        self.vocal_preset_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(0, self.bass_preset_btn.rect.bottom + 20, 75, 40),
            text="translations.vocal_preset_btn",
            manager=self.manager,
            container=self.eq_panel,
            starting_height=2,
            object_id=pygame_gui.core.ObjectID(class_id="@text_buttons"))

        self.eq_sliders = []
        y = 5

        for freq, gain in self.freqs.items():
            slider_panel = EqualizerSliderPanel(
                rect=pg.Rect(-30, y, 420, 50),
                manager=self.manager,
                container=self.eq_panel,
                frequency=freq,
                start_value=gain,
                anchors={"centerx": "centerx"},
                object_id="#eq_slider_panel")

            self.eq_sliders.append(slider_panel)
            y += 50

    def _rebuild_queue_items_from_cache(self, paths: list[str]) -> None:
        self._clear_queue_items()

        y = 0

        for path in dict.fromkeys(paths):
            record = self._record_cache.get(
                path,
                SongData(path=path),
            )

            self._song_items[path] = self._create_song_item(
                record,
                y,
            )

            self._displayed_paths.append(path)
            y += 87

        self.queue_panel.update_containing_rect_position()

    def set_queue(self, new_queue: list) -> bool:
        """
        Synchronous compatibility API.

        Performs no tag or filesystem I/O. Normal queue loading should use
        load_directory_async() or load_files_async().
        """

        if not new_queue:
            return False

        self._rebuild_queue_items_from_cache(new_queue)
        return True

    def add_to_queue(self, new_queue: list) -> bool:
        """
        Synchronous compatibility API.

        Performs no tag or filesystem I/O.
        """

        existing = set(self._displayed_paths)
        added = False
        y = 87 * len(self._displayed_paths)

        for path in new_queue:
            if path in existing:
                continue

            record = self._record_cache.get(path, SongData(path=path))

            self._song_items[path] = self._create_song_item(record, y)

            self._displayed_paths.append(path)
            existing.add(path)

            y += 87
            added = True

        self.queue_panel.update_containing_rect_position()
        return added

    def mark_played(self) -> None:
        if self.playing_SongItem is not None:
            try:
                self.playing_SongItem.change_object_id(pygame_gui.core.ObjectID(object_id="#SongItem_panel"))
            except (AttributeError, RuntimeError):
                pass

            self.playing_SongItem = None

        if not self._queue:
            return

        if not (0 <= self._currently_played_queue_index < len(self._queue)):
            return

        path = self._queue[self._currently_played_queue_index]

        item = self._song_items.get(path)

        if item is None:
            return

        item.change_object_id(pygame_gui.core.ObjectID(object_id="#playing_SongItem_panel"))

        self.playing_SongItem = item
        self.song_name_label.set_text(item.song_name)
        self.artist_album_label.set_text(f"{item.artist} {item.album}")

    def update_ui(self, state: State, file_pos_s: float, file_length_s: float) -> None:
        index = self._currently_played_queue_index
        rep_queue = self.repeat_queue
        rep_one = self.repeat_one
        q_len = len(self._queue)
        state_name = state.name

        # Next/previous button visibility.
        if (index == q_len - 1 and self.next_btn.visible and not rep_queue and not rep_one):
            self.next_btn.hide()
        elif ((index < q_len - 1 or rep_queue or rep_one) and not self.next_btn.visible and q_len != 1):
            self.next_btn.show()

        if (index == 0 and self.previous_btn.visible and not rep_queue and not rep_one):
            self.previous_btn.hide()
        elif ((index > 0 or rep_queue or rep_one) and not self.previous_btn.visible and q_len != 1):
            self.previous_btn.show()

        # Speaker/mute button.
        if (self.volume == 0.0 and "#volume_button" in self.volume_btn.get_object_ids()):
            self.volume_btn.change_object_id(pygame_gui.core.ObjectID(class_id="@control_buttons",
                                                                      object_id="#mute_button"))
        elif (self.volume > 0.0 and "#mute_button" in self.volume_btn.get_object_ids()):
            self.volume_btn.change_object_id(pygame_gui.core.ObjectID(class_id="@control_buttons",
                                                                      object_id="#volume_button"))

        # File progress. Factor 10000 avoids coarse rounding.
        if state_name == "PLAYING" and file_length_s > 0:
            wiper_val = min(10000, (file_pos_s / file_length_s) * 10000)

            self.file_progress.set_current_value(wiper_val)

        if state_name in ("PLAYING", "PAUSED"):
            pos = self.file_progress.get_current_value()

            self.time_progress_label.update_time((file_length_s / 10000) * pos)

            self.full_time_label.update_time(file_length_s)

        if (state_name == "PLAYING" and "#play_button" in self.play_stop_btn.get_object_ids()):
            self.play_stop_btn.change_object_id(pygame_gui.core.ObjectID(class_id="@control_buttons",
                                                                         object_id="#pause_button"))
        elif (state_name != "PLAYING" and "#pause_button" in self.play_stop_btn.get_object_ids()):
            self.play_stop_btn.change_object_id(pygame_gui.core.ObjectID(class_id="@control_buttons",
                                                                         object_id="#play_button"))

        if (not self.song_name_label.visible and state_name != "INITIAL"):
            self.next_btn.show()
            self.previous_btn.show()
            self.song_name_label.show()
            self.artist_album_label.show()

        if state_name == "DATA_LOADING":
            self.play_stop_btn.hide()
            self.file_progress.hide()
            self.time_progress_label.hide()
            self.full_time_label.hide()

        elif (state_name in ("PLAYING", "PAUSED") and not self.play_stop_btn.visible):
            self.play_stop_btn.show()
            self.file_progress.show()
            self.time_progress_label.show()
            self.full_time_label.show()

        elif state_name == "INITIAL":
            self.play_stop_btn.hide()
            self.file_progress.hide()
            self.time_progress_label.hide()
            self.full_time_label.hide()
            self.next_btn.hide()
            self.previous_btn.hide()
            self.song_name_label.hide()
            self.artist_album_label.hide()

            if self.playing_SongItem is not None:
                self.playing_SongItem.change_object_id(pygame_gui.core.ObjectID(object_id="#SongItem_panel"))
                self.playing_SongItem = None

    def _set_eq_preset(self, app: App, gains: list[int]) -> None:
        for slider_panel, gain in zip(self.eq_sliders, gains):
            slider_panel.slider.set_current_value(gain)
            app.change_eq(slider_panel.frequency, gain)
            self.freqs[slider_panel.frequency] = gain

    def handle_event(self, event: pg.Event, app: App):
        super().handle_event(event, app)

        if event.type == pygame_gui.UI_BUTTON_PRESSED:
            element = event.ui_element

            if element == self.play_stop_btn:
                app.play_pause()

            elif element == self.eq_cross_btn:
                self.eq_panel.hide()
                self.queue_panel.show()

            elif element == self.volume_btn:
                if ("#volume_button" in self.volume_btn.object_ids):
                    app.change_volume(0.0)
                    self.last_volume = self.volume
                    self.volume = 0.0
                    self.volume_slider.set_current_value(0.0)
                    self.volume_btn.change_object_id(pygame_gui.core.ObjectID(class_id="@control_buttons",
                                                                              object_id="#mute_button"))

                elif ("#mute_button" in self.volume_btn.object_ids and self.last_volume > 0.0):
                    self.volume = self.last_volume
                    app.change_volume(self.volume)
                    self.volume_slider.set_current_value(self.volume)
                    self.volume_btn.change_object_id(pygame_gui.core.ObjectID(class_id="@control_buttons",
                                                                              object_id="#volume_button"))

            elif element == self.shuffle_btn:
                if ("#shuffle_disabled_button" in self.shuffle_btn.object_ids):
                    self.shuffle_btn.change_object_id(pygame_gui.core.ObjectID(class_id="@control_buttons",
                                                                               object_id="#shuffle_enabled_button"))
                    app.change_queue_behaviour(shuffle=1)
                    self.shuffle = True

                elif ("#shuffle_enabled_button" in self.shuffle_btn.object_ids):
                    self.shuffle_btn.change_object_id( pygame_gui.core.ObjectID(class_id="@control_buttons",
                                                                                object_id="#shuffle_disabled_button"))
                    app.change_queue_behaviour(shuffle=0)
                    self.shuffle = False

            elif element == self.repeat_btn:
                if ("#repeat_disabled_button" in self.repeat_btn.object_ids):
                    object_id = "#repeat_enabled_button"
                    app.change_queue_behaviour(repeat=2)
                    self.repeat_queue = True
                    self.repeat_one = False

                elif ("#repeat_enabled_button" in self.repeat_btn.object_ids):
                    object_id = "#repeat_one_button"
                    app.change_queue_behaviour(repeat=1)
                    self.repeat_queue = False
                    self.repeat_one = True

                else:
                    object_id = "#repeat_disabled_button"
                    app.change_queue_behaviour(repeat=0)
                    self.repeat_queue = False
                    self.repeat_one = False

                self.repeat_btn.change_object_id(pygame_gui.core.ObjectID(class_id="@control_buttons",
                                                                          object_id=object_id))

            elif element == self.next_btn:
                if len(self._queue) > 1:
                    app.continue_in_queue(clicked_next=True)

            elif element == self.previous_btn:
                if len(self._queue) > 1:
                    app.continue_in_queue(clicked_back=True)

            elif element == self.burger_menu_btn:
                if self.burger_menu_panel.visible:
                    self.burger_menu_panel.hide()
                else:
                    self.burger_menu_panel.show()

            elif element == self.window_size_menu_btn:
                if self.window_size_menu_panel.visible:
                    self.window_size_menu_panel.hide()
                else:
                    self.language_menu_panel.hide()
                    self.window_size_menu_panel.show()

            elif element == self.language_btn:
                if self.language_menu_panel.visible:
                    self.language_menu_panel.hide()
                else:
                    self.window_size_menu_panel.hide()
                    self.language_menu_panel.show()

            elif element in (self.open_dir_btn, self.open_file_btn, self.add_dir_btn):
                self.burger_menu_panel.hide()

                if element in (self.open_dir_btn, self.add_dir_btn):
                    self.eq_panel.hide()
                    self.queue_panel.show()

                if (self.is_loading and not self._load_is_startup):
                    return

                if element == self.open_file_btn:
                    paths = self.open_file()
                    if paths:
                        self.load_files_async(paths, app, added=True)
                else:
                    path = self.open_directory()
                    if path:
                        self.load_directory_async(path, app, added=(element == self.add_dir_btn))

            elif element == self.toggle_eq_panel_btn:
                self.burger_menu_panel.hide()

                if self.eq_panel.visible == 1:
                    self.eq_panel.hide()
                    self.queue_panel.show()
                else:
                    self.queue_panel.hide()
                    self.eq_panel.show()

            elif element == self.switch_theme_btn:
                self.burger_menu_panel.hide()
                app.switch_theme()

            elif element == self.english_btn:
                self.burger_menu_panel.hide()
                self.language_menu_panel.hide()
                app.switch_language("en")

            elif element == self.slovak_btn:
                self.burger_menu_panel.hide()
                self.language_menu_panel.hide()
                app.switch_language("sk")

            elif element == self.small_window_btn:
                app.change_window_size(1300, 790)

            elif element == self.medium_window_btn:
                app.change_window_size(1600, 960)

            elif element == self.large_window_btn:
                app.change_window_size(1920, 1020)

            elif element == self.flat_preset_btn:
                self._set_eq_preset(app, [0] * 10)

            elif element == self.v_shape_preset_btn:
                self._set_eq_preset(app, [80, 60, 40, 15, 5, 5, 15, 40, 60, 80])

            elif element == self.clarity_preset_btn:
                self._set_eq_preset(app, [40, 30, 10, -20, -20, 0, 15, 20, 10, 10])

            elif element == self.bass_preset_btn:
                self._set_eq_preset(app, [80, 65, 30, 20, 0, -5, 5, 15, 10, 0])

            elif element == self.vocal_preset_btn:
                self._set_eq_preset(app, [0, 0, 0, 20, 60, 70, 70, 60, 20, 0])

            elif ("#reset_single_button" in element.object_ids):
                element.parent_element.slider.set_current_value(0)

                app.change_eq(element.parent_element.frequency, 0)

            elif type(element) is TransparentUIButton:
                # The application queue already contains all accepted paths,
                # but wait until every corresponding item has been built.
                if self._ui_job is not None:
                    return

                path = element.path

                if path in self._queue:
                    self._currently_played_queue_index = (self._queue.index(path))
                    self.mark_played()
                    app.change_song(path, clicked=True)

        elif (
            event.type
            == pygame_gui.UI_HORIZONTAL_SLIDER_MOVED
        ):
            element = event.ui_element

            if "#eq_slider" in element.object_ids:
                freq = (
                    element.parent_element
                    .parent_element.frequency
                )

                value = event.value

                element.parent_element.set_current_value(value)
                app.change_eq(freq, value)
                self.freqs[freq] = value

            elif "#volume_slider" in element.object_ids:
                value = event.value

                self.volume = value
                self.last_volume = value
                self.volume_slider.set_current_value(value)
                app.change_volume(value)

            elif (
                "#audio_file_progress_slider"
                in element.object_ids
            ):
                value = event.value / 100

                element.parent_element._set_line_length()
                app.set_player_position(value)

        elif event.type == pg.MOUSEBUTTONDOWN:
            window_open = self.window_size_menu_panel.visible
            language_open = self.language_menu_panel.visible
            burger_open = self.burger_menu_panel.visible

            if not window_open and not language_open:
                if (
                    burger_open
                    and not self.burger_menu_panel.rect.collidepoint(
                        event.pos
                    )
                ):
                    self.burger_menu_panel.hide()

            elif (
                not self.burger_menu_panel.rect.collidepoint(
                    event.pos
                )
                and not self.window_size_menu_panel.rect.collidepoint(
                    event.pos
                )
                and not self.language_menu_panel.rect.collidepoint(
                    event.pos
                )
            ):
                self.language_menu_panel.hide()
                self.window_size_menu_panel.hide()
                self.burger_menu_panel.hide()

    def handle_scrolling(self, event: pg.Event) -> None:
        if self.queue_panel.vert_scroll_bar is None:
            return

        current_y = -self.queue_panel.scrollable_container.relative_rect.y

        max_scroll = max(0, self.queue_panel.scrolling_height - self.queue_panel._view_container.rect.height)

        new_y = max(0, min(current_y - event.y * 30, max_scroll))

        self.queue_panel.scrollable_container.set_relative_position(
            (self.queue_panel.scrollable_container.relative_rect.x, -new_y))

        if self.queue_panel.scrolling_height > 0:
            self.queue_panel.vert_scroll_bar.set_scroll_from_start_percentage(
                new_y / self.queue_panel.scrolling_height)

            # Stop the scrolling container's momentum.
            self.queue_panel.vert_scroll_bar.rebuild()


class VisPanel(Panel):
    def __init__(self, rect, manager):
        super().__init__(rect, manager)


class VisControlPanel(Panel):
    def __init__(self, rect, manager, spectrum_mode="log"):
        self.spectrum_mode = spectrum_mode
        super().__init__(rect, manager)
        self.build_ui()

    def build_ui(self):
        btn_width = 76
        btn_height = self.surface.get_height() - 16
        btn_top = 12

        buttons = [("basic_vis_btn", "translations.basic_vis_btn"),
                   ("vis_3d_btn", "3D"),
                   ("circle_vis_btn", "translations.circle_vis_btn"),
                   ("pulse_vis_btn", "translations.pulse_vis_btn"),
                   ("peak_vis_btn", "translations.peak_vis_btn"),
                   ("stereo_vis_btn", "Stereo"),
                   ("surround_vis_btn", "Surround"),
                   ("spectrum_scale_btn", "")]

        # Recalculate the spacing for eight buttons instead of seven.
        btn_offset = (self.surface.get_width() - len(buttons) * btn_width) / (len(buttons) + 1)
        previous = None

        for name, text in buttons:
            x = (btn_offset if previous is None else previous.get_relative_rect().right + btn_offset)

            if name == "spectrum_scale_btn":
                # The text describes the mode that clicking will select.
                text = ("Linear" if self.spectrum_mode == "log" else "Log")

            button = pygame_gui.elements.UIButton(
                relative_rect=pg.Rect(x, btn_top, btn_width, btn_height),
                text=text,
                manager=self.manager,
                container=self.panel,
                object_id=pygame_gui.core.ObjectID(class_id="@text_buttons"))

            setattr(self, name, button)
            previous = button

    def set_spectrum_mode(self, mode: str) -> None:
        """
        Synchronizes the toggle button with the application state.
        """

        self.spectrum_mode = mode
        self.spectrum_scale_btn.set_text("Linear" if mode == "log" else "Log")

    def handle_event(self, event: pg.Event, app: App):
        if event.type != pygame_gui.UI_BUTTON_PRESSED:
            return

        if event.ui_element == self.spectrum_scale_btn:
            app.toggle_spectrum_mode()
            return

        vis_types = {self.basic_vis_btn: 1,
                     self.vis_3d_btn: 2,
                     self.circle_vis_btn: 3,
                     self.pulse_vis_btn: 4,
                     self.peak_vis_btn: 5,
                     self.stereo_vis_btn: 6,
                     self.surround_vis_btn: 7}

        vis_type = vis_types.get(event.ui_element)

        if vis_type is not None:
            app.set_vis_type(vis_type)

    def redraw(self, width, height):
        super().redraw(width, height)
        self.build_ui()


class SongItem(pygame_gui.elements.UIPanel):
    def __init__(self,
        rect,
        manager,
        song_name: str,
        artist: str,
        album: str,
        object_id: pygame_gui.core.ObjectID,
        file_path: str,
        container: pygame_gui.core.UIContainer | None = None,
        image_data: bytes | None = None):

        super().__init__(relative_rect=rect, manager=manager, container=container, object_id=object_id)

        self.file_path = file_path
        self.song_name = (os.path.basename(file_path) if song_name == "None" else song_name)

        self.artist = (artist if artist != "None" else "")

        self.album = (f"- {album}" if album != "None" else "")

        song_name_y = (32 if song_name == "None" else 19)

        self.build_ui(rect, manager, file_path, image_data, song_name_y)

    def build_ui(self, rect, manager, file_path, image_data, song_name_y):
        # Artwork bytes were read in the worker. Pygame image decoding and
        # scaling remain on the main thread.
        try:
            if image_data is not None:
                image_surface = pg.image.load(BytesIO(image_data))
            else:
                image_surface = pg.image.load("icons/cd.png")

            image_surface = pg.transform.smoothscale(image_surface, (64, 64))

        except (pg.error, OSError, ValueError):
            image_surface = pg.image.load("icons/cd.png")
            image_surface = pg.transform.smoothscale(image_surface, (64, 64))

        self.icon = pygame_gui.elements.UIImage(
            relative_rect=pg.Rect(16, 0, 64, 64),
            image_surface=image_surface,
            manager=manager,
            container=self,
            anchors={"centery": "centery"})

        # Transparent button covering the whole panel.
        self.click_area = TransparentUIButton(
            relative_rect=pg.Rect(-1, -1, rect.width + 2, rect.height + 2),
            text="",
            manager=manager,
            container=self,
            starting_height=2,
            object_id="#transparent_button",
            path=file_path)

        text_x = 96

        self.song_name_label = pygame_gui.elements.UILabel(
            relative_rect=pg.Rect(text_x, song_name_y, -1, 25),
            text=self.song_name,
            manager=manager,
            container=self,
            object_id=pygame_gui.core.ObjectID(class_id="@SongItem_labels",
                                               object_id="#big_label"))

        self.artist_label = pygame_gui.elements.UILabel(
            relative_rect=pg.Rect(text_x, 45, -1, 22),
            text=self.artist,
            manager=manager,
            container=self,
            object_id=pygame_gui.core.ObjectID(class_id="@SongItem_labels",
                                               object_id="#normal_label"))

        self.album_label = pygame_gui.elements.UILabel(
            relative_rect=pg.Rect(self.artist_label.relative_rect.right + 4, 45, -1, 22),
            text=self.album,
            manager=manager,
            container=self,
            object_id=pygame_gui.core.ObjectID(class_id="@SongItem_labels",
                                               object_id="#normal_label"))


class TransparentUIButton(pygame_gui.elements.UIButton):
    def __init__(self, relative_rect, text, manager, container, starting_height, object_id, path):
        super().__init__(relative_rect=relative_rect,
                         text=text,
                         manager=manager,
                         container=container,
                         starting_height=starting_height,
                         object_id=object_id)

        self.path = path


class EqualizerSliderPanel(pygame_gui.elements.UIPanel):
    def __init__(self, rect, manager, container, object_id, start_value: int, anchors, frequency: int):
        super().__init__(relative_rect=rect,
                          manager=manager,
                          container=container,
                          object_id=object_id,
                          anchors=anchors)

        self.frequency = frequency
        self.build_ui(rect, manager, start_value)
        self.current_value = self.slider.get_current_value()

    def build_ui(self, rect, manager, start_value):
        self.slider = Slider(
            relative_rect=pg.Rect(80, -2, rect.width - 110, 24),
            value_range=(-120, 120),
            start_value=start_value,
            container=self,
            parent_element=self,
            anchors={"centery": "centery"},
            object_id=pygame_gui.core.ObjectID(object_id="#eq_slider",
                                               class_id="@sliders"),
            manager=manager,
            click_increment=5)

        freq = (str(self.frequency) if self.frequency < 1000 else str(round(self.frequency / 1000, 1)) + "k")

        self.label = pygame_gui.elements.UILabel(
            relative_rect=pg.Rect(0, 0, 72, 25),
            manager=manager,
            container=self,
            anchors={"centery": "centery"},
            object_id=pygame_gui.core.ObjectID(object_id="#eq_label"),
            text=freq + " Hz")

        self.reset_btn = pygame_gui.elements.UIButton(
            relative_rect=pg.Rect(rect.width - 30, 0, 30, 30),
            manager=manager,
            container=self,
            parent_element=self,
            anchors={"centery": "centery"},
            object_id=pygame_gui.core.ObjectID(object_id="#reset_single_button"),
            text="")

        x = self.slider.get_relative_rect().left - 6
        gains = [-12, -8, -4, 0, 4, 8, 12]

        for gain in gains:
            pygame_gui.elements.UILabel(
                relative_rect=pg.Rect(x, 20, 32, 19),
                manager=manager,
                container=self,
                object_id=pygame_gui.core.ObjectID(object_id="#gain_label"),
                anchors={"centery": "centery"},
                text=("-" + str(abs(gain)) if gain < 0 else "+" + str(gain) if gain > 0 else "  " + str(gain)))

            x += self.slider.rect.width / 6.6


class Slider(pygame_gui.elements.UIPanel):
    def __init__(self,
        relative_rect: pg.Rect,
        container,
        object_id,
        manager,
        anchors,
        starting_height: int = 1,
        value_range: tuple = (0, 1),
        start_value: float | int = 0,
        click_increment: float = 1,
        parent_element: pygame_gui.core.UIElement | None = None):

        super().__init__(relative_rect=relative_rect,
                         starting_height=starting_height,
                         manager=manager,
                         container=container,
                         object_id=object_id,
                         anchors=anchors,
                         parent_element=parent_element)

        self.build_ui(relative_rect, manager, value_range, start_value, click_increment, object_id)

        self.max_value = value_range[1]
        self.set_current_value(start_value)

    def set_current_value(self, new_value: float | int, warn: bool = True) -> None:
        self.wiper.set_current_value(new_value, warn)
        self._set_line_length()

    def _set_line_length(self) -> None:
        width = (self.get_relative_rect().width * self.get_current_value_percentage())
        self.line_progress.set_dimensions((width, 4))

    def get_current_value(self) -> float | int:
        return self.wiper.get_current_value()

    def get_current_value_percentage(self) -> float:
        return self.wiper.current_percentage

    def build_ui(self, rect, manager, value_range, start_value, click_increment, object_id,):
        self.line = pygame_gui.elements.UIPanel(
            relative_rect=pg.Rect(2, 0, rect.width - 2, 4),
            manager=manager,
            container=self,
            starting_height=0,
            object_id="#slider_line",
            anchors={"centery": "centery"})

        self.line_progress = pygame_gui.elements.UIPanel(
            relative_rect=pg.Rect(2, 0, 0, 4),
            manager=manager,
            container=self,
            starting_height=1,
            anchors={"left": "left", "centery": "centery"},
            object_id="#slider_line_progress")

        self.wiper = pygame_gui.elements.UIHorizontalSlider(
            relative_rect=pg.Rect(0, 0, rect.width + 2, rect.height),
            start_value=start_value,
            value_range=value_range,
            container=self,
            parent_element=self,
            manager=manager,
            click_increment=click_increment,
            object_id=object_id)


class TimeUILabel(pygame_gui.elements.UILabel):
    def __init__(self, relative_rect, manager, container, anchors=None, object_id=pygame_gui.core.ObjectID()):
        super().__init__(relative_rect=relative_rect,
                         manager=manager,
                         container=container,
                         anchors={} if anchors is None else anchors,
                         text="",
                         object_id=object_id)

    def update_time(self, time_s: float):
        self.time_s = time_s

        total_seconds = max(0, round(time_s))
        self.minutes, self.seconds = divmod(total_seconds, 60)

        self.set_text(f"{self.minutes}:{self.seconds:02d}")
