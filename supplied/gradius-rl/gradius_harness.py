"""Libretro harness for Snes9x / Gradius III (Phase 1).

Loads snes9x_libretro.so via ctypes, runs frames, captures video,
sends joypad input, save/load state, WRAM access.

Based on the run_snes.py runner (read-only reference) + the Akka
libretro_harness.py patterns. Written fresh for this project.
"""
import ctypes
import numpy as np

# --- libretro constants ---
RETRO_DEVICE_JOYPAD = 1
RETRO_DEVICE_ID_JOYPAD_B = 0
RETRO_DEVICE_ID_JOYPAD_Y = 1
RETRO_DEVICE_ID_JOYPAD_SELECT = 2
RETRO_DEVICE_ID_JOYPAD_START = 3
RETRO_DEVICE_ID_JOYPAD_UP = 4
RETRO_DEVICE_ID_JOYPAD_DOWN = 5
RETRO_DEVICE_ID_JOYPAD_LEFT = 6
RETRO_DEVICE_ID_JOYPAD_RIGHT = 7
RETRO_DEVICE_ID_JOYPAD_A = 8
RETRO_DEVICE_ID_JOYPAD_X = 9
RETRO_DEVICE_ID_JOYPAD_L = 10
RETRO_DEVICE_ID_JOYPAD_R = 11

RETRO_PIXEL_FORMAT_0RGB1555 = 0
RETRO_PIXEL_FORMAT_XRGB8888 = 1
RETRO_PIXEL_FORMAT_RGB565 = 2
RETRO_ENVIRONMENT_SET_PIXEL_FORMAT = 10
RETRO_MEMORY_SAVE_RAM = 0
RETRO_MEMORY_RTC = 1
RETRO_MEMORY_SYSTEM_RAM = 2
RETRO_MEMORY_VIDEO_RAM = 3


class retro_system_info(ctypes.Structure):
    _fields_ = [
        ("library_name", ctypes.c_char_p),
        ("library_version", ctypes.c_char_p),
        ("valid_extensions", ctypes.c_char_p),
        ("need_fullpath", ctypes.c_bool),
        ("block_extract", ctypes.c_bool),
    ]


class retro_game_geometry(ctypes.Structure):
    _fields_ = [
        ("base_width", ctypes.c_uint),
        ("base_height", ctypes.c_uint),
        ("max_width", ctypes.c_uint),
        ("max_height", ctypes.c_uint),
        ("aspect_ratio", ctypes.c_float),
    ]


class retro_system_timing(ctypes.Structure):
    _fields_ = [
        ("fps", ctypes.c_double),
        ("sample_rate", ctypes.c_double),
    ]


class retro_system_av_info(ctypes.Structure):
    _fields_ = [
        ("geometry", retro_game_geometry),
        ("timing", retro_system_timing),
    ]


class retro_game_info(ctypes.Structure):
    _fields_ = [
        ("path", ctypes.c_char_p),
        ("data", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("meta", ctypes.c_char_p),
    ]


retro_environment_t = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_uint, ctypes.c_void_p)
retro_video_refresh_t = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_size_t)
retro_audio_sample_t = ctypes.CFUNCTYPE(None, ctypes.c_int16, ctypes.c_int16)
retro_audio_sample_batch_t = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.POINTER(ctypes.c_int16), ctypes.c_size_t)
retro_input_poll_t = ctypes.CFUNCTYPE(None)
retro_input_state_t = ctypes.CFUNCTYPE(ctypes.c_int16, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)


class SnesCore:
    def __init__(self, core_path, rom_path, verbose=True):
        self.lib = ctypes.CDLL(core_path)
        self.rom_path = rom_path
        self.rom_data = open(rom_path, "rb").read()
        self._rom_buf = ctypes.create_string_buffer(self.rom_data, len(self.rom_data))
        self.frame = None
        self.frame_w = 0
        self.frame_h = 0
        self.frame_pitch = 0
        self.pixel_format = RETRO_PIXEL_FORMAT_XRGB8888
        self.input_state = {}
        self._setup_callbacks()
        self._bind_functions()
        self._init_core(verbose)

    def _setup_callbacks(self):
        def env_cb(cmd, data):
            if cmd == RETRO_ENVIRONMENT_SET_PIXEL_FORMAT:
                fmt = ctypes.cast(data, ctypes.POINTER(ctypes.c_uint)).contents.value
                self.pixel_format = fmt
                return True
            return False
        self._env_cb = retro_environment_t(env_cb)

        def video_cb(data, width, height, pitch):
            if data is None:
                return
            self.frame_w = width
            self.frame_h = height
            self.frame_pitch = pitch
            buf = ctypes.create_string_buffer(pitch * height)
            ctypes.memmove(buf, data, pitch * height)
            self.frame = buf
        self._video_cb = retro_video_refresh_t(video_cb)

        def audio_cb(left, right):
            pass
        self._audio_cb = retro_audio_sample_t(audio_cb)

        def audio_batch_cb(data, frames):
            return frames
        self._audio_batch_cb = retro_audio_sample_batch_t(audio_batch_cb)

        def input_poll_cb():
            pass
        self._input_poll_cb = retro_input_poll_t(input_poll_cb)

        def input_state_cb(port, device, index, id_):
            return self.input_state.get((port, device, index, id_), 0)
        self._input_state_cb = retro_input_state_t(input_state_cb)

    def _bind_functions(self):
        lib = self.lib
        lib.retro_init.argtypes = []
        lib.retro_init.restype = None
        lib.retro_deinit.argtypes = []
        lib.retro_deinit.restype = None
        lib.retro_get_system_info.argtypes = [ctypes.POINTER(retro_system_info)]
        lib.retro_get_system_info.restype = None
        lib.retro_get_system_av_info.argtypes = [ctypes.POINTER(retro_system_av_info)]
        lib.retro_get_system_av_info.restype = None
        lib.retro_set_environment.argtypes = [retro_environment_t]
        lib.retro_set_environment.restype = None
        lib.retro_set_video_refresh.argtypes = [retro_video_refresh_t]
        lib.retro_set_video_refresh.restype = None
        lib.retro_set_audio_sample.argtypes = [retro_audio_sample_t]
        lib.retro_set_audio_sample.restype = None
        lib.retro_set_audio_sample_batch.argtypes = [retro_audio_sample_batch_t]
        lib.retro_set_audio_sample_batch.restype = None
        lib.retro_set_input_poll.argtypes = [retro_input_poll_t]
        lib.retro_set_input_poll.restype = None
        lib.retro_set_input_state.argtypes = [retro_input_state_t]
        lib.retro_set_input_state.restype = None
        lib.retro_load_game.argtypes = [ctypes.POINTER(retro_game_info)]
        lib.retro_load_game.restype = ctypes.c_bool
        lib.retro_unload_game.argtypes = []
        lib.retro_unload_game.restype = None
        lib.retro_run.argtypes = []
        lib.retro_run.restype = None
        lib.retro_reset.argtypes = []
        lib.retro_reset.restype = None
        lib.retro_serialize_size.argtypes = []
        lib.retro_serialize_size.restype = ctypes.c_size_t
        lib.retro_serialize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.retro_serialize.restype = ctypes.c_bool
        lib.retro_unserialize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.retro_unserialize.restype = ctypes.c_bool
        lib.retro_get_memory_data.argtypes = [ctypes.c_uint]
        lib.retro_get_memory_data.restype = ctypes.c_void_p
        lib.retro_get_memory_size.argtypes = [ctypes.c_uint]
        lib.retro_get_memory_size.restype = ctypes.c_size_t

    def _init_core(self, verbose):
        lib = self.lib
        lib.retro_set_environment(self._env_cb)
        lib.retro_set_video_refresh(self._video_cb)
        lib.retro_set_audio_sample(self._audio_cb)
        lib.retro_set_audio_sample_batch(self._audio_batch_cb)
        lib.retro_set_input_poll(self._input_poll_cb)
        lib.retro_set_input_state(self._input_state_cb)
        lib.retro_init()

        info = retro_system_info()
        lib.retro_get_system_info(ctypes.byref(info))
        if verbose:
            print(f"Core: {info.library_name.decode()} {info.library_version.decode()}")
            print(f"  Extensions: {info.valid_extensions.decode() if info.valid_extensions else 'none'}")
            print(f"  Need fullpath: {info.need_fullpath}")

        game_info = retro_game_info()
        game_info.path = self.rom_path.encode()
        game_info.data = ctypes.cast(self._rom_buf, ctypes.c_void_p)
        game_info.size = len(self.rom_data)
        game_info.meta = None
        ok = lib.retro_load_game(ctypes.byref(game_info))
        if not ok:
            raise RuntimeError(f"Failed to load game: {self.rom_path}")
        if verbose:
            print(f"Loaded: {self.rom_path} ({len(self.rom_data)} bytes)")

        av = retro_system_av_info()
        lib.retro_get_system_av_info(ctypes.byref(av))
        if verbose:
            print(f"  Geometry: {av.geometry.base_width}x{av.geometry.base_height}")
            print(f"  FPS: {av.timing.fps:.2f}, sample rate: {av.timing.sample_rate:.0f}")
        self.av_info = av

    def set_joypad(self, port, button, pressed):
        self.input_state[(port, RETRO_DEVICE_JOYPAD, 0, button)] = 1 if pressed else 0

    def clear_inputs(self):
        self.input_state.clear()

    def step(self):
        self.lib.retro_run()

    def get_frame_rgb(self):
        if self.frame is None:
            return None
        w, h, pitch = self.frame_w, self.frame_h, self.frame_pitch
        raw = bytes(self.frame.raw)
        if self.pixel_format == RETRO_PIXEL_FORMAT_XRGB8888:
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, pitch // 4, 4)
            arr = arr[:, :w, :]
            return arr[:, :, 1:4].copy()
        elif self.pixel_format == RETRO_PIXEL_FORMAT_RGB565:
            arr = np.frombuffer(raw, dtype=np.uint16).reshape(h, pitch // 2)
            arr = arr[:, :w]
            r = (((arr >> 11) & 0x1F).astype(np.uint16) * 255 // 31).astype(np.uint8)
            g = (((arr >> 5) & 0x3F).astype(np.uint16) * 255 // 63).astype(np.uint8)
            b = ((arr & 0x1F).astype(np.uint16) * 255 // 31).astype(np.uint8)
            return np.stack([r, g, b], axis=2)
        elif self.pixel_format == RETRO_PIXEL_FORMAT_0RGB1555:
            arr = np.frombuffer(raw, dtype=np.uint16).reshape(h, pitch // 2)
            arr = arr[:, :w]
            r = (((arr >> 10) & 0x1F).astype(np.uint16) * 255 // 31).astype(np.uint8)
            g = (((arr >> 5) & 0x1F).astype(np.uint16) * 255 // 31).astype(np.uint8)
            b = ((arr & 0x1F).astype(np.uint16) * 255 // 31).astype(np.uint8)
            return np.stack([r, g, b], axis=2)
        else:
            raise ValueError(f"Unsupported pixel format: {self.pixel_format}")

    def save_state(self):
        size = self.lib.retro_serialize_size()
        buf = ctypes.create_string_buffer(size)
        ok = self.lib.retro_serialize(buf, size)
        if not ok:
            return None
        return bytes(buf.raw)

    def load_state(self, state_bytes):
        buf = ctypes.create_string_buffer(state_bytes, len(state_bytes))
        return self.lib.retro_unserialize(buf, len(state_bytes))

    def get_ram(self):
        """Return a COPY of system WRAM as bytes, or None."""
        ptr = self.lib.retro_get_memory_data(RETRO_MEMORY_SYSTEM_RAM)
        size = self.lib.retro_get_memory_size(RETRO_MEMORY_SYSTEM_RAM)
        if not ptr or size == 0:
            return None
        buf = ctypes.create_string_buffer(size)
        ctypes.memmove(buf, ptr, size)
        return bytes(buf.raw)

    def reset(self):
        self.lib.retro_reset()

    def close(self):
        self.lib.retro_unload_game()
        self.lib.retro_deinit()
