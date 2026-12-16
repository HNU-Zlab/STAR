"""LIBERO offscreen simulator subprocess, with frozen initial-state and reset semantics.

Adapted from the LeRobot LIBERO evaluation adapter (Apache-2.0).
Copyright 2025 The HuggingFace Inc. team. All rights reserved.
"""
import os
import re
import traceback
from pathlib import Path


def select_egl_device():
    """Match CUDA GPU UUID to EGL numbering instead of assuming their orders agree."""
    wanted = os.environ.get('STAR_EGL_GPU_UUID')
    if not wanted:
        return
    import ctypes
    import uuid
    from robosuite.renderers.context import egl_context
    library = ctypes.CDLL('libEGL.so.1')
    library.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    library.eglGetProcAddress.restype = ctypes.c_void_p
    address = library.eglGetProcAddress(b'eglQueryDeviceBinaryEXT')
    if not address:
        raise RuntimeError('EGL UUID query is unavailable; cannot verify renderer GPU')
    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                             ctypes.c_void_p, ctypes.POINTER(ctypes.c_int))(address)
    original = egl_context.create_initialized_egl_device_display
    def create_display(device_id=0):
        matches = []
        for index, device in enumerate(egl_context.EGL.eglQueryDevicesEXT()):
            data, size = (ctypes.c_ubyte * 16)(), ctypes.c_int()
            if query(device, 0x335C, 16, data, ctypes.byref(size)) and size.value == 16:
                if str(uuid.UUID(bytes=bytes(data))) == wanted.removeprefix('GPU-').lower():
                    matches.append(index)
        if len(matches) != 1:
            raise RuntimeError(f'Expected one matching EGL device for {wanted}; found {matches}')
        previous = os.environ.get('MUJOCO_EGL_DEVICE_ID')
        try:
            os.environ['MUJOCO_EGL_DEVICE_ID'] = str(matches[0])
            return original(device_id=device_id)
        finally:
            if previous is None:
                os.environ.pop('MUJOCO_EGL_DEVICE_ID', None)
            else:
                os.environ['MUJOCO_EGL_DEVICE_ID'] = previous
    egl_context.create_initialized_egl_device_display = create_display


def initial_states(task, plus):
    import torch
    from libero.libero import get_libero_path
    root = Path(get_libero_path('init_states'))
    filename = Path(task.init_states_file)
    if plus and ('_add_' in filename.name or '_level' in filename.name):
        return torch.load(root / 'libero_newobj' / task.problem_folder / filename.name,
                          weights_only=False).reshape(1, -1)
    if plus:
        filename = Path(re.sub(r'_(?:language|view|light)_[^.]*|_(?:table|tb)_\d+', '', filename.stem) + filename.suffix)
    return torch.load(root / task.problem_folder / filename.name, weights_only=False)


def environment_server(pipe, job, plus, rank, batch_size):
    """Each environment owns its RNG and EGL context; no simulator shared with another process."""
    env = None
    try:
        import random
        import numpy as np
        import torch
        random.seed(1000)
        np.random.seed(1000)
        torch.manual_seed(1000)
        torch.set_num_threads(1)
        select_egl_device()
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        suite = benchmark.get_benchmark_dict()[job['suite']]()
        task = suite.get_task(job['task_id'])
        if task.name != job['name']:
            raise RuntimeError(f'Task order mismatch: expected {job["name"]}, got {task.name}')
        states = initial_states(task, plus)
        bddl = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
        resolution = 256 if plus else 360
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=resolution,
                                 camera_widths=resolution, control_freq=20, hard_reset=True)
        env.reset()  # Same initial construction reset as the reference adapter.
        state_id = rank
        last_observation = None
        finished = False
        pipe.send(('ready', None))
        while True:
            command, payload = pipe.recv()
            if command == 'close':
                break
            if command == 'reset':
                env.seed(payload)
                env.reset()
                used_state = state_id % len(states)
                last_observation = env.set_init_state(states[used_state])
                state_id += batch_size
                for _ in range(10):
                    last_observation, _, _, _ = env.step([0., 0., 0., 0., 0., 0., -1.])
                for robot in env.robots:
                    robot.controller.use_delta = True
                finished = False
                pipe.send(('ok', (last_observation, used_state)))
            elif command == 'step':
                if finished:
                    raise RuntimeError('Finished environment must not be stepped before reset')
                last_observation, _, done, _ = env.step(payload)
                success = bool(env.check_success())
                finished = bool(done or success)
                pipe.send(('ok', (last_observation, success, finished)))
            else:
                raise ValueError(command)
    except EOFError:
        pass
    except BaseException:
        try:
            pipe.send(('error', traceback.format_exc()))
        except (BrokenPipeError, EOFError):
            pass
    finally:
        if env is not None:
            env.close()
        pipe.close()


class EnvironmentBatch:
    def __init__(self, job, plus, batch_size):
        import multiprocessing as mp
        context = mp.get_context('spawn')
        self.processes, self.pipes = [], []
        try:
            for rank in range(batch_size):
                local, remote = context.Pipe()
                process = context.Process(target=environment_server, args=(remote, job, plus, rank, batch_size))
                process.start()
                remote.close()
                self.processes.append(process)
                self.pipes.append(local)
            for pipe in self.pipes:
                self._receive(pipe, 'ready')
        except BaseException:
            self.close()
            raise

    def _receive(self, pipe, expected='ok'):
        if not pipe.poll(300):
            raise TimeoutError('Simulator did not respond within 300 seconds')
        status, result = pipe.recv()
        if status != expected:
            raise RuntimeError(f'Simulator {status}: {result}')
        return result

    def reset(self, seeds):
        for pipe, seed in zip(self.pipes, seeds, strict=True):
            pipe.send(('reset', seed))
        return [self._receive(pipe) for pipe in self.pipes]

    def step(self, actions, active):
        for pipe, action, enabled in zip(self.pipes, actions, active, strict=True):
            if enabled:
                pipe.send(('step', action))
        return [self._receive(pipe) if enabled else None
                for pipe, enabled in zip(self.pipes, active, strict=True)]

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(('close', None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in self.processes:
            process.join(5)
            if process.is_alive():
                process.terminate()
                process.join(5)
        for pipe in self.pipes:
            pipe.close()
