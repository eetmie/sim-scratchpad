"""Scripted collection in several rooms at once: one Isaac Sim process renders, light worker processes do the rest.

    uv run --no-sync python collect_batched.py --envs 8 --raw-log DIR --depth-out DIR2 --expert 10 --episodes 20 \
        --ir-width 640 --no-splat

Every option except ``--envs``, ``--in-flight`` and ``--grace-ms`` belongs to launch_3dgs.py. Each worker runs
``launch_3dgs.main`` unchanged on its own USD stage (motion, sand, expert, raw log), without Isaac Sim: a stand-in for
Replicator sends what changed on that stage to the renderer. The renderer keeps one copy of the room per worker,
applies the changes, draws all rooms as tiles of one image per camera and hands each worker its tiles.

Worker K writes to DIR/env_K and DIR2/env_K and uses the sand seed plus K.

The data clock counts model time, so waiting for the renderer never changes a recording. Images reach the raw log
later than the poses they belong to: RecordWriter's records go through a queue that keeps their order.

Only attribute values are mirrored after the first frame. New prims, relationships and metadata such as ``active``
must be authored before it.
"""

import argparse
import logging
import multiprocessing
import os
import pickle
import queue
import signal
import sys
import threading
import time
from functools import partial
from multiprocessing import connection, shared_memory
from pathlib import Path

import numpy as np

logger = logging.getLogger("collect_batched")
ROOTS = ("/World", "/Environment")  # what a room consists of
SPACING = 40.0  # between rooms [m]: far beyond both cameras' clipping range
SETTLE = 3  # extra renders of the first image after a reset
ARENA = 32 << 20  # bytes of changed arrays per frame in flight
DTYPES = {"LdrColor": (np.uint8, 4), "distance_to_image_plane": (np.float32, 1)}


def encode(value, store):
    """A USD value as plain Python data; ``store`` puts an array into shared memory and returns its place."""
    from pxr import Gf, Vt

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    name = type(value).__name__
    if hasattr(Vt, name):
        return "array", name, store(np.asarray(value))
    if not hasattr(Gf, name):
        raise TypeError(f"Cannot mirror a {name}")
    if name.startswith("Quat"):
        return "gf", name, (value.GetReal(), *value.GetImaginary())
    return "gf", name, np.asarray(value).ravel().tolist()


def decode(value, load):
    from pxr import Gf, Vt

    if not isinstance(value, tuple):
        return value
    kind, name, data = value
    return getattr(Vt, name).FromNumpy(load(data)) if kind == "array" else getattr(Gf, name)(*data)


# ---------------------------------------------------------------------------------------------------- worker


class Frame:
    """One exposure in flight. The receiver thread fills ``images`` and frees the shared buffer."""

    def __init__(self, slot):
        self.slot, self.done, self.images = slot, threading.Event(), {}


class Later:
    """An image that is still being rendered; the raw log's writer waits for it."""

    def __init__(self, frame, path, link):
        self.frame, self.path, self.link = frame, path, link

    def __array__(self, dtype=None, copy=None):
        while not self.frame.done.wait(1):
            self.link.check()
        self.link.check()
        return self.frame.images[self.path]


class Product:
    def __init__(self, path, camera, size):
        self.path, self.camera, self.size = path, camera, size

    def destroy(self):
        pass


class Link:
    """Stands in for Isaac Sim and Replicator in a worker."""

    def __init__(self, pipe, slots):
        self.pipe, self.error, self.stopped = pipe, None, False
        self.products, self.kinds, self.convert = {}, {}, {}
        self.stage = self.images = None
        self.with_depth = True
        self.changed, self.resynced, self.cut = set(), set(), False
        self.free = queue.Queue()
        self.slots, self.opened = slots, False
        self.arenas = [shared_memory.SharedMemory(create=True, size=ARENA) for _ in range(slots)]
        self.flying = queue.Queue()
        self.frame = None

    def check(self):
        if self.error:
            raise RuntimeError(f"The renderer stopped: {self.error}")

    # omni.usd, omni.timeline and SimulationApp, as far as launch_3dgs uses them
    def get_context(self):
        return self

    def open_stage(self, path):
        from pxr import Tf, Usd

        self.stage = Usd.Stage.Open(path)
        self.listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, self._note, self.stage)
        return True

    def get_stage(self):
        return self.stage

    def is_playing(self):
        return False

    def is_running(self):
        return not self.stopped and not self.error

    def update(self):
        pass

    reset_render_settings = update

    def close(self, exit_code=0):
        if self.opened:
            self.flying.put(None)
            self.receiver.join(timeout=30)
        self.pipe.close()
        self.images = None
        for arena in self.arenas:
            arena.close()
            arena.unlink()
        sys.stdout.flush()
        sys.stderr.flush()

    # omni.replicator.core
    def render_product(self, camera, size, force_new=True):
        path = f"/Render/Batched/product_{len(self.products)}"
        self.stage.DefinePrim(path)
        self.products[path] = Product(path, camera, tuple(size))
        return self.products[path]

    def annotator(self, kind, device=None):
        link = self

        class Annotator:
            def attach(self, path):
                self.path = path
                link.kinds[path] = kind

            def detach(self, path):
                pass

            def get_data(self):
                return Later(link.frame, self.path, link)

        if kind not in DTYPES:
            raise ValueError(f"Batched rendering does not provide {kind}")
        return Annotator()

    def step(self, **_):
        """Send this pose to the renderer. Waits only while ``slots`` earlier frames are still unread."""
        self.check()
        if not self.opened:
            self._open()
        while True:
            try:
                slot = self.free.get(timeout=1)
                break
            except queue.Empty:
                self.check()
        self.frame = Frame(slot)
        message = pickle.dumps((slot, self.with_depth, *self._changes(slot)), protocol=5)
        self.flying.put(self.frame)
        try:
            self.pipe.send_bytes(message)
        except OSError as error:
            self.error = self.error or repr(error)
            self.check()

    def _note(self, notice, _):
        self.changed.update(map(str, notice.GetChangedInfoOnlyPaths()))
        self.resynced.update(map(str, notice.GetResyncedPaths()))

    def _open(self):
        """Send everything authored so far; from now on only changed values follow."""
        from pxr import Usd, UsdUtils

        layer = UsdUtils.FlattenLayerStack(Usd.Stage.Open(self.stage.GetSessionLayer()))
        products = [(path, p.camera, p.size, self.kinds[path]) for path, p in self.products.items()]
        self.pipe.send((layer.ExportToString(), products, [arena.name for arena in self.arenas]))
        self.changed.clear()
        self.resynced.clear()
        layout = self.pipe.recv()  # {product: (shared memory name, offset per slot)}; the renderer is warm
        self.images = {}
        for path, (name, offsets) in layout.items():
            memory = shared_memory.SharedMemory(name=name)
            dtype, channels = DTYPES[self.kinds[path]]
            width, height = self.products[path].size
            shape = (height, width, channels) if channels > 1 else (height, width)
            self.images[path] = memory, [np.ndarray(shape, dtype, memory.buf, offset) for offset in offsets]
        for slot in range(self.slots):
            self.free.put(slot)
        self.receiver = threading.Thread(target=self._receive, daemon=True, name="rendered-images")
        self.receiver.start()
        self.opened = True

    def _changes(self, slot):
        """(whether the scene was cut, [(attribute, type, value)]) since the last frame."""
        arena, offset = self.arenas[slot].buf, 0

        def store(array):
            nonlocal offset
            place = offset, array.dtype.str, array.shape
            if offset + array.nbytes > ARENA:
                raise RuntimeError("More changed geometry in one frame than the shared memory holds")
            np.ndarray(array.shape, array.dtype, arena, offset)[...] = array
            offset += -(-array.nbytes // 64) * 64
            return place

        created = [p for p in self.resynced if "." not in p and p.startswith(tuple(r + "/" for r in ROOTS))]
        if created:
            raise RuntimeError(f"Prims changed after the first frame, which is not mirrored: {sorted(created)[:5]}")
        paths = {p for p in self.changed | self.resynced if "." in p}
        cut, self.cut = self.cut, False
        self.changed.clear()
        self.resynced.clear()
        changes = []
        for path in sorted(p for p in paths if p.startswith(tuple(r + "/" for r in ROOTS))):
            attribute = self.stage.GetAttributeAtPath(path)
            if attribute:
                changes.append((path, str(attribute.GetTypeName()), encode(attribute.Get(), store)))
        return cut, changes

    def _receive(self):
        """Take each frame's tiles out of shared memory, already converted to what the log stores."""
        try:
            while (frame := self.flying.get()) is not None:
                answer = self.pipe.recv()
                if answer == "stop":
                    self.stopped = True
                    answer = self.pipe.recv()
                for path in answer:
                    frame.images[path] = self.convert[path](self.images[path][1][frame.slot])
                self.free.put(frame.slot)
                frame.done.set()
        except BaseException as error:  # the main thread and the log's writer see it through check()
            self.error = repr(error) if not isinstance(error, EOFError) else "its process ended"


class QueuedWriter:
    """RecordWriter whose arrays may still be rendering; records keep their order and the queue is short."""

    def __init__(self, writer):
        self.writer, self.error = writer, None
        self.records = queue.Queue(maxsize=16)
        self.thread = threading.Thread(target=self._run, daemon=True, name="raw-log")
        self.thread.start()

    def _run(self):
        while (record := self.records.get()) is not None:
            if self.error is None:
                try:
                    self.writer.write(*record)
                except BaseException as error:
                    self.error = error

    def write(self, kind, meta, arrays=()):
        if self.error is not None:
            raise RuntimeError("Writing the raw log failed") from self.error
        self.records.put((kind, meta, dict(arrays)))

    def close(self):
        self.records.put(None)
        self.thread.join()
        self.writer.close()
        if self.error is not None:
            raise RuntimeError("Writing the raw log failed") from self.error


def stand_in(link):
    """Install ``link`` where launch_3dgs, DepthMapping and IRViews look for Isaac Sim."""
    import types

    import depth_mapping
    import ir_views
    import launch_3dgs
    import raw_log
    import scene_sand
    from camera_calibration.capture import ir_image

    modules = {name: types.ModuleType(name) for name in
               ("omni", "omni.usd", "omni.timeline", "omni.replicator", "omni.replicator.core")}
    sys.modules.update(modules)
    for name, module in modules.items():
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(modules[parent], child, module)
    modules["omni.usd"].get_context = link.get_context
    modules["omni.timeline"].get_timeline_interface = lambda: link
    replicator = modules["omni.replicator.core"]
    replicator.create = types.SimpleNamespace(render_product=link.render_product)
    replicator.annotators = types.SimpleNamespace(get=link.annotator)
    replicator.orchestrator = types.SimpleNamespace(step=link.step, set_capture_on_play=lambda _: None)
    launch_3dgs.create_app = lambda *_, **__: link

    def read(views):
        for name, (info, product, color) in views.products.items():
            link.convert.setdefault(product.path, partial(ir_image, info=info, allow_flat=True))
        views.images = {name: color.get_data() for name, (_, _, color) in views.products.items()}
        return True

    ir_views.IRViews.read = read

    class BatchedDepthMapping(depth_mapping.DepthMapping):
        def capture(self, with_depth=True):
            """DepthMapping.capture with images that arrive later."""
            import omni.replicator.core as rep
            from camera_calibration.usd_cameras import pose as optical_transform
            from pxr import Usd, UsdGeom
            from scipy.spatial.transform import Rotation

            self.capture_clock = {
                "capture_host_monotonic_ns": np.array(time.monotonic_ns(), dtype=np.int64),
                "capture_host_unix_ns": np.array(time.time_ns(), dtype=np.int64),
            }
            started, captures = time.perf_counter(), {}
            for name, (_, product, _, _) in self.products.items():
                link.convert.setdefault(
                    product.path, partial(depth_mapping.recorded_depth, sensor=self.profile["sensors"][name]))
            link.with_depth = with_depth
            rep.orchestrator.step()
            self.ir_views.read()
            for name, (camera, _, depth, _) in self.products.items() if with_depth else ():
                info = optical_transform(camera.ComputeLocalToWorldTransform(Usd.TimeCode.Default()),
                                         UsdGeom.GetStageMetersPerUnit(self.stage))
                pose = np.eye(4)
                pose[:3, :3] = Rotation.from_quat(info["quaternion_xyzw"]).as_matrix()
                pose[:3, 3] = info["translation_m"]
                captures[name] = {"z16": depth.get_data(), "pose": pose}
            self.warmed_up = True
            self.capture_timings = {"render_ms": (time.perf_counter() - started) * 1000, "readback_ms": 0.0}
            return captures

    depth_mapping.DepthMapping = BatchedDepthMapping
    reset = scene_sand.SandController.reset

    def new_scene(sand, *args, **options):
        link.cut = True
        return reset(sand, *args, **options)

    scene_sand.SandController.reset = new_scene
    plain = raw_log.RecordWriter
    raw_log.RecordWriter = lambda *args, **options: QueuedWriter(plain(*args, **options))
    return launch_3dgs


def worker(index, pipe, slots, log, argv):
    """Process entry point: one room's collection."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the renderer passes a stop on
    os.nice(10)  # every room waits for the renderer, so its threads come first
    output = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(output, 1)
    os.dup2(output, 2)
    import cv2

    cv2.setNumThreads(1)
    link = Link(pipe, slots)
    stand_in(link).main(argv)


# -------------------------------------------------------------------------------------------------- renderer


class Room:
    """The renderer's copy of one worker's stage."""

    def __init__(self, index, process, pipe):
        self.index, self.process, self.pipe = index, process, pipe
        self.prefix = f"/Env_{index}" if index else ""
        self.waiting = []  # received frames, oldest first
        self.specs, self.memory = {}, []
        self.alive, self.frames = True, 0

    def receive_stage(self):
        self.layer_text, self.products, arenas = self.pipe.recv()
        self.arenas = [shared_memory.SharedMemory(name=name) for name in arenas]

    def apply(self, layer, slot, changes):
        """Write the changed values; call inside an Sdf.ChangeBlock."""
        from pxr import Sdf

        buffer = self.arenas[slot].buf

        def load(place):
            offset, dtype, shape = place
            return np.ndarray(shape, dtype, buffer, offset)

        for path, kind, value in changes:
            spec = self.specs.get(path)
            if spec is None:
                target = self.prefix + path
                if not self.stage.GetPrimAtPath(target.split(".")[0]):
                    raise RuntimeError(f"Room {self.index} changed {path}, which did not exist at its first frame")
                if not layer.GetAttributeAtPath(target):
                    Sdf.JustCreatePrimAttributeInLayer(layer, target, Sdf.ValueTypeNames.Find(kind))
                spec = self.specs[path] = layer.GetAttributeAtPath(target)
            spec.default = decode(value, load)


class Renderer:
    def __init__(self, app, rooms, slots):
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, Sdf, UsdGeom

        self.app, self.rooms, self.rep = app, rooms, rep
        scene = str(Path(__file__).resolve().parent / "demo_env.usd")
        context = omni.usd.get_context()
        if not context.open_stage(scene):
            raise RuntimeError(f"Could not open {scene}")
        stage = context.get_stage()
        session = stage.GetSessionLayer()
        # The workers' values over the references to the scene: room 0 is the opened scene itself.
        self.values, references = Sdf.Layer.CreateAnonymous("rooms.usda"), Sdf.Layer.CreateAnonymous("copies.usda")
        session.subLayerPaths = [self.values.identifier, references.identifier, *session.subLayerPaths]
        with Sdf.ChangeBlock():
            for room in rooms[1:]:
                row, column = divmod(room.index, 4)
                root = Sdf.CreatePrimInLayer(references, room.prefix)
                root.specifier, root.typeName = Sdf.SpecifierDef, "Xform"
                move = Sdf.AttributeSpec(root, "xformOp:translate", Sdf.ValueTypeNames.Double3)
                move.default = Gf.Vec3d(SPACING * column, SPACING * row, 0)
                order = Sdf.AttributeSpec(root, "xformOpOrder", Sdf.ValueTypeNames.TokenArray, Sdf.VariabilityUniform)
                order.default = ["xformOp:translate"]
                for path in ROOTS:
                    copy = Sdf.CreatePrimInLayer(references, room.prefix + path)
                    copy.specifier = Sdf.SpecifierDef
                    copy.referenceList.Prepend(Sdf.Reference(scene, path))
            for room in rooms:
                authored = Sdf.Layer.CreateAnonymous(".usda")
                authored.ImportFromString(room.layer_text)
                for path in ROOTS:
                    if authored.GetPrimAtPath(path):
                        Sdf.CreatePrimInLayer(self.values, room.prefix + path)
                        if not Sdf.CopySpec(authored, path, self.values, room.prefix + path):
                            raise RuntimeError(f"Could not copy {path} of room {room.index}")
                room.stage = stage
                del room.layer_text
        app.reset_render_settings()
        app.update()
        rep.orchestrator.set_capture_on_play(False)
        stage.SetEditTarget(session)
        self.cameras = []
        for number, (path, camera, size, kind) in enumerate(rooms[0].products):
            paths = []
            for room in rooms:
                if room.products[number][1:] != (camera, size, kind):
                    raise RuntimeError("All rooms need the same cameras and image sizes")
                paths.append(room.prefix + camera)
                if not UsdGeom.Camera.Get(stage, paths[-1]):
                    raise RuntimeError(f"Missing camera {paths[-1]}")
            product = rep.create.render_product_tiled(cameras=paths, tile_resolution=size)
            if kind != "LdrColor":  # as in DepthMapping: depth needs no lighting
                prim = stage.GetPrimAtPath(product.path)
                prim.CreateAttribute("omni:rtx:rendermode", Sdf.ValueTypeNames.Token).Set("Minimal")
                prim.CreateAttribute("omni:rtx:minimal:mode", Sdf.ValueTypeNames.Int).Set(0)
            image = rep.AnnotatorRegistry.get_annotator("rgb" if kind == "LdrColor" else kind, device="cuda:0",
                                                        do_array_copy=False)
            image.attach([product.path])
            self.cameras.append((path, size, kind, image))
        self._warm_up()
        self._share_images(slots)

    def _warm_up(self):
        deadline, ready, steps = time.monotonic() + 300, 0, 0
        while ready < 3:
            if time.monotonic() > deadline:
                raise TimeoutError("Camera buffers were not ready within 300 seconds")
            self.rep.orchestrator.step(rt_subframes=4 if steps < 3 else 1, delta_time=0.0, pause_timeline=False)
            steps += 1
            ready = ready + 1 if all(self._tiles(i) is not None for i in range(len(self.cameras))) else 0

    def _tiles(self, number):
        """The camera's whole tiled image on the GPU, or None before the first render."""
        import warp as wp

        _, (width, height), kind, image = self.cameras[number]
        data = image.get_data()
        if not isinstance(data, wp.array) or data.ndim < 2 or data.shape[0] < height or data.shape[1] < width:
            return None
        return wp.to_torch(data)

    def _share_images(self, slots):
        import torch

        for room in self.rooms:
            layout = {}
            room.images = {}
            for path, (width, height), kind, _ in self.cameras:
                dtype, channels = DTYPES[kind]
                size = width * height * channels * np.dtype(dtype).itemsize
                memory = shared_memory.SharedMemory(create=True, size=size * slots)
                whole = torch.frombuffer(memory.buf, dtype=torch.uint8)
                if int(torch.cuda.cudart().cudaHostRegister(whole.data_ptr(), whole.numel(), 0)):
                    raise RuntimeError("Could not pin the shared image memory")
                shape = (height, width, channels) if channels > 1 else (height, width)
                target = torch.float32 if dtype is np.float32 else torch.uint8
                room.images[path] = [whole[size * s:size * (s + 1)].view(target).view(shape) for s in range(slots)]
                room.memory.append((memory, whole))
                layout[path] = memory.name, [size * s for s in range(slots)]
            room.pipe.send(layout)

    def draw(self, batch):
        """Render one frame for the rooms in ``batch`` ({room: message}) and hand out their tiles."""
        import torch
        from pxr import Sdf

        started = time.perf_counter()
        with Sdf.ChangeBlock():
            for room, (slot, _, _, changes) in batch.items():
                room.apply(self.values, slot, changes)
        applied = time.perf_counter()
        # The tiled image reuses the last frames' light: without a pause the last episode's shadows show through.
        renders = 1 + SETTLE if any(cut for _, _, cut, _ in batch.values()) else 1
        self.rep.orchestrator.step(rt_subframes=renders, delta_time=0.0, pause_timeline=False)
        rendered = time.perf_counter()
        filled = {room: [] for room in batch}
        for number, (path, (width, height), kind, _) in enumerate(self.cameras):
            wanted = [room for room, (_, depth, _, _) in batch.items() if depth or kind == "LdrColor"]
            if not wanted:
                continue
            tiles = self._tiles(number)
            across = tiles.shape[1] // width
            for room in wanted:
                row, column = divmod(room.index, across)
                tile = tiles[row * height:(row + 1) * height, column * width:(column + 1) * width]
                target = room.images[path][batch[room][0]]
                target.copy_(tile.reshape(target.shape), non_blocking=True)
                filled[room].append(path)
        torch.cuda.synchronize()
        for room, paths in filled.items():
            room.frames += 1
            try:
                room.pipe.send(paths)
            except OSError:
                room.alive = False
        done = time.perf_counter()
        return np.array((applied - started, rendered - applied, done - rendered)) * 1000


def serve(rooms, renderer, grace, stopping):
    """Render whenever every room has a frame waiting, or half of them do and ``grace`` seconds have passed."""
    report, frames, draws, idle, spent = time.monotonic(), 0, 0, 0.0, np.zeros(3)
    half_since, told = None, False
    while any(room.alive for room in rooms):
        if stopping.is_set() and not told:
            told = True
            logger.info("Stopping: the workers finish their recordings")
            for room in rooms:
                if room.alive:
                    room.pipe.send("stop")
        live = [room for room in rooms if room.alive]
        ready = [room for room in live if room.waiting]
        missing = [room for room in live if not room.waiting]
        timeout = 0 if not missing else 0.5
        if missing and 2 * len(ready) >= len(live):
            half_since = half_since or time.monotonic()
            timeout = max(0.0, half_since + grace - time.monotonic())
        waited = time.perf_counter()
        for pipe in connection.wait([room.pipe for room in missing], timeout) if missing else ():
            room = next(room for room in missing if room.pipe is pipe)
            try:
                room.waiting.append(pickle.loads(pipe.recv_bytes()))
            except (EOFError, OSError):
                room.alive = False
                logger.info("Room %d finished after %d frames", room.index, room.frames)
        idle += time.perf_counter() - waited
        live = [room for room in rooms if room.alive]
        ready = [room for room in live if room.waiting]
        enough = half_since is not None and time.monotonic() >= half_since + grace
        if ready and (len(ready) == len(live) or (enough and 2 * len(ready) >= len(live))):
            spent += renderer.draw({room: room.waiting.pop(0) for room in ready})
            frames, draws, half_since = frames + len(ready), draws + 1, None
        elapsed = time.monotonic() - report
        if elapsed >= 5 and draws:
            logger.info("%.1f env-frames/s (%.2fx real time) | %.1f of %d rooms per render | "
                        "ms per render: apply %.1f, render %.1f, hand out %.1f, waiting %.1f",
                        frames / elapsed, frames / elapsed / 30, frames / draws, len(live), *(spent / draws),
                        idle / draws * 1000)
            report, frames, draws, idle, spent = time.monotonic(), 0, 0, 0.0, np.zeros(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--envs", type=int, required=True)
    parser.add_argument("--in-flight", type=int, default=2, help="Frames a worker may be ahead of its images.")
    parser.add_argument("--grace-ms", type=float, default=10.0,
                        help="Wait this long for the slower rooms once half of them are ready.")
    parser.add_argument("--raw-log", type=Path, required=True)
    parser.add_argument("--depth-out", type=Path, required=True)
    parser.add_argument("--sand-seed", type=int)
    args, rest = parser.parse_known_args()
    if args.envs < 1 or args.in_flight < 1 or args.grace_ms < 0:
        parser.error("--envs and --in-flight must be at least 1, --grace-ms not negative")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    seed = int.from_bytes(os.urandom(3)) if args.sand_seed is None else args.sand_seed
    args.raw_log.mkdir(parents=True, exist_ok=True)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"  # for the workers: one core each
    spawn = multiprocessing.get_context("spawn")
    rooms = []
    for index in range(args.envs):
        ours, theirs = spawn.Pipe()
        argv = ["--mode", "gamepad", "--headless", "--raw-log", str(args.raw_log / f"env_{index}"),
                "--depth-out", str(args.depth_out / f"env_{index}"), "--sand-seed", str(seed + index), *rest]
        process = spawn.Process(target=worker, args=(index, theirs, args.in_flight,
                                                     str(args.raw_log / f"env_{index}.log"), argv))
        process.start()
        theirs.close()
        rooms.append(Room(index, process, ours))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        del os.environ[name]
    stopping, code, app = threading.Event(), 0, None
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stopping.set())
    try:
        for room in rooms:
            try:
                room.receive_stage()
            except EOFError:
                raise RuntimeError(f"Worker {room.index} did not start; see {args.raw_log}/env_{room.index}.log") from None
        logger.info("%d workers ready; starting the renderer", len(rooms))
        from launch_3dgs import create_app

        app = create_app(True, sensor_only=True, synchronized_cameras=True)
        for number in (signal.SIGINT, signal.SIGTERM):  # Kit installs its own
            signal.signal(number, lambda *_: stopping.set())
        renderer = Renderer(app, rooms, args.in_flight)
        logger.info("Renderer ready")
        serve(rooms, renderer, args.grace_ms / 1000, stopping)
    except BaseException:
        logger.exception("Batched collection failed")
        code = 1
    finally:
        for room in rooms:
            room.pipe.close()
        for room in rooms:
            room.process.join(timeout=60)
            if room.process.is_alive():
                room.process.kill()
                room.process.join()
            if room.process.exitcode:
                logger.error("Worker %d failed (%s); see %s/env_%d.log", room.index, room.process.exitcode,
                             args.raw_log, room.index)
                code = 1
            for memory, _ in room.memory:
                memory.unlink()
        sys.stdout.flush()
        if app is not None:
            app.close(exit_code=code)
    sys.exit(code)


if __name__ == "__main__":
    main()
