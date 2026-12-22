"""Batched collection without Isaac Sim: mirroring between stages, and the order of records with late images."""

import pickle
import threading
import time
from multiprocessing import Pipe

import numpy as np
import pytest

pytest.importorskip("pxr")
from collect_batched import Frame, Later, Link, QueuedWriter, Room
from pxr import Gf, Sdf, Usd, UsdGeom


class Kept:
    """In place of EpisodeBags."""

    def __init__(self):
        self.records = []

    def write(self, kind, meta, arrays):
        self.records.append((kind, meta, {name: np.asarray(value) for name, value in arrays.items()}))

    def close(self):
        pass


def scene():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Mesh.Define(stage, "/Environment/Sand")
    UsdGeom.Xform.Define(stage, "/World/arm").AddTransformOp()
    UsdGeom.Xform.Define(stage, "/World/box").AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    stage.SetEditTarget(stage.GetSessionLayer())
    return stage


@pytest.fixture
def link():
    ours, theirs = Pipe()
    link = Link(theirs, 1)
    link.stage = scene()
    from pxr import Tf

    link.listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, link._note, link.stage)
    yield link
    link.listener.Revoke()
    for arena in link.arenas:
        arena.close()
        arena.unlink()


def test_changed_values_reach_the_right_room(link):
    target = Usd.Stage.CreateInMemory()
    for prefix in ("", "/Env_1"):
        for path in ("/Environment/Sand", "/World/arm", "/World/box"):
            target.DefinePrim(prefix + path)
    layer = target.GetSessionLayer()
    room = Room(1, None, None)
    room.stage, room.arenas = target, link.arenas

    points = np.random.default_rng(0).normal(size=(500, 3)).astype(np.float32)
    pose = Gf.Matrix4d().SetTranslate(Gf.Vec3d(1, 2, 3))
    turn = Gf.Quatd(0.5, 0.5, -0.5, 0.5)
    for scale in (1, 2):  # the second frame reuses the attributes the first one created
        mesh = UsdGeom.Mesh.Get(link.stage, "/Environment/Sand")
        mesh.GetPointsAttr().Set(scale * points)
        link.stage.GetAttributeAtPath("/World/arm.xformOp:transform").Set(pose)
        link.stage.GetAttributeAtPath("/World/box.xformOp:orient").Set(turn)
        cut, changes = pickle.loads(pickle.dumps(link._changes(0)))
        assert not cut
        assert {path for path, *_ in changes} >= {"/Environment/Sand.points"}
        with Sdf.ChangeBlock():
            room.apply(layer, 0, changes)
        np.testing.assert_array_equal(target.GetAttributeAtPath("/Env_1/Environment/Sand.points").Get(), scale * points)
    assert target.GetAttributeAtPath("/Env_1/World/arm.xformOp:transform").Get() == pose
    assert target.GetAttributeAtPath("/Env_1/World/box.xformOp:orient").Get() == turn
    assert not target.GetAttributeAtPath("/Environment/Sand.points")  # room 0 is untouched
    assert link._changes(0) == (False, [])  # nothing is sent twice


def test_a_prim_added_after_the_first_frame_is_an_error(link):
    link.stage.DefinePrim("/Environment/Rock", "Mesh")
    with pytest.raises(RuntimeError, match="Rock"):
        link._changes(0)


def test_records_keep_their_order_while_images_are_late(tmp_path):
    class Renderer:
        def check(self):
            pass

    kept = Kept()
    writer = QueuedWriter(kept)
    frames = [Frame(0) for _ in range(3)]
    for number, frame in enumerate(frames):
        writer.write("exposure", {"n": number}, {"ir": Later(frame, "cabin", Renderer())})
        writer.write("command", {"n": number})

    def render():
        for number in (2, 0, 1):
            time.sleep(0.01)
            frames[number].images["cabin"] = np.full((4, 6), number, np.uint8)
            frames[number].done.set()

    threading.Thread(target=render).start()
    writer.close()
    records = kept.records
    assert [(kind, meta["n"]) for kind, meta, _ in records] == [(k, n) for n in range(3) for k in ("exposure", "command")]
    for _, meta, arrays in records[::2]:
        assert (arrays["ir"] == meta["n"]).all() and arrays["ir"].dtype == np.uint8


def test_a_lost_renderer_fails_the_recording(tmp_path):
    class Renderer:
        def check(self):
            raise RuntimeError("The renderer stopped")

    frame = Frame(0)
    frame.done.set()
    writer = QueuedWriter(Kept())
    writer.write("exposure", {}, {"ir": Later(frame, "cabin", Renderer())})
    with pytest.raises(RuntimeError, match="Writing the bag"):
        writer.close()
