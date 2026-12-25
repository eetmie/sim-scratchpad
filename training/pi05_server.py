"""Stand-in for policy_server.py that gets its action chunks from a pi0.5 server on another computer.

    dig_test.py FOLDER --server pi05_server.py ...      FOLDER/config.json: {"port": 18770, "scene_requests": 120}

Copies the live program on the robot (vla_live.py, training-time RTC): a chunk asked for at frame t takes over DELAY
frames later, the frames before that come from the running chunk and are given to the model as committed rows.
``free_when_still``: committed rows that are all zero are not shown to the model, so that standing still cannot carry on
by itself. ``scene_requests`` is the number of chunks per scene (seconds * 30 / execute): nothing is
committed in a scene's first.
``pictures``: the model's two pictures, default ["images.arm", "images.cabin"]. With "images.heightmap" in the first
place (the name also makes dig_test.py compute the maps live) the model gets the front height map instead of the arm
camera, drawn as in its training set.
"""

import argparse
import json
import struct
from multiprocessing.connection import Client, Listener
from pathlib import Path
from threading import Lock, Thread

import cv2
import numpy as np
from PIL import Image

# The front map's rows that ever hold data, each cell 3.5 x 3.5 pixels: 224 x 168 like a camera picture.
MAP_ROWS, MAP_COLUMNS = 7 + (np.arange(168) / 3.5).astype(int), (np.arange(224) / 3.5).astype(int)
DELAY, EXECUTE = 14, 15  # frames at 30 Hz: 415 ms from picture to plan on the robot plus its 40 ms margin; 2 Hz


def quiet(x, band):
    """As in policy_server.py, for numpy arrays."""
    return np.where(np.abs(x) < 2 * band, np.sign(x) * np.maximum(2 * (np.abs(x) - band), 0), x) if band else x


def picture(name, image):
    """What the model sees of a camera picture (OpenPI's resize, see from_sim.py) or of the front height map."""
    if name == "heightmap":
        return np.asarray(image)[MAP_ROWS][:, MAP_COLUMNS]
    return np.asarray(Image.fromarray(np.ascontiguousarray(image)).resize((224, 168), Image.BILINEAR))


def room(link, number, settings, band, log, lock):
    remote, running, asked = Client(("127.0.0.1", settings["port"])), None, 0
    names = [name.removeprefix("images.") for name in settings.get("pictures", ["images.arm", "images.cabin"])]
    link.send(names)
    try:
        while True:
            images, joints = link.recv()
            if asked % settings["scene_requests"] == 0:
                running = None
            both = np.concatenate([picture(name, images[name]) for name in names])
            committed, prefix, still = 0, np.zeros((20, 4), np.float32), False
            if running is not None:
                committed = DELAY
                prefix[:DELAY] = running[EXECUTE:EXECUTE + DELAY]
                still = settings.get("free_when_still", False) and not prefix.any()
            head = np.asarray(joints, np.float32)[1:].tobytes()
            head += struct.pack("ii", 0 if still else committed, 1000 * number + asked)
            remote.send_bytes(head + prefix.tobytes() + cv2.imencode(".png", both)[1].tobytes())
            raw = np.frombuffer(remote.recv_bytes(), np.float32).reshape(50, 4)
            running = quiet(np.clip(raw, -1, 1), band).astype(np.float32)
            running[:committed] = prefix[:committed]
            link.send(running)
            with lock:
                line = {"room": number, "n": asked, "joints": np.round(joints, 2).tolist(), "still": bool(still),
                        "new": raw[committed:committed + EXECUTE].round(4).tolist()}
                log.write(json.dumps(line) + "\n")
                log.flush()
            asked += 1
    except (EOFError, OSError):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--zero-band", type=float, default=0.0)
    args = parser.parse_args()
    settings = json.loads((args.folder / "config.json").read_text())
    Client(("127.0.0.1", settings["port"])).close()  # fails here and now if nobody answers
    lock, number = Lock(), 0
    with Listener(args.socket, "AF_UNIX") as listener, open(args.folder / "chunks.jsonl", "a") as log:
        print("ready", flush=True)
        while True:
            link = listener.accept()
            Thread(target=room, args=(link, number, settings, args.zero_band, log, lock), daemon=True).start()
            number += 1


if __name__ == "__main__":
    main()
