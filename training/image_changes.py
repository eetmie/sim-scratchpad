"""Random changes to the training images, so that a policy does not rely on this camera's exact view and exposure."""

import cv2
import numpy as np

CAMERAS = ("cabin", "arm")  # height maps stay as they are
# Factor, drawn log-uniformly and shared by all cameras of a sample: the exposure. The real cameras came out 1.9 times as
# bright as the sim's and partly saturated (human drive, 2026-12-17).
BRIGHTNESS = (0.5, 3.5)
CONTRAST = (0.6, 1.4)  # around the image's mean
CROP, TURN_DEG = 0.05, 2.0  # up to this share of the view cut off, at any side, and the rest turned and enlarged again
COVER, COVER_AREA, COVER_ASPECT = 0.3, 0.1, (0.3, 3.0)  # share of images with a covered patch, its largest area


def change_images(images, rng):
    """{name: grey image} with one sample's random changes; shapes stay the same."""
    gain = np.exp(rng.uniform(*np.log(BRIGHTNESS)))
    contrast = rng.uniform(*CONTRAST)
    changed = dict(images)
    for name in (camera for camera in CAMERAS if camera in images):
        height, width = images[name].shape
        keep = 1 - rng.uniform(0, CROP)
        matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), rng.uniform(-TURN_DEG, TURN_DEG), 1 / keep)
        reach = (1 / keep - 1) / 2  # no further than the part cut off
        matrix[:, 2] += rng.uniform(-reach, reach, 2) * (width, height)
        image = cv2.warpAffine(images[name], matrix, (width, height), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        mean = image.mean()
        image = np.clip(((image - mean) * contrast + mean) * gain, 0, 255)
        if rng.random() < COVER:
            area = rng.uniform(0, COVER_AREA) * height * width
            aspect = np.exp(rng.uniform(*np.log(COVER_ASPECT)))
            tall, wide = round(np.sqrt(area * aspect)), round(np.sqrt(area / aspect))
            y, x = rng.integers(-tall // 2, height - tall // 2), rng.integers(-wide // 2, width - wide // 2)
            image[max(0, y):max(0, y + tall), max(0, x):max(0, x + wide)] = rng.uniform(0, 255)
        changed[name] = np.rint(image).astype(np.uint8)
    return changed
