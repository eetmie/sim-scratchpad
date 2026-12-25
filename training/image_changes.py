"""Random changes to the training images, so that a policy does not rely on this camera's exact view and exposure."""

import cv2
import numpy as np

CAMERAS = ("cabin", "arm")  # height maps stay as they are
# Factor, drawn log-uniformly and shared by all cameras of a sample: the exposure. Around 1, as the sim's cabin pictures
# are as bright as the real ones since 2026-12-23 (sand 106 to 107). Older sets came out at about half: 0.5 to 3.5.
BRIGHTNESS = (0.45, 2.2)
# Some samples as if the lamps were off: 0.12 to 0.3 of normal in a real drive (2026-12-23). The camera's noise does not
# shrink with the picture; there it was about 0.1 to 0.3 times the square root of the grey level.
DARK, DARKNESS, DARK_NOISE = 0.1, (0.1, 0.45), 0.3
CONTRAST = (0.6, 1.4)  # around the image's mean
CROP, TURN_DEG = 0.05, 2.0  # up to this share of the view cut off, at any side, and the rest turned and enlarged again
COVER, COVER_AREA, COVER_ASPECT = 0.3, 0.1, (0.3, 3.0)  # share of images with a covered patch, its largest area


def change_images(images, rng):
    """{name: grey image} with one sample's random changes; shapes stay the same."""
    dark = rng.random() < DARK
    gain = np.exp(rng.uniform(*np.log(DARKNESS if dark else BRIGHTNESS)))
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
        if dark:
            noise = rng.standard_normal(image.shape, np.float32) * rng.uniform(0, DARK_NOISE) * np.sqrt(image)
            image = np.clip(image + noise, 0, 255)
        if rng.random() < COVER:
            area = rng.uniform(0, COVER_AREA) * height * width
            aspect = np.exp(rng.uniform(*np.log(COVER_ASPECT)))
            tall, wide = round(np.sqrt(area * aspect)), round(np.sqrt(area / aspect))
            y, x = rng.integers(-tall // 2, height - tall // 2), rng.integers(-wide // 2, width - wide // 2)
            image[max(0, y):max(0, y + tall), max(0, x):max(0, x + wide)] = rng.uniform(0, 255)
        changed[name] = np.rint(image).astype(np.uint8)
    return changed
