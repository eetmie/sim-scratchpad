"""Bake the cut-out sand's captured appearance and compare it with the retained rim."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Sdf, Usd, UsdShade, UsdVol


def match_rendered_sand(rgb):
    """Correct the material response measured in the two 2026-11-26 RTX screenshots."""
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    # shortcut: fixed screenshot fit; recalibrate if the viewport's tone mapping or exposure changes.
    linear = np.clip(linear * (1.39555923, 1.11965467, 1.17455155)
                     + (-0.21639770, -0.10608344, -0.08186737), 0, 1)
    return np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)


def _radiance(coefficients, direction):
    """Real degree-three SH, evaluated along the camera ray in the source frame."""
    x, y, z = direction / np.linalg.norm(direction)
    basis = np.array([
        0.28209479177387814, -0.4886025119029199*y, 0.4886025119029199*z, -0.4886025119029199*x,
        1.0925484305920792*x*y, -1.0925484305920792*y*z,
        0.31539156525252005*(2*z*z-x*x-y*y), -1.0925484305920792*x*z,
        0.5462742152960396*(x*x-y*y), -0.5900435899266435*y*(3*x*x-y*y),
        2.890611442640554*x*y*z, -0.4570457994644658*y*(4*z*z-x*x-y*y),
        0.3731763325901154*z*(2*z*z-3*x*x-3*y*y),
        -0.4570457994644658*x*(4*z*z-x*x-y*y), 1.445305721320277*z*(x*x-y*y),
        -0.5900435899266435*x*(x*x-3*y*y),
    ])
    return np.maximum(0.5 + np.einsum("nsc,s->nc", coefficients, basis[:coefficients.shape[1]]), 0)


def _read_sand(path, transform, center, size, rotation, plane):
    stage = Usd.Stage.Open(str(path))
    if not stage:
        raise ValueError(f"Cannot open Gaussian asset: {path}")
    fields = [p for p in stage.Traverse() if p.IsA(UsdVol.ParticleField3DGaussianSplat)]
    if len(fields) != 1:
        raise ValueError("Expected one Gaussian field in the sand source")
    prim = fields[0]
    local = np.asarray(prim.GetAttribute("positions").Get())
    world = local.astype(np.float64) @ transform[:3, :3] + transform[3, :3]
    xy = (world[:, :2] - center) @ rotation
    residual = world[:, 2] - (world[:, :2] @ plane[:2] + plane[2])
    alpha = np.asarray(prim.GetAttribute("opacities").Get())
    mask = (np.abs(xy) < size / 2 + 0.055).all(axis=1) & (np.abs(residual) < 0.018) & (alpha > 0.03)
    if mask.sum() < 100:
        raise ValueError("Insufficient sand Gaussians around the measured rim")
    degree = int(prim.GetAttribute("radiance:sphericalHarmonicsDegree").Get())
    if not 0 <= degree <= 3:
        raise ValueError("This sand bake supports spherical harmonic degrees zero through three")
    sh = np.asarray(prim.GetAttribute("radiance:sphericalHarmonicsCoefficients").Get()).reshape(
        len(local), (degree + 1) ** 2, 3
    )[mask]
    direction = np.array([0., 0., -1.]) @ np.linalg.inv(transform[:3, :3])
    return {
        "world": world[mask], "xy": xy[mask], "alpha": alpha[mask], "rgb": _radiance(sh, direction),
        "scales": np.asarray(prim.GetAttribute("scales").Get())[mask],
        "quaternions": np.asarray(prim.GetAttribute("orientations").Get())[mask],
        "transform": transform,
    }


def _project(samples, size, rotation, shape):
    """CPU orthographic alpha projection of the measured Gaussian ellipses, without RTX shading."""
    height, width = shape
    extent = size + 0.06
    q = samples["quaternions"].astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    x, y, z, w = q.T
    rot = np.stack([
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ], axis=1).reshape(-1, 3, 3)
    world_rot = np.einsum("ij,njk->nik", samples["transform"][:3, :3].T, rot)
    axes = np.zeros((2, 3))
    axes[0, :2] = rotation[:, 0] * width / extent[0]
    axes[1, :2] = -rotation[:, 1] * height / extent[1]
    projected = np.einsum("ij,njk->nik", axes, world_rot) * samples["scales"][:, None, :]
    covariance = np.einsum("nik,njk->nij", projected, projected)
    covariance += 0.3 * np.eye(2)[None]
    centers = np.column_stack([
        (samples["xy"][:, 0] / extent[0] + 0.5) * width - 0.5,
        (0.5 - samples["xy"][:, 1] / extent[1]) * height - 0.5,
    ])
    rgb = np.zeros((height, width, 3), np.float64)
    coverage = np.zeros((height, width), np.float64)
    for i in np.argsort(samples["world"][:, 2]):
        radius = 3.5 * np.sqrt(np.diag(covariance[i]))
        lo = np.maximum(np.floor(centers[i] - radius).astype(int), 0)
        hi = np.minimum(np.ceil(centers[i] + radius).astype(int) + 1, [width, height])
        if np.any(lo >= hi):
            continue
        yy, xx = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
        dx, dy = xx - centers[i, 0], yy - centers[i, 1]
        inverse = np.linalg.inv(covariance[i])
        distance = inverse[0, 0]*dx*dx + 2*inverse[0, 1]*dx*dy + inverse[1, 1]*dy*dy
        opacity = np.minimum(0.99, samples["alpha"][i] * np.exp(-0.5 * distance))
        target = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
        rgb[target] = rgb[target] * (1-opacity[..., None]) + samples["rgb"][i] * opacity[..., None]
        coverage[target] = coverage[target] * (1-opacity) + opacity
    return rgb, coverage


def _summary(rgb, mask):
    return {"pixels": int(mask.sum()), "mean_srgb": rgb[mask].mean(axis=0).tolist(),
            "std_srgb": rgb[mask].std(axis=0).tolist()}


def _remove_calibration_cards(rgb, coverage, inside):
    """Replace large white paper cards with nearby measured sand, preserving the grains."""
    import cv2

    white = ((rgb.min(axis=2) > 0.83) & (np.ptp(rgb, axis=2) < 0.12) & inside).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    masks = []
    for contour in contours:
        if cv2.contourArea(contour) < 1000:
            continue
        mask = np.zeros(white.shape, np.uint8)
        corners = np.rint(cv2.boxPoints(cv2.minAreaRect(contour))).astype(np.int32)
        cv2.fillConvexPoly(mask, corners, 255)
        masks.append(cv2.dilate(mask, np.ones((31, 31), np.uint8)))
    if not masks:
        return rgb, []
    excluded = np.maximum.reduce(masks) != 0
    excluded |= coverage < 0.95
    result = rgb.copy()
    replacements = []
    for mask in masks:
        x, y, width, height = cv2.boundingRect(mask)
        candidates = []
        for sy in range(0, len(rgb) - height + 1, 8):
            for sx in range(0, rgb.shape[1] - width + 1, 8):
                if not excluded[sy:sy+height, sx:sx+width].any():
                    candidates.append(((sx-x)**2 + (sy-y)**2, sx, sy))
        if not candidates:
            raise ValueError("No clean neighboring sand patch can replace a calibration card")
        _, sx, sy = min(candidates)
        image = np.rint(result * 255).astype(np.uint8)
        patch = image[sy:sy+height, sx:sx+width].copy()
        # OpenCV erodes its input mask in place; keep the full replacement region.
        blended = cv2.seamlessClone(patch, image, mask[y:y+height, x:x+width].copy(),
                                    (x+width//2, y+height//2), cv2.NORMAL_CLONE)
        feather = np.minimum(cv2.distanceTransform(mask, cv2.DIST_L2, 3) / 8, 1)[..., None]
        result = result * (1-feather) + (blended / 255.) * feather
        replacements.append({"paper_bounds_pixels": [x, y, width, height],
                             "measured_sand_source_pixels": [sx, sy, width, height]})
    return result, replacements


def bake_sand_texture(original_asset, original_to_world, retained_asset, retained_to_world,
                      center_xy, size_xy, yaw_deg, surface_plane, output_dir):
    """Write the measured color texture, a labelled comparison, and its provenance report."""
    original_asset, retained_asset, output_dir = map(Path, (original_asset, retained_asset, output_dir))
    transforms = [np.asarray(m, dtype=np.float64) for m in (original_to_world, retained_to_world)]
    center, size, plane = map(lambda value: np.asarray(value, dtype=np.float64),
                              (center_xy, size_xy, surface_plane))
    if center.shape != (2,) or size.shape != (2,) or plane.shape != (3,) or (size <= 0).any():
        raise ValueError("Expected finite XY center, positive XY size, and a three-coefficient rim plane")
    if not all(np.isfinite(v).all() for v in [center, size, plane, *transforms, np.array(yaw_deg)]):
        raise ValueError("Sand bake coordinates must be finite")
    if any(m.shape != (4, 4) or abs(np.linalg.det(m[:3, :3])) < 1e-12 for m in transforms):
        raise ValueError("Sand source transforms must be invertible 4x4 matrices")
    theta = np.radians(yaw_deg)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    samples = [_read_sand(p, m, center, size, rotation, plane)
               for p, m in zip((original_asset, retained_asset), transforms)]
    # Keep grain detail at 0.5 mm per texel when the opening grows.
    shape = tuple(map(int, np.ceil((size[::-1] + 0.06) / 0.0005)))
    (reference, old_alpha), (real, real_alpha) = [_project(s, size, rotation, shape) for s in samples]
    # The opaque material needs captured color, not color attenuated over the projection's black background.
    reference = reference / np.maximum(old_alpha[..., None], 1e-6)
    reference, real = np.clip(reference, 0, 1), np.clip(real, 0, 1)
    height, width = shape
    yy, xx = np.mgrid[:height, :width]
    coordinates = np.stack([((xx+0.5)/width-0.5)*(size[0]+0.06),
                            (0.5-(yy+0.5)/height)*(size[1]+0.06)], axis=-1)
    inside = (np.abs(coordinates) < size / 2).all(axis=-1)
    collar = ~inside & (np.abs(coordinates) < size / 2 + 0.02).all(axis=-1)
    collar &= (old_alpha > 0.95) & (real_alpha > 0.95)
    training = collar & (((xx//8 + yy//8) % 2) == 0)
    validation = collar & ~training
    if min(training.sum(), validation.sum()) < 100:
        raise ValueError("Not enough opaque retained rim pixels to match the sand appearance")
    source_std = reference[training].std(axis=0)
    gain = np.clip(real[training].std(axis=0) / np.maximum(source_std, 1e-6), 0.5, 2)
    offset = real[training].mean(axis=0) - gain * reference[training].mean(axis=0)
    matched = np.clip(reference * gain + offset, 0, 1)
    # Uncovered source pixels are filled from measured neighbors, never invented grain noise.
    missing = (old_alpha < 0.05).astype(np.uint8)
    if missing.any():
        import cv2
        filled = cv2.inpaint(np.rint(matched*255).astype(np.uint8), missing, 3, cv2.INPAINT_TELEA) / 255.
        matched[missing != 0] = filled[missing != 0]
    matched, cards = _remove_calibration_cards(matched, old_alpha, inside)
    x0, x1 = np.flatnonzero(inside.any(axis=0))[[0, -1]]
    y0, y1 = np.flatnonzero(inside.any(axis=1))[[0, -1]]
    texture = matched[y0:y1+1, x0:x1+1]
    output_dir.mkdir(parents=True, exist_ok=True)
    source_texture_path = output_dir / "sand_color.png"
    Image.fromarray(np.rint(texture*255).astype(np.uint8)).save(source_texture_path)
    texture_path = output_dir / "sand_color_matched.png"
    rendered_texture = match_rendered_sand(texture)
    Image.fromarray(np.rint(rendered_texture*255).astype(np.uint8)).save(texture_path)

    comparison = Image.new("RGB", (width*3, height+82), (24, 24, 24))
    baseline = real.copy()
    baseline[inside] = (0.50, 0.36, 0.20)
    final = real.copy()
    final[inside] = matched[inside]
    for i, image in enumerate((real, baseline, final)):
        comparison.paste(Image.fromarray(np.rint(np.clip(image, 0, 1)*255).astype(np.uint8)), (i*width, 50))
    draw = ImageDraw.Draw(comparison)
    for i, label in enumerate(("Retained scan: hole in the center", "Flat-palette reference (unlit)", "Scan-baked sand fill target")):
        draw.text((i*width+12, 12), label, fill="white")
    draw.text((12, height+59), "CPU orthographic Gaussian-data projection; this is not an Isaac Sim / RTX render.", fill="white")
    comparison_path = output_dir / "sand_comparison.png"
    comparison.save(comparison_path)
    report = {
        "method": "CPU orthographic Gaussian alpha projection, full degree-three source SH, held-out retained-rim color fit",
        "original_asset": original_asset.name, "retained_asset": retained_asset.name,
        "center_xy_m": center.tolist(), "size_xy_m": size.tolist(), "yaw_degrees": float(yaw_deg),
        "rim_plane": plane.tolist(), "original_to_world": transforms[0].tolist(),
        "retained_to_world": transforms[1].tolist(), "sample_counts": [len(s["world"]) for s in samples],
        "retained_rim": _summary(np.clip(real, 0, 1), validation),
        "original_flat_fill": {"mean_srgb": [0.5, 0.36, 0.2]},
        "baked_fill": _summary(matched, inside),
        "render_matched_texture": _summary(rendered_texture, np.ones(texture.shape[:2], bool)),
        "held_out_rim_before": _summary(np.clip(reference, 0, 1), validation),
        "held_out_rim_after": _summary(matched, validation),
        "color_gain": gain.tolist(), "color_offset": offset.tolist(),
        "held_out_mean_rgb_error_before": float(np.linalg.norm(reference[validation].mean(axis=0)-real[validation].mean(axis=0))),
        "held_out_mean_rgb_error_after": float(np.linalg.norm(matched[validation].mean(axis=0)-np.clip(real, 0, 1)[validation].mean(axis=0))),
        "texture": texture_path.name, "source_texture": source_texture_path.name,
        "render_correction": "Linear RGB gain/bias from the two 2026-11-26 screenshots; see match_rendered_sand",
        "comparison": comparison_path.name,
        "texture_dimensions": [texture.shape[1], texture.shape[0]],
        "projection_dimensions": [width, height], "texture_crop_pixels": [int(x0), int(y0), int(x1+1), int(y1+1)],
        "uv_convention": "u increases along the rectangle's local X; v increases along local Y; PNG top row is v=1",
        "source_uncovered_fraction": float(missing[inside].mean()),
        "source_completion": "Alpha-normalized Gaussian colors; inpaint only source opacity below 0.05",
        "removed_calibration_cards": cards,
        "card_completion": "Poisson-blended adjacent measured sand patches; no generated grain noise",
        "flat_palette_reference": "Unlit sRGB palette illustration, not a measured or rendered old sand material",
        "limitation": "The texture is lit by the scene's ceiling light through SAND_DIFFUSE_GAIN; refit that gain if the light, exposure or tone mapping changes.",
    }
    for label, path in (("original", original_asset), ("retained", retained_asset),
                        ("texture", texture_path), ("source_texture", source_texture_path),
                        ("comparison", comparison_path)):
        with path.open("rb") as stream:
            report[label+"_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    (output_dir / "sand_texture.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


# Linear RGB gain that keeps level sand under demo_env.usd's two ceiling lights as bright as the unlit scan bake.
# shortcut: fitted to RTX renders of those lights on 2026-12-08; refit with tools/sand_view.py if they change.
SAND_DIFFUSE_GAIN = (0.40, 0.45, 0.50)


def create_sand_material(stage, material_path, texture_asset_path):
    """Light the scan's sand colour so slopes shade and the arm, bucket and piles cast shadows."""
    material = UsdShade.Material.Define(stage, material_path)
    surface = UsdShade.Shader.Define(stage, f"{material_path}/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    surface.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set((0., 0., 0.))
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.)
    reader = UsdShade.Shader.Define(stage, f"{material_path}/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    texture = UsdShade.Shader.Define(stage, f"{material_path}/ColorTexture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture_asset_path)))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((*SAND_DIFFUSE_GAIN, 1.))
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    emissive = surface.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f)
    emissive.ClearSources()  # scenes saved before 2026-12-08 emitted the texture unlit
    emissive.Set((0., 0., 0.))
    surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    return material
