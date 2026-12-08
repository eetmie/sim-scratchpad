"""Small CPU checks for scan color, Gaussian projection, UV direction and material wiring."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from pxr import Usd, UsdShade

from sand_texture import _project, _radiance, _remove_calibration_cards, bake_sand_texture, create_sand_material, match_rendered_sand


class SandTextureTest(unittest.TestCase):
    def test_bake_keeps_physical_grain_resolution_and_writes_readable_provenance(self):
        calls = []

        def projection(samples, size, rotation, shape):
            yy, xx = np.mgrid[:shape[0], :shape[1]]
            rgb = np.array([0.74, 0.64, 0.52]) + (0.02 * np.sin(xx * 0.8) * np.sin(yy * 0.55))[..., None]
            alpha = np.ones(shape)
            if not calls:
                cy, cx = shape[0] // 2, shape[1] // 2
                alpha[cy-8:cy+8, cx-8:cx+8] = 0.65
            calls.append(True)
            return rgb * alpha[..., None], alpha

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.usdz"
            source.write_bytes(b"mocked scan")
            with patch("sand_texture._read_sand", return_value={"world": np.zeros((1, 3))}), \
                    patch("sand_texture._project", side_effect=projection):
                report = bake_sand_texture(source, np.eye(4), source, np.eye(4), [0, 0], [0.04, 0.06],
                                           0, [0, 0, 0], root / "bake")
            saved = json.loads((root / "bake/sand_texture.json").read_text())
            self.assertEqual(saved["projection_dimensions"], [200, 240])
            np.testing.assert_allclose(np.array(saved["texture_dimensions"]) * 0.0005, [0.04, 0.06], atol=0.0005)
            self.assertEqual(saved["texture_sha256"], report["texture_sha256"])
            with Image.open(root / "bake/sand_color.png") as image:
                rgb = np.asarray(image) / 255.
                cy, cx = rgb.shape[0] // 2, rgb.shape[1] // 2
                self.assertGreater(rgb[cy-6:cy+6, cx-6:cx+6, 0].std(), 0.006)

    def test_render_match_darkens_warms_and_strengthens_existing_grains(self):
        center = np.array([0.73249, 0.63140, 0.51164])
        source = np.array([np.zeros(3), center - 0.02, center, center + 0.02, np.ones(3)])
        original = source.copy()
        actual = match_rendered_sand(source)
        np.testing.assert_array_equal(source, original)
        self.assertTrue(np.isfinite(actual).all())
        self.assertTrue(((actual >= 0) & (actual <= 1)).all())
        np.testing.assert_allclose(actual[0], 0)
        np.testing.assert_allclose(actual[2], [0.719, 0.578, 0.464], atol=0.001)
        self.assertTrue((actual[2] < center).all())
        self.assertGreater(np.ptp(actual[2]), np.ptp(center))
        self.assertTrue(((actual[3] - actual[1]) > (source[3] - source[1])).all())

    def test_dc_color_is_view_independent_and_directional_sh_changes_sign(self):
        rgb = np.array([[0.8, 0.6, 0.4]])
        sh = np.zeros((1, 16, 3))
        sh[:, 0] = (rgb - 0.5) / 0.28209479177387814
        np.testing.assert_allclose(_radiance(sh, np.array([0., 0., -1.])), rgb)
        np.testing.assert_allclose(_radiance(sh, np.array([1., 0., 0.])), rgb)
        sh[:, 2] = (0.1, 0.1, 0.1)
        np.testing.assert_allclose(
            (_radiance(sh, np.array([0., 0., 1.])) + _radiance(sh, np.array([0., 0., -1.]))) / 2,
            rgb,
        )

    def test_orthographic_projection_rotates_ellipses_and_keeps_positive_v_at_top(self):
        samples = {
            "world": np.array([[0., 0.012, 0.]]), "xy": np.array([[0., 0.012]]),
            "alpha": np.array([0.6]), "rgb": np.array([[0.8, 0.6, 0.4]]),
            "scales": np.array([[0.003, 0.009, 0.001]]),
            "quaternions": np.array([[0., 0., 0., 1.]]), "transform": np.eye(4),
        }
        rgb, alpha = _project(samples, np.array([0.05, 0.05]), np.eye(2), (51, 51))
        peak_y, peak_x = np.unravel_index(alpha.argmax(), alpha.shape)
        self.assertEqual(peak_x, 25)
        self.assertLess(peak_y, 25)
        np.testing.assert_allclose(rgb[peak_y, peak_x], samples["rgb"][0]*alpha[peak_y, peak_x])
        yy, xx = np.mgrid[:51, :51]
        var_x = np.sum(alpha*(xx-25)**2) / alpha.sum()
        var_y = np.sum(alpha*(yy-(25-0.012/0.11*51))**2) / alpha.sum()
        self.assertGreater(var_y, 3*var_x)
        samples["quaternions"] = np.array([[0., 0., np.sqrt(0.5), np.sqrt(0.5)]])
        _, rotated = _project(samples, np.array([0.05, 0.05]), np.eye(2), (51, 51))
        rotated_var_x = np.sum(rotated*(xx-25)**2) / rotated.sum()
        rotated_var_y = np.sum(rotated*(yy-(25-0.012/0.11*51))**2) / rotated.sum()
        self.assertGreater(rotated_var_x, 3*rotated_var_y)

    def test_material_lights_the_srgb_texture_so_the_sand_takes_shadows(self):
        stage = Usd.Stage.CreateInMemory()
        material = create_sand_material(stage, "/Sand", "assets/sand/sand_color.png")
        self.assertTrue(material)
        surface = UsdShade.Shader(stage.GetPrimAtPath("/Sand/Surface"))
        texture = UsdShade.Shader(stage.GetPrimAtPath("/Sand/ColorTexture"))
        self.assertEqual(surface.GetInput("useSpecularWorkflow").Get(), 1)
        self.assertEqual(tuple(surface.GetInput("specularColor").Get()), (0., 0., 0.))
        self.assertAlmostEqual(surface.GetInput("roughness").Get(), 0.95)
        self.assertEqual(texture.GetInput("sourceColorSpace").Get(), "sRGB")
        self.assertEqual(texture.GetInput("wrapS").Get(), "repeat")
        self.assertEqual(texture.GetInput("wrapT").Get(), "repeat")
        self.assertEqual(str(texture.GetInput("file").Get()), "@assets/sand/sand_color.png@")
        self.assertEqual(surface.GetInput("diffuseColor").GetAttr().GetConnections()[0],
                         "/Sand/ColorTexture.outputs:rgb")
        # An emitted colour would be immune to shadows and slope shading.
        self.assertFalse(surface.GetInput("emissiveColor").HasConnectedSource())
        self.assertEqual(tuple(surface.GetInput("emissiveColor").Get()), (0., 0., 0.))
        # Re-authoring a scene saved with the old unlit material must also stop it emitting.
        surface.GetInput("emissiveColor").ConnectToSource(texture.ConnectableAPI(), "rgb")
        create_sand_material(stage, "/Sand", "assets/sand/sand_color.png")
        self.assertFalse(surface.GetInput("emissiveColor").HasConnectedSource())
        self.assertEqual(material.GetSurfaceOutput().GetAttr().GetConnections()[0],
                         "/Sand/Surface.outputs:surface")

    def test_paper_card_is_replaced_by_measured_grain_texture(self):
        yy, xx = np.mgrid[:512, :512]
        rgb = np.tile(np.array([0.74, 0.64, 0.52]), (512, 512, 1))
        rgb += (0.018*np.sin(xx*1.7)*np.sin(yy*2.3))[..., None]
        rgb[85:165, 75:175] = 0.96
        rgb[100:150, 90:160] = 0.04
        rgb[115:135, 110:140] = 0.96
        actual, replaced = _remove_calibration_cards(rgb, np.ones((512, 512)), np.ones((512, 512), bool))
        self.assertEqual(len(replaced), 1)
        patch = actual[90:160, 80:170]
        np.testing.assert_allclose(patch.mean(axis=(0, 1)), [0.74, 0.64, 0.52], atol=0.035)
        self.assertGreater(patch.std(axis=(0, 1)).min(), 0.005)


if __name__ == "__main__":
    unittest.main()
