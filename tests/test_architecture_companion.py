import ast
import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException

from architecture_companion.main import make_blender_script, project_path


class ArchitectureCompanionTests(unittest.TestCase):
    def test_generated_blender_script_is_valid_python(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            script = make_blender_script(root / "sample.glb", root / "blender")
            ast.parse(script)
            self.assertIn('bpy.ops.import_scene.gltf', script)
            self.assertIn('architecture_scene.blend', script)
            self.assertIn('preview.png', script)

    def test_generated_script_does_not_scale_or_translate_model_geometry(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            script = make_blender_script(root / "sample.fbx", root / "blender")
            self.assertNotIn("obj.location =", script)
            self.assertNotIn("obj.scale =", script)
            self.assertNotIn("obj.dimensions =", script)

    def test_invalid_project_identifier_is_rejected(self):
        with self.assertRaises(HTTPException) as error:
            project_path("../outside")
        self.assertEqual(error.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
