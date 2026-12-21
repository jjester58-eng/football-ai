# Architecture Studio Local Companion (Milestone 01)

A small local-only companion for the Studio Hub. It creates local projects, accepts a Revit-exported model, prepares a Blender Python script, and can run Blender in background mode to create a starter `.blend` scene and PNG preview.

## Why it runs locally

Architectural source files can be large and may be commercially sensitive. The companion binds to `127.0.0.1` only and stores files under:

- Windows: `%USERPROFILE%\ArchitectureStudio`
- macOS/Linux: `~/ArchitectureStudio`

The model is not sent to a cloud API by this service.

## Windows quick start

1. Install Python 3.11 and Blender.
2. Double-click `start_architecture_studio.bat` from the repository folder.
3. The companion opens at [http://127.0.0.1:8765](http://127.0.0.1:8765).
4. Create a project and upload one FBX or GLB export.
5. Select **Prepare Blender scene**, then **Run Blender build**.

If Blender is installed but not found automatically, set `BLENDER_PATH` to the full path of `blender.exe` before starting the companion.

## Export guidance

- GLB is preferred when the export tool can package textures into a single file.
- FBX is supported; enable media embedding when the exporter provides that option.
- This first version intentionally accepts single-file formats only. OBJ/MTL and glTF sidecar assets are not yet accepted because their companion files must be packaged together.

## API

- `GET /api/health`
- `GET /api/projects`
- `POST /api/projects` with JSON `{"name":"Project name"}`
- `POST /api/projects/{id}/model` as multipart field `file`
- `POST /api/projects/{id}/prepare`
- `POST /api/projects/{id}/build`
- `GET /api/projects/{id}/preview`
- `GET /api/projects/{id}/download/{filename}`

## What the generated Blender script does

- Imports FBX or GLB.
- Calculates scene bounds to place a presentation camera.
- Adds neutral area lighting and a background.
- Saves `architecture_scene.blend` and renders `preview.png`.

It does not translate, resize, or otherwise edit imported mesh geometry. Material conversion, camera matching to Revit views, AI image enhancement, segmentation, and Geometry Guardian are future milestones.

## Limits and safety

- The service is intended for one user's local workstation, not public internet hosting.
- Maximum model upload is 2 GB.
- Only FBX and GLB are accepted in this milestone.
- Blender builds have a one-hour timeout.
- Keep the generated scene and compare its geometry and materials with the source export before using it as a final deliverable.
