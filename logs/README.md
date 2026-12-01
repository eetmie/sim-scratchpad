# Local outputs

The demo writes camera captures, heightmaps and timing reports to `logs/depth_mapping/`.
Use `--depth-out PATH` for a separate run. Inspect a capture with
`uv run --no-sync python tools/inspect_heightmaps.py logs/depth_mapping --plot`.
Generated files in this directory stay local.
