# inFAMOUS · Collision Tools

Check collision polygons, topology and alignment for BCUS98119. Start with [ec_collision.py](tools/ec_collision.py) and the [map research log](https://github.com/fabiandolecki/inFAMOUS-Map-Progress).

## Scope

This snapshot preserves the original tools and tests layout. Shared Python imports are copied into tools. Some scripts depend on local project settings, staged files, Blender or capture data excluded from Git. Review paths before running scripts that write files.

## Primary tools

- [collision_tree.py](tools/collision_tree.py): finds and checks records in any block of data, answers "is this point solid?" and line tests as the game does, and builds new records from convex bodies (`--test` checks itself)
- [build_c18_collision_test.py](tools/build_c18_collision_test.py)
- [ec_collision.py](tools/ec_collision.py)
- [ec_collision_alignment.py](tools/ec_collision_alignment.py)
- [ec_collision_embedded.py](tools/ec_collision_embedded.py)
- [ec_collision_survey.py](tools/ec_collision_survey.py)
- [parse_c18_merged_phys.py](tools/parse_c18_merged_phys.py)

## Local setup

Open PowerShell in the repository root. Create a Python environment with `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Check the imports of the selected script for optional libraries. Blender scripts require Blender’s Python environment. Keep local inputs in the relative staging layout expected by each script. Generated reports, exports and game data stay outside Git.

Run `python -m pip install numpy`. Check MANIFEST and SOURCES at the top of tools/ec_collision.py for the exact relative file names. With the manifest and original C18 input staged, run `python tools/ec_collision.py C18`.
