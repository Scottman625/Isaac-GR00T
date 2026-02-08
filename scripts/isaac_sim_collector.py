"""Isaac Sim collector (using Isaac Sim API directly).

This script uses Isaac Sim's low-level API (omni.isaac) and executes through the extension system.

Differences from Isaac Lab approach:
- This script: Directly uses Isaac Sim + extension system (--ext parameter)
- Isaac Lab approach: Uses SimulationApp API (see isaac_lab_collector.py)

Selection recommendations:
- If the project already uses Isaac Lab: consider using isaac_lab_collector.py
- If just simple collection: use this script (current approach)

Usage example:
  - Execute in Isaac Sim Kit (recommended):
      <isaac-sim>/kit/kit.exe --ext scripts/isaac_sim_collector_extension -- --urdf Robot.urdf --episodes 20 --length 200

Note: To automatically execute this script in Isaac Sim, use the execution method provided by Isaac Sim kit
(usually requires running in kit environment or using kit's script parameter).
"""

import subprocess
import sys
import argparse
from pathlib import Path


# def run_pybullet_fallback(args):
# 	cmd = [
# 		"uv", "run", "python", "scripts/collect_sim_data.py",
# 		"--episodes", str(args.episodes),
# 		"--length", str(args.length),
# 		"--output", args.output
# 	]
# 	if args.urdf:
"""Isaac Sim collector.

This script is intended to be executed inside an Isaac Sim (Omniverse) Python environment
so it can import `omni` / `omni.isaac` and control the simulator directly.

It will NOT use PyBullet. If you run this script in a normal Python/uv environment it will
exit with instructions on how to run it inside Isaac Sim.

How to run inside Isaac Sim (two methods):

Method 1 - As Extension (recommended):
  D:\code\Python\Isaac-GR00T\_isaac_sim\isaac-sim.bat --ext D:\code\Python\Isaac-GR00T\scripts\isaac_sim_collector_extension -- --urdf Robot.urdf --episodes 20 --length 200 --output biped_long_run_headless

Method 2 - Using Script Engine parameter:
  D:\code\Python\Isaac-GR00T\_isaac_sim\isaac-sim.bat --/app/scriptEngine/filePath=D:\code\Python\Isaac-GR00T\scripts\isaac_sim_collector.py --/app/scriptEngine/args="--urdf Robot.urdf --episodes 20 --length 200 --output biped_long_run_headless"

Method 3 - Script Editor:
  Open Isaac Sim, go to Window -> Script Editor, load this file and run it.

Notes:
- Method 1 uses the extension format (recommended for --ext parameter)
- Method 2 uses the script engine parameter (alternative approach)
- Method 3 runs directly in the Isaac Sim UI

This script performs a simple simulation loop and prints progress. It includes TODO
places where you should add camera/state recording using `omni.isaac` sensors and
USD-prim manipulation depending on your robot asset format (USD preferred).
"""

import argparse
import sys
from pathlib import Path


def print_run_in_isaac_instructions(script_path: str, args_str: str = ""):
	print("omni.isaac not importable in this Python environment.")
	print("Run this script inside Isaac Sim (Kit). Example:")
	print(f"  {Path('_isaac_sim') / 'isaac-sim.bat'} --ext {script_path} -- {args_str}")
	print("Or open the Script Editor inside Isaac Sim and run the script there.")


def run_in_isaac(args):
	# NOTE: This function must be executed inside Isaac Sim's Python (kit) process.
	import omni
	# Kit commands helper (available inside Isaac Sim)
	from omni.kit import commands
	# USD helpers
	from omni.usd import get_context
	from pxr import UsdGeom, Sdf

	# We do NOT instantiate or step `World` here to avoid API/version mismatches.
	# Instead manipulate the USD stage directly to create visual debug prims.
	stage_context = get_context()
	stage = stage_context.get_stage()

	# Ensure /World prim exists
	try:
		world_prim = stage.GetPrimAtPath('/World')
		if not world_prim or not world_prim.IsValid():
			from pxr import UsdGeom
			UsdGeom.Xform.Define(stage, Sdf.Path('/World'))
			print('Created /World prim')

		# Quick visual debug: add a ground plane, a test cube and a camera under /World
		def _ensure_prim(path, prim_type='Cube', translate=(0, 0, 0.5), scale=(1, 1, 1), rotate=None):
			prim = stage.GetPrimAtPath(path)
			if prim and prim.IsValid():
				return False
			if prim_type == 'Cube':
				c = UsdGeom.Cube.Define(stage, Sdf.Path(path))
				UsdGeom.XformCommonAPI(c).SetTranslate(translate)
				UsdGeom.XformCommonAPI(c).SetScale(scale)
			elif prim_type == 'Camera':
				cam = UsdGeom.Camera.Define(stage, Sdf.Path(path))
				UsdGeom.XformCommonAPI(cam).SetTranslate(translate)
				if rotate is not None:
					UsdGeom.XformCommonAPI(cam).SetRotate(rotate)
			return True

		created_any = False
		created_any |= _ensure_prim('/World/TestCube', 'Cube', translate=(0.0, 0.0, 0.5), scale=(0.5, 0.5, 0.5))
		created_any |= _ensure_prim('/World/Ground', 'Cube', translate=(0.0, 0.0, -0.01), scale=(10.0, 10.0, 0.02))
		created_any |= _ensure_prim('/World/Camera', 'Camera', translate=(2.0, 2.0, 1.5), rotate=(-30.0, 45.0, 0.0))

		if created_any:
			# Save stage: only attempt Save() if root layer has a valid identifier (non-anonymous)
			try:
				root_layer = stage.GetRootLayer()
				ident = getattr(root_layer, 'identifier', None)
				if ident and not str(ident).startswith('anon'):
					root_layer.Save()
					print('Saved stage root layer:', ident)
				else:
					# anonymous stage; export to a temp usda file instead of Save()
					tmp_path = str(Path.cwd() / 'isaac_temp_stage.usda')
					try:
						root_layer.Export(tmp_path)
						print('Exported stage to', tmp_path)
					except Exception:
						print('Stage is anonymous and could not be saved or exported; UI should still refresh.')
			except Exception as e:
				print('Warning: failed to save or export stage root layer:', e)
			try:
				root = stage.GetPseudoRoot()
				children = [str(ch.GetPath()) for ch in root.GetChildren()]
				print('Stage root children:', children)
			except Exception as e:
				print('Could not list stage children:', e)
			print('Created visual debug prims under /World and saved stage')

		# Print top-level children under /World for verification
		world_children = [p.GetName() for p in stage.GetPrimAtPath('/World').GetChildren()]
		print('Prims under /World:', world_children)

	except Exception as e:
		print('Warning: failed to create or list prims on stage:', e)

	# TODO: Convert or load URDF -> USD prior to running, or accept USD path via --urdf
	if args.urdf:
		print('Attempting to import URDF into stage (best-effort).')

		def try_import_urdf(urdf_path: str) -> bool:
			"""Try several possible Isaac Sim / omni import APIs to convert URDF -> USD and place into stage.
			Returns True on success, False otherwise.
			This is best-effort: different Isaac Sim versions expose different helpers.
			"""
			from importlib import import_module
			from omni.kit import commands
			tried = []
			# Candidate kit command names (common patterns)
			cmd_candidates = [
				('URDFImport', {'file_path': urdf_path}),
				('urdf.import_urdf', {'urdf_path': urdf_path}),
				('isaac.import_urdf', {'urdf_path': urdf_path}),
				('urdf.import', {'input_path': urdf_path}),
			]
			for name, kwargs in cmd_candidates:
				try:
					print(f"Trying kit command: {name} with {kwargs}")
					commands.execute(name, **kwargs)
					print('Kit command succeeded:', name)
					return True
				except Exception as e:
					tried.append((name, str(e)))

			# Try importing known importer modules
			module_candidates = [
				'isaacsim.asset.importer.urdf',
				'isaacsim.asset.importer.urdf.importer',
				'omni.isaac.asset_importer.urdf',
				'omni.isaac.importers.urdf',
			]
			for mod_name in module_candidates:
				try:
					m = import_module(mod_name)
					for func in ('import_urdf', 'import', 'convert_urdf_to_usd'):
						if hasattr(m, func):
							print(f'Trying module {mod_name}.{func}()')
							try:
								getattr(m, func)(urdf_path)
								print('Module importer succeeded:', mod_name, func)
								return True
							except Exception as e:
								tried.append((mod_name + '.' + func, str(e)))
				except Exception as e:
					tried.append((mod_name, str(e)))

			print('URDF import attempts failed; details:')
			for t in tried:
				print(' -', t[0], ':', t[1])
			return False

		# perform the import attempt
		if not try_import_urdf(args.urdf):
			print('\nAutomatic URDF import failed. Manual steps:')
			print(' 1) In Isaac Sim: Window -> Content -> Import -> URDF and select your URDF and meshes folder')
			print(' 2) Or use the Asset Importer extension (URDF) in the Kit UI')
			print(' 3) After import, run this script again passing the generated USD path via --urdf <path_to_usd>')

	# We avoid attempting to step or initialize the physics World from this script
	# because API differences across Isaac Sim versions can cause AttributeError.
	# Instead, instruct the user how to proceed in the Kit UI.
	print("Stage prepared with debug prims. Please switch to Script Editor / Viewport in Isaac Sim:")
	print(" - Select /World/TestCube in the Stage and press 'F' to frame it in the viewport.")
	print(" - In the viewport camera dropdown choose the Camera prim if available.")
	print(" - To run physics/simulation, use the Isaac Sim Play button or initialize World from your app code.")

	# Try to find the imported prim (based on importer naming conventions), move it to /World/Robot, and export as a standalone USD file
	try:
		stage = get_context().get_stage()
		# Find candidate prim: prioritize matching the URDF filename (without extension)
		def _find_imported_prim_candidate(stage, urdf_path: str):
			try:
				import os
				basename = os.path.splitext(os.path.basename(urdf_path))[0] if urdf_path else ""
				world = stage.GetPrimAtPath('/World')
				if not world or not world.IsValid():
					return None
				for ch in world.GetChildren():
					name = ch.GetName()
					if basename and basename in name:
						return str(ch.GetPath())
				# fallback: look for names containing '_urdf' or 'robot'
				for ch in world.GetChildren():
					n = ch.GetName().lower()
					if '_urdf' in n or 'robot' in n:
						return str(ch.GetPath())
			except Exception:
				return None
			return None

		old = _find_imported_prim_candidate(stage, args.urdf)
		if old:
			dst_path = '/World/Robot'
			try:
				print(f"Moving imported prim {old} -> {dst_path}")
				commands.execute('MovePrims', paths=[old], dst_path=dst_path)
			except Exception as e:
				print('Failed to MovePrims:', e)
		else:
			print('No imported prim candidate found under /World; skipping MovePrims.')

		# If you want to export as a new USD file for future direct loading:
		try:
			root_layer = stage.GetRootLayer()
			tmp_usd = str(Path.cwd() / 'robot.usda')
			root_layer.Export(tmp_usd)
			print('Exported USD to', tmp_usd)
		except Exception as e:
			print('Could not export root layer (maybe anonymous):', e)
	except Exception as e:
		print('Warning: failed to relocate or export imported prim:', e)


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--urdf", type=str, default=None, help="URDF or USD path (USD preferred)")
	parser.add_argument("--render", action="store_true", help="Render in Isaac Sim UI")
	parser.add_argument("--episodes", type=int, default=20)
	parser.add_argument("--length", type=int, default=200)
	parser.add_argument("--output", type=str, default="biped_long_run")
	args = parser.parse_args()

	# Detect availability of omni.isaac
	try:
		import importlib.util
		spec = importlib.util.find_spec("omni.isaac")
		if spec is None:
			raise ImportError("omni.isaac not found")
	except Exception:
		# Provide clear instructions and exit (we will NOT fallback to PyBullet)
		script_path = Path(__file__).resolve()
		args_str = f"--urdf {args.urdf or ''} --episodes {args.episodes} --length {args.length} --output {args.output}"
		print_run_in_isaac_instructions(str(script_path), args_str)
		sys.exit(1)

	# Running inside Isaac Sim
	run_in_isaac(args)


if __name__ == "__main__":
	main()

