"""Isaac Sim Collector Extension.

This extension wraps the isaac_sim_collector.py script to be executed as an Isaac Sim extension.
"""

import omni.ext
import sys
import argparse
from pathlib import Path


class IsaacSimCollectorExtension(omni.ext.IExt):
	"""Extension entry point that executes the collector script."""

	def on_startup(self, ext_id):
		"""Called when the extension is loaded."""
		print("=" * 80)
		print("Isaac Sim Collector Extension started")
		print("=" * 80)
		
		# Parse command line arguments from sys.argv
		# Arguments after -- are passed to extensions
		parser = argparse.ArgumentParser()
		parser.add_argument("--urdf", type=str, default=None, help="URDF or USD path")
		parser.add_argument("--render", action="store_true", help="Render in Isaac Sim UI")
		parser.add_argument("--episodes", type=int, default=20)
		parser.add_argument("--length", type=int, default=200)
		parser.add_argument("--output", type=str, default="biped_long_run")
		
		# Get arguments after -- from sys.argv
		args_list = []
		if '--' in sys.argv:
			dash_index = sys.argv.index('--')
			args_list = sys.argv[dash_index + 1:]
		
		try:
			args = parser.parse_args(args_list)
		except SystemExit:
			# argparse may call sys.exit() on help/error
			return
		
		print(f"Parsed arguments: urdf={args.urdf}, episodes={args.episodes}, length={args.length}, output={args.output}")
		
		# Import and run the collector function
		try:
			# Import the collector module
			script_dir = Path(__file__).parent.parent
			collector_script = script_dir / "isaac_sim_collector.py"
			
			if collector_script.exists():
				# Add the scripts directory to path
				if str(script_dir) not in sys.path:
					sys.path.insert(0, str(script_dir))
				
				# Import the run_in_isaac function using importlib
				import importlib.util
				spec = importlib.util.spec_from_file_location("isaac_sim_collector", collector_script)
				if spec is None or spec.loader is None:
					print(f"Error: Could not load spec from {collector_script}")
					return
				
				module = importlib.util.module_from_spec(spec)
				spec.loader.exec_module(module)
				
				# Run the collector function
				print("Calling run_in_isaac()...")
				module.run_in_isaac(args)
			else:
				print(f"Error: Collector script not found at {collector_script}")
		except Exception as e:
			print(f"Error running collector: {e}")
			import traceback
			traceback.print_exc()

	def on_shutdown(self):
		"""Called when the extension is unloaded."""
		print("Isaac Sim Collector Extension shutdown")

