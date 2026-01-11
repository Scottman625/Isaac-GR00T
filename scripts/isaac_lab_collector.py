"""Isaac Lab based collector (alternative implementation).

This script uses Isaac Lab's SimulationApp API, which is the recommended approach if your project already uses Isaac Lab.

Differences between Isaac Lab and Isaac Sim:
- Isaac Lab: Uses `isaacsim.app.SimulationApp`, provides higher-level API and environment management
- Direct Isaac Sim usage: Uses kit extension system and low-level omni API

Recommended to use Isaac Lab approach if:
1. You are already using Isaac Lab for training/evaluation
2. Need to integrate with other Isaac Lab environments/tasks
3. Want to use Isaac Lab's environment configuration system

Usage:
  python scripts/isaac_lab_collector.py --urdf Robot.urdf --episodes 20 --length 200 --output output_dir

Note: This script requires Isaac Lab environment, cannot directly use --ext parameter to launch Isaac Sim.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# Import torch for tensor operations (Isaac Lab uses torch tensors)
try:
	import torch
except ImportError:
	torch = None


def run_with_isaac_lab(args, simulation_app):
	"""Execute collection using Isaac Lab's AppLauncher API.
	
	This is the recommended approach because:
	1. Cleaner API
	2. Better environment management
	3. Compatible with Isaac Lab ecosystem
	4. Proper camera support via --enable_cameras flag
	"""
	try:
		# Now we can import Isaac Lab/Sim modules
		import isaaclab.sim as sim_utils
		from isaaclab.actuators import ImplicitActuatorCfg
		from isaaclab.assets import ArticulationCfg, AssetBaseCfg
		from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
		from isaaclab.sensors import CameraCfg
		from isaaclab.sim.converters import UrdfConverterCfg
		from isaaclab.utils import configclass
		
		print("=" * 80)
		print("Isaac Lab Collector Started")
		print(f"Arguments: urdf={args.urdf}, episodes={args.episodes}, length={args.length}, output={args.output}")
		print("=" * 80)
		
		# Setup output directory
		output_dir = Path(args.output)
		output_dir.mkdir(parents=True, exist_ok=True)
		
		# Create output directory structure (matching collect_sim_data.py format)
		(output_dir / "data/chunk-000").mkdir(parents=True, exist_ok=True)
		(output_dir / "videos/chunk-000/observation.images.ego_view").mkdir(parents=True, exist_ok=True)
		(output_dir / "meta").mkdir(parents=True, exist_ok=True)
		
		# Camera parameters
		camera_width = 640
		camera_height = 480
		
		# Setup robot configuration
		robot_prim_path = "{ENV_REGEX_NS}/Robot"
		robot_cfg = None
		
		if args.urdf:
			urdf_path = Path(args.urdf)
			
			if urdf_path.suffix.lower() == '.urdf':
						# Configure URDF spawner
						# Set visual material for better contrast with dark ground
						urdf_spawn_cfg = sim_utils.UrdfFileCfg(
							asset_path=str(urdf_path),
							usd_dir=str(output_dir / "usd_cache"),
							usd_file_name=f"{urdf_path.stem}.usd",
							fix_base=False,  # Set to False for mobile robots
							joint_drive=UrdfConverterCfg.JointDriveCfg(
								gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
									stiffness=0.0,  # Will be overridden by actuators
									damping=0.0,    # Will be overridden by actuators
								),
								target_type="position",
							),
							visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.9, 0.9))  # Light gray for contrast
						)
						
						robot_cfg = ArticulationCfg(
							prim_path=robot_prim_path,
							spawn=urdf_spawn_cfg,
							init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
							actuators={
								"default": ImplicitActuatorCfg(
									joint_names_expr=[".*"],
									stiffness=100.0,
									damping=10.0,
									effort_limit=500.0,
									velocity_limit=10.0
								)
							}
						)
			else:
				# Assume USD file
				# Set visual material for better contrast with dark ground
				# Use light gray color (0.9, 0.9, 0.9) to contrast with dark ground (0.2, 0.2, 0.25)
				usd_spawn_cfg = sim_utils.UsdFileCfg(
					usd_path=str(urdf_path),
					visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.9, 0.9))  # Light gray for contrast
				)
				robot_cfg = ArticulationCfg(
					prim_path=robot_prim_path,
					spawn=usd_spawn_cfg,
					init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
					actuators={
						"default": ImplicitActuatorCfg(
							joint_names_expr=[".*"],
							stiffness=100.0,
							damping=10.0
						)
					}
				)
		else:
			print("Warning: No URDF/USD path provided. Data collection will use placeholder data.")
			print("Please provide --urdf argument to load a robot.")
		
		# Create ground plane configuration using CuboidCfg (to avoid Nucleus dependency)
		# GroundPlaneCfg requires ISAAC_NUCLEUS_DIR which may not be available
		# Use darker color (dark gray) for better contrast with white robot
		ground_spawn_cfg = sim_utils.CuboidCfg(
			size=(100.0, 100.0, 0.1),
			rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
			visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.25))  # Dark gray-blue for better contrast
		)
		
		# Define scene configuration function (dynamically create config class)
		def create_scene_cfg():
			"""Create scene configuration with robot."""
			if robot_cfg is not None:
				@configclass
				class DataCollectionSceneCfg(InteractiveSceneCfg):
					"""Configuration for data collection scene."""
					
					# Ground plane
					ground = AssetBaseCfg(
						prim_path="/World/defaultGroundPlane",
						spawn=ground_spawn_cfg
					)
					
					# Lights
					light = AssetBaseCfg(
						prim_path="/World/Light",
						spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
					)
					
					# Robot
					robot: ArticulationCfg = robot_cfg
					
					# Camera sensor (third-person view)
					camera = CameraCfg(
						prim_path="{ENV_REGEX_NS}/Camera",
						update_period=0.0,  # Update every frame
						height=camera_height,
						width=camera_width,
						data_types=["rgb"],
						spawn=sim_utils.PinholeCameraCfg(
							focal_length=24.0,
							focus_distance=400.0,
							horizontal_aperture=20.955,
							clipping_range=(0.1, 1.0e5)
						),
						offset=CameraCfg.OffsetCfg(
							pos=(2.0, 0.0, 1.5),  # Position relative to robot
							rot=(0.9659, 0.0, 0.2588, 0.0),  # Rotation for third-person view (30 deg pitch)
							convention="ros"
						)
					)
			else:
				@configclass
				class DataCollectionSceneCfg(InteractiveSceneCfg):
					"""Configuration for data collection scene (without robot)."""
					
					# Ground plane
					ground = AssetBaseCfg(
						prim_path="/World/defaultGroundPlane",
						spawn=ground_spawn_cfg
					)
					
					# Lights
					light = AssetBaseCfg(
						prim_path="/World/Light",
						spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
					)
					
					# Camera sensor (third-person view)
					camera = CameraCfg(
						prim_path="{ENV_REGEX_NS}/Camera",
						update_period=0.0,  # Update every frame
						height=camera_height,
						width=camera_width,
						data_types=["rgb"],
						spawn=sim_utils.PinholeCameraCfg(
							focal_length=24.0,
							focus_distance=400.0,
							horizontal_aperture=20.955,
							clipping_range=(0.1, 1.0e5)
						),
						offset=CameraCfg.OffsetCfg(
							pos=(2.0, 0.0, 1.5),  # Position relative to robot
							rot=(0.9659, 0.0, 0.2588, 0.0),  # Rotation for third-person view (30 deg pitch)
							convention="ros"
						)
					)
			
			return DataCollectionSceneCfg
		
		# Create scene configuration class
		DataCollectionSceneCfg = create_scene_cfg()
		
		# Setup simulation context
		sim_cfg = sim_utils.SimulationCfg(dt=0.01)
		sim = sim_utils.SimulationContext(sim_cfg)
		sim.reset()
		print("Simulation context initialized")
		
		# Create scene (single environment for data collection)
		print("Creating scene...")
		scene_cfg = DataCollectionSceneCfg(num_envs=1, env_spacing=2.0)
		
		try:
			scene = InteractiveScene(cfg=scene_cfg)
			sim.reset()
			print("Scene created successfully")
		except AttributeError as e:
			if "set_merge_fixed_ignore_inertia" in str(e):
				print("\n" + "=" * 80)
				print("ERROR: URDF conversion failed due to version incompatibility")
				print("=" * 80)
				print("This is a known issue with Isaac Lab's URDF converter and Isaac Sim versions.")
				print("\nSOLUTION: Please convert your URDF file to USD first, then use the USD file.")
				print("\nTo convert URDF to USD, run:")
				print(f'  isaaclab.bat -p IsaacLab/scripts/tools/convert_urdf.py "{args.urdf}" "output.usd" --fix-base')
				print("\nThen use the USD file with --urdf argument:")
				print(f'  python scripts/isaac_lab_collector.py --urdf output.usd ...')
				print("=" * 80)
				raise
			else:
				raise
		
		# Get robot and camera from scene
		try:
			robot = scene["robot"]
		except KeyError:
			robot = None
		
		try:
			camera = scene["camera"]
		except KeyError:
			camera = None
		
		if robot is None:
			print("Warning: Robot not found in scene. Using placeholder data.")
		
		# Initialize data collection variables
		episodes_data = []
		all_records = []
		global_index = 0
		sim_dt = sim.get_physics_dt()
		
		print(f"Starting data collection: {args.episodes} episodes, {args.length} steps each")
		
		# Initialize scene (warmup steps)
		if robot is not None:
			scene.write_data_to_sim()
		sim.render()  # Initial render to initialize camera
		
		episode_count = 0
		step_count = 0
		
		# Simple policy: random walk with alternating leg movement
		np.random.seed(42)
		
		while episode_count < args.episodes and simulation_app.is_running():
				# Reset simulation for new episode
				scene.reset()
				sim.reset()
				episode_count += 1
				print(f"\n📹 收集 episode {episode_count}/{args.episodes}")
				
				# Store episode data
				episode_images = []
				episode_records = []
				
				# Reset robot to default state if available
				if robot is not None:
					root_state = robot.data.default_root_state.clone()
					robot.write_root_pose_to_sim(root_state[:, :7])
					robot.write_root_velocity_to_sim(root_state[:, 7:])
					joint_pos, joint_vel = robot.data.default_joint_pos.clone(), robot.data.default_joint_vel.clone()
					robot.write_joint_state_to_sim(joint_pos, joint_vel)
					num_joints = joint_pos.shape[1] if len(joint_pos.shape) > 1 else len(joint_pos)
				else:
					num_joints = 18  # Default placeholder
				
				# Run episode
				# Get default joint positions for natural walking pattern (once per episode)
				default_joint_pos = robot.data.default_joint_pos.clone() if robot is not None and torch is not None else None
				
				for step in range(args.length):
					# Generate action (improved walking pattern: sinusoidal walking)
					if robot is not None and torch is not None and default_joint_pos is not None:
						# Start from default joint positions (natural standing pose)
						action_tensor = default_joint_pos.clone()
						
						# Create walking pattern using sinusoidal waves
						# This creates a more natural alternating leg movement
						sim_time = step * sim_dt
						walk_frequency = 1.0  # Hz - steps per second
						walk_amplitude = 0.3  # radians - how much to bend joints
						
						# Phase offset between left and right legs (180 degrees = pi)
						left_phase = 2.0 * np.pi * walk_frequency * sim_time
						right_phase = left_phase + np.pi  # 180 degree offset
						
						# Convert to torch tensors for computation
						left_phase_torch = torch.tensor(left_phase, device=sim.device, dtype=torch.float32)
						right_phase_torch = torch.tensor(right_phase, device=sim.device, dtype=torch.float32)
						walk_amp_torch = torch.tensor(walk_amplitude, device=sim.device, dtype=torch.float32)
						
						# Apply sinusoidal walking pattern
						# Assuming a typical biped structure: hip joints at indices 0,1, knee joints at 2,3, etc.
						# Adjust these indices based on your robot's joint structure
						if num_joints >= 4:
							# Left leg (typical: hip, knee, ankle...)
							# Use modulo to handle different joint structures
							left_hip_idx = 0 if num_joints > 0 else None
							left_knee_idx = 2 if num_joints > 2 else None
							right_hip_idx = 1 if num_joints > 1 else None
							right_knee_idx = 3 if num_joints > 3 else None
							
							if left_hip_idx is not None:
								# Hip flexion for walking
								action_tensor[0, left_hip_idx] += walk_amp_torch * torch.sin(left_phase_torch) * 0.5
							if left_knee_idx is not None:
								# Knee flexion (lift leg)
								action_tensor[0, left_knee_idx] += walk_amp_torch * (torch.sin(left_phase_torch) + 1.0) * 0.5
							if right_hip_idx is not None:
								# Right hip (opposite phase)
								action_tensor[0, right_hip_idx] += walk_amp_torch * torch.sin(right_phase_torch) * 0.5
							if right_knee_idx is not None:
								# Right knee (opposite phase)
								action_tensor[0, right_knee_idx] += walk_amp_torch * (torch.sin(right_phase_torch) + 1.0) * 0.5
						
						# Add small noise for natural variation
						action_tensor += torch.randn_like(action_tensor) * 0.02
						
						# Clamp to joint limits if available
						if hasattr(robot, 'data') and hasattr(robot.data, 'soft_joint_pos_limits'):
							action_tensor = torch.clamp(
								action_tensor,
								robot.data.soft_joint_pos_limits[..., 0],
								robot.data.soft_joint_pos_limits[..., 1]
							)
						
						# Apply action to robot
						robot.set_joint_position_target(action_tensor)
						scene.write_data_to_sim()
						
						action_np = action_tensor[0].cpu().numpy()
					else:
						action_np = np.zeros(num_joints, dtype=np.float32)
					
					# Step simulation
					sim.step()
					step_count += 1
					
					# Update scene buffers
					scene.update(sim_dt)
					
					# Collect data
					if camera is not None and "rgb" in camera.data.output:
						# Get camera image (shape: [num_envs, H, W, 3])
						rgb_tensor = camera.data.output["rgb"]
						if torch is not None:
							# Convert to numpy and extract first environment
							image = rgb_tensor[0].cpu().numpy()  # Shape: (H, W, 3)
							# Ensure uint8 format and correct range
							if image.dtype != np.uint8:
								image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
						else:
							image = np.zeros((camera_height, camera_width, 3), dtype=np.uint8)
					else:
						image = np.zeros((camera_height, camera_width, 3), dtype=np.uint8)
					
					episode_images.append(image)
					
					# Get robot state
					if robot is not None:
						# Joint positions and velocities
						joint_pos = robot.data.joint_pos[0].cpu().numpy() if torch is not None else np.zeros(num_joints, dtype=np.float32)
						joint_vel = robot.data.joint_vel[0].cpu().numpy() if torch is not None else np.zeros(num_joints, dtype=np.float32)
						
						# IMU data (linear velocity, angular velocity, quaternion)
						root_vel = robot.data.root_vel_w[0].cpu().numpy() if torch is not None else np.zeros(6, dtype=np.float32)
						root_quat = robot.data.root_quat_w[0].cpu().numpy() if torch is not None else np.array([0, 0, 0, 1], dtype=np.float32)
						
						linear_vel = root_vel[:3]
						angular_vel = root_vel[3:6]
						
						# Contact sensors (simplified: assume no contact for now)
						# In a real implementation, you would use ContactSensorCfg
						foot_contact = np.array([0.0, 0.0], dtype=np.float32)
						
						# Build observation state vector
						observation_state = np.concatenate([
							joint_pos,      # N dimensions
							joint_vel,      # N dimensions
							linear_vel,     # 3 dimensions
							angular_vel,    # 3 dimensions
							root_quat,      # 4 dimensions
							foot_contact    # 2 dimensions
						]).astype(np.float32)
						
						# Ensure correct size (should match expected format)
						if len(observation_state) < 47:
							# Pad with zeros if needed
							padding = np.zeros(47 - len(observation_state), dtype=np.float32)
							observation_state = np.concatenate([observation_state, padding])
						elif len(observation_state) > 47:
							# Truncate if needed
							observation_state = observation_state[:47]
					else:
						observation_state = np.zeros(47, dtype=np.float32)
					
					# Create record
					record = {
						"observation.state": observation_state.tolist(),
						"action": action_np.tolist() if isinstance(action_np, np.ndarray) else list(action_np),
						"timestamp": step * sim_dt,
						"annotation.human.action.task_description": 0,
						"task_index": 0,
						"episode_index": episode_count - 1,
						"index": global_index,
						"next.reward": 0.0,  # Would be computed from task
						"next.done": False,  # Would be determined from termination conditions
					}
					episode_records.append(record)
					global_index += 1
					
					if step % 50 == 0:
						print(f"  Step {step}/{args.length}")
				
				# Save episode video
				if episode_images:
					video_path = output_dir / f"videos/chunk-000/observation.images.ego_view/episode_{episode_count-1:06d}.mp4"
					fourcc = cv2.VideoWriter_fourcc(*'mp4v')
					out = cv2.VideoWriter(
						str(video_path),
						fourcc,
						1.0 / sim_dt,  # FPS = 1 / dt
						(camera_width, camera_height)
					)
					
					for frame in episode_images:
						# Convert RGB to BGR for OpenCV
						frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
						out.write(frame_bgr)
					
					out.release()
				
				# Save episode data as Parquet
				if episode_records:
					df = pd.DataFrame(episode_records)
					parquet_path = output_dir / f"data/chunk-000/episode_{episode_count-1:06d}.parquet"
					df.to_parquet(parquet_path)
					
					# Record episode info
					episodes_data.append({
						"episode_index": episode_count - 1,
						"tasks": [0],
						"length": len(episode_records)
					})
					
					all_records.extend(episode_records)
					print(f"  ✓ 儲存 {len(episode_records)} 幀，影片: {video_path.name}")
				
				print(f"Episode {episode_count} completed")
		
		# Save metadata files
		# episodes.jsonl
		with open(output_dir / "meta/episodes.jsonl", "w") as f:
			for ep in episodes_data:
				f.write(json.dumps(ep) + "\n")
		
		# tasks.jsonl
		with open(output_dir / "meta/tasks.jsonl", "w") as f:
			tasks = [
				{"task_index": 0, "task": "biped_walk"},
				{"task_index": 1, "task": "biped_balance"}
			]
			for task in tasks:
				f.write(json.dumps(task) + "\n")
		
		# info.json
		with open(output_dir / "meta/info.json", "w") as f:
			json.dump({
				"name": "biped_sim_robot",
				"language": "en",
				"license": "proprietary",
				"source": "isaac_lab_simulation",
				"num_episodes": episode_count,
				"total_frames": len(all_records),
			}, f, indent=2)
		
		print(f"\n✓ 資料收集完成！")
		print(f"  總 frames: {len(all_records)}")
		print(f"  儲存位置: {output_dir.absolute()}")
		
	except Exception as e:
		print(f"Error during data collection: {e}")
		import traceback
		traceback.print_exc()
		
	except ImportError as e:
		print(f"Warning: Isaac Lab modules not available: {e}")
		print("Data collection logic not implemented. Please ensure Isaac Lab is properly installed.")
	except Exception as e:
		print(f"Error during simulation: {e}")
		import traceback
		traceback.print_exc()


def main():
	# Import AppLauncher (must be done before other Isaac Lab imports)
	from isaaclab.app import AppLauncher
	
	parser = argparse.ArgumentParser(description="Isaac Lab Data Collector")
	parser.add_argument("--urdf", type=str, default=None, help="URDF or USD path")
	parser.add_argument("--render", action="store_true", help="Render in Isaac Sim UI (deprecated, use --headless instead)")
	parser.add_argument("--episodes", type=int, default=20, help="Number of episodes")
	parser.add_argument("--length", type=int, default=200, help="Length of each episode")
	parser.add_argument("--output", type=str, default="biped_long_run", help="Output directory")
	
	# Append AppLauncher CLI args (includes --enable_cameras, --headless, etc.)
	AppLauncher.add_app_launcher_args(parser)
	
	args = parser.parse_args()
	
	# If --render is specified, set headless=False (for backward compatibility)
	if args.render:
		args.headless = False
	
	# Launch Isaac Sim app with AppLauncher
	app_launcher = AppLauncher(args)
	simulation_app = app_launcher.app
	
	try:
		run_with_isaac_lab(args, simulation_app)
	finally:
		# Cleanup resources
		simulation_app.close()


if __name__ == "__main__":
	main()
