import pybullet as p
import pybullet_data
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, Tuple
import json

class BipedSimulationEnv:
    """雙足機器人 PyBullet 模擬環境"""
    
    def __init__(self, urdf_path: str = None, render: bool = False):
        """
        Args:
            urdf_path: 機器人 URDF 檔案路徑
            render: 是否顯示模擬畫面
        """
        self.render = render
        
        # 連接到物理引擎
        if render:
            self.physics_client = p.connect(p.GUI)
        else:
            self.physics_client = p.connect(p.DIRECT)

        # 載入資源
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)

        # 載入地面
        self.plane_id = p.loadURDF("plane.urdf")

        # 載入機器人（此處以 humanoid 為示例）
        loaded = False
        if urdf_path:
            try:
                self.robot_id = p.loadURDF(urdf_path, basePosition=[0, 0, 1.0])
                loaded = True
            except Exception as e:
                print(f"⚠️ 無法載入指定 URDF '{urdf_path}': {e}")

        if not loaded:
            # 先嘗試載入預期的 humanoid（若放在 search path）；否則降級為 r2d2
            try:
                self.robot_id = p.loadURDF("humanoid.urdf", basePosition=[0, 0, 1.0])
                loaded = True
            except Exception:
                try:
                    self.robot_id = p.loadURDF("r2d2.urdf", basePosition=[0, 0, 1.0])
                    loaded = True
                    print("⚠️ 'humanoid.urdf' 未找到，改載入 'r2d2.urdf' 做為替代（非人形）")
                except Exception as e:
                    raise RuntimeError(
                        "找不到可載入的 URDF 檔案。請將 humanoid.urdf 放在工作目錄或透過 urdf_path 參數指定路徑。"
                    ) from e

        # 機器人資訊
        self._init_robot_info()

        # 相機參數
        self.camera_width = 640
        self.camera_height = 480

        # 目標位置（用於生成示範）
        self.target_pos = np.array([1.0, 0.0, 0.0])
        
    def _init_robot_info(self):
        """初始化機器人資訊"""
        num_joints = p.getNumJoints(self.robot_id)
        
        # 取得可控制關節
        self.controllable_joints = []
        self.joint_names = []
        
        for i in range(num_joints):
            info = p.getJointInfo(self.robot_id, i)
            joint_type = info[2]
            
            # 只控制旋轉關節，跳過固定關節
            if joint_type != p.JOINT_FIXED:
                self.controllable_joints.append(i)
                self.joint_names.append(info[1].decode('utf-8'))
        
        self.num_joints = len(self.controllable_joints)
        print(f"✓ 機器人有 {self.num_joints} 個可控關節")
        print(f"  關節名稱: {self.joint_names[:5]}...")  # 顯示前 5 個
    
    def get_observation(self) -> Dict[str, np.ndarray]:
        """取得觀測（影像 + 狀態）"""
        
        # 1. 取得影像
        # 設定相機位置（第三人稱視角）
        robot_pos, robot_orn = p.getBasePositionAndOrientation(self.robot_id)
        camera_distance = 2.0
        camera_yaw = 0
        camera_pitch = -30
        
        view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=robot_pos,
            distance=camera_distance,
            yaw=camera_yaw,
            pitch=camera_pitch,
            roll=0,
            upAxisIndex=2
        )
        
        projection_matrix = p.computeProjectionMatrixFOV(
            fov=60,
            aspect=self.camera_width / self.camera_height,
            nearVal=0.1,
            farVal=100
        )
        
        # 取得渲染影像
        width, height, rgb_img, depth_img, seg_img = p.getCameraImage(
            self.camera_width,
            self.camera_height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix
        )

        # PyBullet 可能回傳 flat tuple/list 或已經是 array；統一處理成 (H, W, 3) uint8
        if isinstance(rgb_img, (tuple, list)):
            arr = np.array(rgb_img, dtype=np.uint8)
            # 常見情況為 (H*W*4,) RGBA
            if arr.size == width * height * 4:
                arr = arr.reshape((height, width, 4))
                image = arr[:, :, :3]
            elif arr.size == width * height * 3:
                arr = arr.reshape((height, width, 3))
                image = arr
            else:
                # 退回到嘗試用 height/width 作最後手段
                try:
                    image = arr.reshape((height, width, -1))[:, :, :3]
                except Exception:
                    image = arr.reshape((height, width, 4))[:, :, :3]
        else:
            rgb = np.array(rgb_img, dtype=np.uint8)
            if rgb.ndim == 3 and rgb.shape[2] >= 3:
                image = rgb[:, :, :3]
            elif rgb.ndim == 1 and rgb.size == width * height * 4:
                image = rgb.reshape((height, width, 4))[:, :, :3]
            else:
                # 最後退回；確保 dtype
                image = rgb.astype(np.uint8)
        
        # 2. 取得機器人狀態
        joint_states = p.getJointStates(self.robot_id, self.controllable_joints)
        
        joint_positions = np.array([state[0] for state in joint_states], dtype=np.float32)
        joint_velocities = np.array([state[1] for state in joint_states], dtype=np.float32)
        
        # 3. 取得 IMU 資料（軀幹加速度與角速度）
        linear_vel, angular_vel = p.getBaseVelocity(self.robot_id)
        linear_vel = np.array(linear_vel, dtype=np.float32)
        angular_vel = np.array(angular_vel, dtype=np.float32)
        
        # 取得軀幹方向四元數
        _, quat = p.getBasePositionAndOrientation(self.robot_id)
        quat = np.array(quat, dtype=np.float32)
        
        # 4. 腳部接觸檢測（簡化：檢查腳關節與地面接觸）
        # 實際應使用接觸感測器
        left_foot_contact = self._check_contact(self.controllable_joints[-4])  # 假設倒數第 4 個為左腳
        right_foot_contact = self._check_contact(self.controllable_joints[-2])  # 假設倒數第 2 個為右腳
        foot_contact = np.array([left_foot_contact, right_foot_contact], dtype=np.float32)
        
        observation = {
            "image": image,  # (H, W, 3)
            "joint_positions": joint_positions,  # (num_joints,)
            "joint_velocities": joint_velocities,
            "imu": np.concatenate([linear_vel, angular_vel, quat]),  # 9 維
            "foot_contact": foot_contact,  # 2 維
        }
        
        return observation
    
    def _check_contact(self, joint_idx: int, threshold: float = 0.05) -> float:
        """檢查關節是否接觸地面"""
        # 使用通用的 getContactPoints API
        try:
            contact_points = p.getContactPoints(bodyA=self.robot_id, bodyB=self.plane_id, linkIndexA=joint_idx)
        except TypeError:
            # 舊版 pybullet 可能不支援命名參數
            contact_points = p.getContactPoints(self.robot_id, self.plane_id, joint_idx)

        return 1.0 if len(contact_points) > 0 else 0.0
    
    def apply_action(self, action: np.ndarray):
        """執行動作指令

        Args:
            action: 關節位置指令 (num_joints,) float32
        """
        # 位置控制
        p.setJointMotorControlArray(
            self.robot_id,
            self.controllable_joints,
            p.POSITION_CONTROL,
            targetPositions=action,
            forces=[500] * self.num_joints  # 最大力矩
        )
    
    def step(self) -> Dict:
        """模擬前進一步"""
        p.stepSimulation()
        obs = self.get_observation()

        # 計算回饋（簡單：向目標方向移動）
        robot_pos, _ = p.getBasePositionAndOrientation(self.robot_id)
        dist_to_target = np.linalg.norm(robot_pos[:2] - self.target_pos[:2])
        reward = -dist_to_target  # 距離越近回饋越高

        # 檢查是否跌倒
        done = robot_pos[2] < 0.5  # 重心高度過低表示跌倒

        return {
            "observation": obs,
            "reward": reward,
            "done": done,
        }
    
    def reset(self):
        """重置環境"""
        p.resetBasePositionAndOrientation(
            self.robot_id,
            [0, 0, 1.0],
            [0, 0, 0, 1]
        )

        # 重置所有關節到初始位置
        for joint_idx in self.controllable_joints:
            p.resetJointState(self.robot_id, joint_idx, 0, 0)

        # 幾步模擬以取得穩定觀測
        for _ in range(10):
            p.stepSimulation()

        return self.get_observation()
    
    def close(self):
        """關閉模擬"""
        p.disconnect()