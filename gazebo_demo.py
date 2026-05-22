"""
=============================================================
MODULE 5 — gazebo_demo.py
Edge VLA: Gazebo Harmonic + Webcam Demo
=============================================================

OVERVIEW
--------
Replaces the PyBullet simulation with Gazebo Harmonic (gz-sim),
which is the ROS2 Jazzy default simulator.

The webcam feeds real camera frames into the two-path inference
pipeline (Module 1 → Module 2). Classified intents drive a
Gazebo TurtleBot4 or generic differential-drive robot via ROS2
velocity and state topics, and the Gazebo scene is annotated
in real time using gz-transport markers and ROS2 overlays.

ARCHITECTURE
------------

    ┌──────────────────────────────────────────────────────────┐
    │  Webcam (cv2.VideoCapture)                               │
    └──────────────────┬───────────────────────────────────────┘
                       │  BGR frames (thread-safe queue)
    ┌──────────────────▼───────────────────────────────────────┐
    │  SLOW INFERENCE THREAD  (~10 Hz)                         │
    │  IntentionEngine.infer()  →  DecisionParser.process()    │
    │  fast CNN path + async SmolVLM fallback (Module 1 v3)    │
    └──────────────────┬───────────────────────────────────────┘
                       │  ParsedDecision (queue, maxsize=2)
    ┌──────────────────▼───────────────────────────────────────┐
    │  ROS2 FAST LOOP  (~30 Hz, rclpy timer)                   │
    │  GazeboBridgeNode                                        │
    │  • publishes /cmd_vel  (geometry_msgs/Twist)             │
    │  • publishes /cobot/*  topics (mirror of Module 3)        │
    │  • publishes marker overlays to Gazebo GUI               │
    │  • subscribes /model/robot/odometry → RobotState         │
    │  • captures webcam image → /camera/image_raw             │
    └──────────────────────────────────────────────────────────┘

GAZEBO INTEGRATION METHODS
---------------------------
Three levels, in order of preference:

  A) gz_sim Python bindings  (gz.sim, gz.transport — native Gazebo Harmonic)
     Used for: spawning marker shapes, reading model poses, writing entity
     commands without going through the ROS2 bridge.

  B) ROS2 ↔ Gazebo bridge  (ros_gz_bridge)
     Used for: /cmd_vel, /odom, /camera/image_raw.  These are standard
     ROS2 topics that the bridge already maps.

  C) subprocess gz topic pub  (fallback)
     Used when neither A nor B is available but gz CLI is on PATH.

The node detects which level is available at startup and selects
the best available path automatically.

ROBOT MOTION POLICY
--------------------
Intent → velocity command mapping:

    Neutral_Observation   →  stop   (linear=0,  angular=0)
    Request_Help          →  advance toward human  (linear=+0.3)
    Offer_Collaboration   →  slow advance  (linear=+0.2)
    Signal_Danger         →  back away + alert  (linear=-0.15)
    Emergency_Stop        →  full stop, repeated  (linear=0, angular=0)
    Request_Space         →  reverse  (linear=-0.3)
    Confirm_Task          →  hold + small turn  (linear=0, angular=+0.2)
    Unknown               →  stop

WORLD FILE
----------
A minimal Gazebo world is generated at startup:

    ~/.gazebo_vla/vla_world.sdf

It contains:
    - Ground plane + directional light
    - Simple cylinder "human" actor at (0, 3, 0)
    - Differential-drive robot at (0, 0, 0)  (TurtleBot4 URDF or fallback box)
    - ROS2 bridge plugin

RUN
---
Requires:
    source /opt/ros/jazzy/setup.bash
    source /opt/gz/harmonic/setup.bash  # or wherever Gazebo Harmonic is installed

    # Start Gazebo with the generated world:
    python gazebo_demo.py --generate_world

    # In a second terminal (or use --launch to do it automatically):
    python gazebo_demo.py --model_path /path/to/smolvlm_model

    # Dry-run (no ROS2, no Gazebo):
    python gazebo_demo.py --dry_run

DATA COLLECTION FOR TRAINING
-----------------------------
When --collect is passed, the node writes a JSONL dataset file:

    ~/.gazebo_vla/dataset_YYYYMMDD_HHMMSS.jsonl

Each line is a JSON record:

    {
      "timestamp":   1234567890.123,
      "frame_path":  "/path/to/frame_000123.jpg",   # saved to --data_dir
      "intent":      "Request_Help",
      "confidence":  "high",
      "path_used":   "fast",
      "fsm_state":   "Handover",
      "robot_state": { "base_x": 0.1, ... },
      "label":       null    # fill in during labelling pass
    }

Frames are saved as JPEG at the resolution the CNN sees (224×224).
The --label flag opens an OpenCV annotation window where you can
correct labels frame-by-frame using keyboard shortcuts:

    1–8  →  select intent class (shown in legend)
    s    →  save corrected label and advance
    d    →  delete this record
    q    →  quit labelling

DEPENDENCIES
------------
  Required:
    ROS2 Jazzy (sourced)
    pip install opencv-python torch torchvision transformers pillow

  For Gazebo integration:
    gz-sim (Gazebo Harmonic) with ros_gz_bridge

  For training data collection:
    (no extra deps — uses built-in json + cv2)

  Modules (must be on PYTHONPATH or same directory):
    inference_engine.py  (Module 1 v3)
    decision_parser.py   (Module 2)
=============================================================
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
import datetime
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Dependency checks
# ---------------------------------------------------------------------------

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    print("[WARN] opencv-python not found. Camera and annotation features disabled.")

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import MultiThreadedExecutor
    from std_msgs.msg import String, Float32
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import Image as RosImage
    from nav_msgs.msg import Odometry
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False
    print("[WARN] rclpy not found — ROS2 features disabled. Running in dry-run mode.")

# Gazebo Python bindings (optional, Harmonic+)
try:
    import gz.sim
    import gz.transport
    GZ_PYTHON_AVAILABLE = True
except ImportError:
    GZ_PYTHON_AVAILABLE = False

# ---------------------------------------------------------------------------
# Local module imports with helpful error messages
# ---------------------------------------------------------------------------

_THIS_DIR = Path(__file__).parent
sys.path.insert(0, str(_THIS_DIR))

try:
    from inference_engine import (
        IntentionEngine,
        InferenceResult,
        RobotState,
        INTENT_CLASSES,
        INTENT_TO_ACTION,
        N_CLASSES,
    )
    ENGINE_AVAILABLE = True
except ImportError as e:
    ENGINE_AVAILABLE = False
    print(f"[ERROR] inference_engine.py not found: {e}")
    print("        Place inference_engine.py in the same directory as this file.")

try:
    from decision_parser import DecisionParser, ParsedDecision
    PARSER_AVAILABLE = True
except ImportError as e:
    PARSER_AVAILABLE = False
    print(f"[ERROR] decision_parser.py not found: {e}")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FAST_LOOP_HZ     = 30
SLOW_SKIP_FRAMES = 3          # run VLM every Nth camera frame
CAMERA_INDEX     = 0
DEFAULT_MODEL    = str(Path.home() / "edge_vla_ws" / "smolvlm_model")
DATA_DIR_DEFAULT = str(Path.home() / ".gazebo_vla")

# ROS2 topics
TOPIC_CMD_VEL    = "/cmd_vel"
TOPIC_ODOM       = "/odom"
TOPIC_CAM_RAW    = "/camera/image_raw"
TOPIC_INTENT     = "/cobot/intent"
TOPIC_ACTION     = "/cobot/action"
TOPIC_URGENCY    = "/cobot/urgency"
TOPIC_LATENCY    = "/cobot/latency"
TOPIC_DECISION   = "/cobot/decision"
TOPIC_FSM        = "/cobot/fsm_state"
TOPIC_STATE_IN   = "/cobot/robot_state_input"

# Velocity commands per intent
INTENT_VELOCITY = {
    "Neutral_Observation": (0.0,  0.0),
    "Request_Help":        (0.3,  0.0),
    "Offer_Collaboration": (0.2,  0.0),
    "Signal_Danger":       (-0.15, 0.3),
    "Emergency_Stop":      (0.0,  0.0),
    "Request_Space":       (-0.3,  0.0),
    "Confirm_Task":        (0.0,  0.2),
    "Unknown":             (0.0,  0.0),
}

INTENT_LABELS = {i: c for i, c in enumerate(INTENT_CLASSES)}


# ---------------------------------------------------------------------------
# SDF World generator
# ---------------------------------------------------------------------------

_SDF_TEMPLATE = """<?xml version="1.0" ?>
<sdf version="1.9">
  <world name="vla_world">

    <!-- Plugins -->
    <plugin filename="gz-sim-physics-system"
            name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system"
            name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system"
            name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system"
            name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>

    <!-- ROS2 bridge plugin (requires ros_gz_sim installed) -->
    <plugin filename="gz_ros2_control" name="gz_ros2_control::GazeboSimROS2ControlPlugin">
      <parameters></parameters>
    </plugin>

    <!-- Light -->
    <light name="sun" type="directional">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.5 0.1 -0.9</direction>
    </light>

    <!-- Ground plane -->
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>
          <material>
            <ambient>0.8 0.8 0.8 1</ambient>
            <diffuse>0.8 0.8 0.8 1</diffuse>
          </material>
        </visual>
      </link>
    </model>

    <!-- Human actor (static cylinder representing a person) -->
    <model name="human">
      <static>true</static>
      <pose>0 3 0.9 0 0 0</pose>
      <link name="body">
        <visual name="body_vis">
          <geometry>
            <cylinder><radius>0.22</radius><length>1.5</length></cylinder>
          </geometry>
          <material>
            <ambient>0.4 0.55 0.8 1</ambient>
            <diffuse>0.4 0.55 0.8 1</diffuse>
          </material>
        </visual>
        <collision name="body_col">
          <geometry>
            <cylinder><radius>0.22</radius><length>1.5</length></cylinder>
          </geometry>
        </collision>
      </link>
      <link name="head">
        <pose>0 0 1.0 0 0 0</pose>
        <visual name="head_vis">
          <geometry><sphere><radius>0.18</radius></sphere></geometry>
          <material>
            <ambient>0.92 0.78 0.65 1</ambient>
            <diffuse>0.92 0.78 0.65 1</diffuse>
          </material>
        </visual>
      </link>
    </model>

    <!-- Robot (simple box as fallback; replace with TurtleBot4 URDF via ros2 launch) -->
    <model name="cobot">
      <pose>0 0 0.15 0 0 0</pose>
      <link name="base_link">
        <inertial>
          <mass>5.0</mass>
          <inertia><ixx>0.1</ixx><iyy>0.1</iyy><izz>0.1</izz></inertia>
        </inertial>
        <visual name="body_vis">
          <geometry>
            <cylinder><radius>0.32</radius><length>0.30</length></cylinder>
          </geometry>
          <material>
            <ambient>0.97 0.97 0.97 1</ambient>
            <diffuse>0.97 0.97 0.97 1</diffuse>
          </material>
        </visual>
        <collision name="body_col">
          <geometry>
            <cylinder><radius>0.32</radius><length>0.30</length></cylinder>
          </geometry>
        </collision>
      </link>

      <!-- Differential drive plugin -->
      <plugin filename="gz-sim-diff-drive-system"
              name="gz::sim::systems::DiffDrive">
        <left_joint>left_wheel_joint</left_joint>
        <right_joint>right_wheel_joint</right_joint>
        <wheel_separation>0.60</wheel_separation>
        <wheel_radius>0.10</wheel_radius>
        <odom_publish_frequency>30</odom_publish_frequency>
        <topic>/cmd_vel</topic>
        <odom_topic>/odom</odom_topic>
        <frame_id>odom</frame_id>
        <child_frame_id>base_link</child_frame_id>
      </plugin>

      <!-- Wheels -->
      <joint name="left_wheel_joint" type="revolute">
        <parent>base_link</parent><child>left_wheel</child>
        <axis><xyz>0 1 0</xyz></axis>
      </joint>
      <joint name="right_wheel_joint" type="revolute">
        <parent>base_link</parent><child>right_wheel</child>
        <axis><xyz>0 1 0</xyz></axis>
      </joint>
      <link name="left_wheel">
        <pose>0 0.30 -0.05 1.5707 0 0</pose>
        <visual name="v"><geometry><cylinder><radius>0.10</radius><length>0.04</length></cylinder></geometry></visual>
        <collision name="c"><geometry><cylinder><radius>0.10</radius><length>0.04</length></cylinder></geometry></collision>
      </link>
      <link name="right_wheel">
        <pose>0 -0.30 -0.05 1.5707 0 0</pose>
        <visual name="v"><geometry><cylinder><radius>0.10</radius><length>0.04</length></cylinder></geometry></visual>
        <collision name="c"><geometry><cylinder><radius>0.10</radius><length>0.04</length></cylinder></geometry></collision>
      </link>

      <!-- Status light sphere on top (colour changed via /gz/marker) -->
      <link name="status_light">
        <pose>0 0 0.32 0 0 0</pose>
        <visual name="light_vis">
          <geometry><sphere><radius>0.06</radius></sphere></geometry>
          <material>
            <ambient>0.0 0.9 0.1 1</ambient>
            <diffuse>0.0 0.9 0.1 1</diffuse>
            <emissive>0.0 0.5 0.05 1</emissive>
          </material>
        </visual>
      </link>
    </model>

  </world>
</sdf>
"""


def generate_world(data_dir: str) -> Path:
    """Write the SDF world file to disk and return its path."""
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    world_path = out_dir / "vla_world.sdf"
    world_path.write_text(_SDF_TEMPLATE)
    print(f"[WORLD] World file written to: {world_path}")
    print(f"[WORLD] Launch with:")
    print(f"         gz sim {world_path}")
    return world_path


# ---------------------------------------------------------------------------
# Camera thread (same pattern as Module 3, self-contained here)
# ---------------------------------------------------------------------------

class CameraThread(threading.Thread):

    def __init__(self, camera_index: int = 0, maxsize: int = 2):
        super().__init__(daemon=True, name="CameraThread")
        self.camera_index = camera_index
        self.frame_queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self._stop_event  = threading.Event()

    def run(self):
        if not CV2_AVAILABLE:
            print("[CAMERA] opencv not available.")
            return
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print(f"[CAMERA] Could not open camera {self.camera_index}.")
            return
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print(f"[CAMERA] Opened camera {self.camera_index}")

        while not self._stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self.frame_queue.put(frame)

        cap.release()

    def stop(self):
        self._stop_event.set()

    def get_frame(self, timeout: float = 0.1):
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None


# ---------------------------------------------------------------------------
# Data collector (training data recording)
# ---------------------------------------------------------------------------

class DataCollector:
    """
    Saves frames and inference records for later labelling and training.

    Frame naming:  frame_{index:06d}.jpg
    Record format: one JSON dict per line in dataset.jsonl
    """

    def __init__(self, data_dir: str, enabled: bool = True):
        self.enabled  = enabled
        self._dir     = Path(data_dir)
        self._index   = 0
        self._records = []

        if not enabled:
            return

        self._dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self._jsonl_path = self._dir / f"dataset_{stamp}.jsonl"
        self._jsonl_file = open(self._jsonl_path, "a", encoding="utf-8")
        print(f"[DATA] Recording to {self._jsonl_path}")

    # ------------------------------------------------------------------

    def record(
        self,
        frame_bgr:   np.ndarray,
        decision:    "ParsedDecision",
        robot_state: Optional[RobotState],
    ):
        """Save frame as JPEG and append a JSONL record."""
        if not self.enabled:
            return

        self._index += 1
        frame_name = f"frame_{self._index:06d}.jpg"
        frame_path = self._dir / frame_name

        # Resize to CNN input size before saving (saves disk space + matches training)
        small = cv2.resize(frame_bgr, (224, 224), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(frame_path), small, [cv2.IMWRITE_JPEG_QUALITY, 85])

        record = {
            "timestamp":   time.time(),
            "frame_path":  str(frame_path),
            "intent":      decision.intent,
            "confidence":  decision.confidence,
            "path_used":   decision.path_used,
            "fsm_state":   decision.fsm_state,
            "action":      decision.action,
            "urgency":     decision.urgency,
            "smoothed":    decision.smoothed,
            "robot_state": asdict(robot_state) if robot_state else None,
            "label":       None,   # fill during labelling pass
        }
        self._jsonl_file.write(json.dumps(record) + "\n")
        self._jsonl_file.flush()

    def close(self):
        if self.enabled:
            self._jsonl_file.close()
            print(f"[DATA] Dataset closed: {self._jsonl_path}")


# ---------------------------------------------------------------------------
# Offline labelling tool
# ---------------------------------------------------------------------------

def run_labeller(dataset_path: str):
    """
    Interactive labelling loop using OpenCV.

    Keyboard shortcuts:
        1-8  → assign intent label (shown in legend)
        s    → save and advance
        d    → delete record
        q    → quit
    """
    if not CV2_AVAILABLE:
        print("[LABEL] opencv-python required for labelling.")
        return

    path = Path(dataset_path)
    if not path.exists():
        print(f"[LABEL] File not found: {path}")
        return

    with open(path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    print(f"[LABEL] Loaded {len(records)} records from {path}")
    print("[LABEL] Keys: 1-8 = class, s = save, d = delete, q = quit")
    for i, cls in enumerate(INTENT_CLASSES, 1):
        print(f"         {i} → {cls}")

    modified = []
    i = 0
    while i < len(records):
        rec = records[i]
        frame_path = rec.get("frame_path", "")
        frame = cv2.imread(frame_path) if frame_path and Path(frame_path).exists() else None

        if frame is None:
            frame = np.zeros((224, 224, 3), dtype=np.uint8)

        # Overlay info
        disp = cv2.resize(frame, (448, 448))
        overlay = f"[{i+1}/{len(records)}] auto: {rec['intent']}"
        if rec.get("label"):
            overlay += f"  corrected: {rec['label']}"
        cv2.putText(disp, overlay, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        cv2.putText(disp, f"conf: {rec['confidence']}  path: {rec.get('path_used','')}",
                    (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1)

        for j, cls in enumerate(INTENT_CLASSES, 1):
            col = (0, 200, 255) if rec.get("label") == cls else (180, 180, 180)
            cv2.putText(disp, f"{j}: {cls}", (6, 60 + j * 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)

        cv2.imshow("Edge VLA Labeller", disp)
        key = cv2.waitKey(0) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('s'):
            modified.append(rec)
            i += 1
        elif key == ord('d'):
            # skip (don't append)
            i += 1
        elif ord('1') <= key <= ord('8'):
            idx = key - ord('1')
            if idx < len(INTENT_CLASSES):
                rec["label"] = INTENT_CLASSES[idx]
        # any other key: redisplay same frame

    cv2.destroyAllWindows()

    # Write corrected records back
    corrected_path = path.with_suffix(".corrected.jsonl")
    with open(corrected_path, "w", encoding="utf-8") as f:
        for rec in modified:
            f.write(json.dumps(rec) + "\n")
    print(f"[LABEL] Saved {len(modified)} corrected records to {corrected_path}")


# ---------------------------------------------------------------------------
# Inference worker (slow loop thread)
# ---------------------------------------------------------------------------

class InferenceWorker(threading.Thread):
    """
    Runs at ~10 Hz in a background thread.
    Reads frames from camera, runs IntentionEngine + DecisionParser,
    pushes ParsedDecision to decision_queue.
    """

    def __init__(
        self,
        engine:          "IntentionEngine",
        parser:          "DecisionParser",
        camera:          CameraThread,
        decision_queue:  queue.Queue,
        collector:       DataCollector,
        robot_state_ref: list,
        skip_frames:     int = SLOW_SKIP_FRAMES,
        verbose:         bool = False,
    ):
        super().__init__(daemon=True, name="InferenceWorker")
        self._engine         = engine
        self._parser         = parser
        self._camera         = camera
        self._dq             = decision_queue
        self._collector      = collector
        self._rs_ref         = robot_state_ref
        self._skip           = skip_frames
        self._verbose        = verbose
        self._stop_event     = threading.Event()
        self._frame_count    = 0

    def run(self):
        print("[SLOW] Inference worker started.")
        while not self._stop_event.is_set():
            frame = self._camera.get_frame(timeout=0.5)
            if frame is None:
                continue

            self._frame_count += 1
            if self._frame_count % self._skip != 0:
                continue

            try:
                robot_state = self._rs_ref[0]

                # Module 1: two-path inference (fast CNN + async VLM)
                result   = self._engine.infer(frame, robot_state=robot_state)

                # Module 2: safety gate + FSM + hierarchical policy
                decision = self._parser.process(result, robot_state=robot_state)

                # Data collection
                self._collector.record(frame, decision, robot_state)

                # Push to fast loop
                if self._dq.full():
                    try:
                        self._dq.get_nowait()
                    except queue.Empty:
                        pass
                self._dq.put((decision, frame))

                if self._verbose:
                    print(f"[SLOW] {decision}")

            except Exception as exc:
                print(f"[SLOW][ERROR] {exc}")

        print("[SLOW] Inference worker stopped.")

    def stop(self):
        self._stop_event.set()


# ---------------------------------------------------------------------------
# Gazebo bridge utilities
# ---------------------------------------------------------------------------

def _gz_pub(topic: str, msg_type: str, payload: str):
    """
    Fire-and-forget gz topic pub via subprocess.
    Used as fallback when gz Python bindings are unavailable.
    """
    try:
        subprocess.run(
            ["gz", "topic", "-t", topic, "-m", msg_type, "-p", payload],
            timeout=0.5,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


def _urgency_to_colour(urgency: str) -> tuple:
    return {
        "low":    (0.0, 0.9, 0.1),
        "medium": (1.0, 0.6, 0.0),
        "high":   (0.9, 0.05, 0.05),
    }.get(urgency, (0.5, 0.5, 0.5))


# ---------------------------------------------------------------------------
# ROS2 Gazebo bridge node (fast loop)
# ---------------------------------------------------------------------------

_NodeBase = Node if ROS2_AVAILABLE else object


class GazeboBridgeNode(_NodeBase):
    """
    Fast loop ROS2 node (~30 Hz).

    Drains the decision queue and:
      1. Publishes /cmd_vel based on intent → velocity mapping.
      2. Publishes /cobot/* mirror topics (same as Module 3).
      3. Forwards the camera frame to /camera/image_raw.
      4. Subscribes to /odom and updates RobotState.
      5. Updates Gazebo marker overlay (gz-transport or fallback).
    """

    def __init__(
        self,
        decision_queue:  queue.Queue,
        robot_state_ref: list,
        dry_run:         bool = False,
    ):
        self._dq      = decision_queue
        self._rs_ref  = robot_state_ref
        self._dry_run = dry_run
        self._latest: Optional[ParsedDecision] = None

        if ROS2_AVAILABLE and not dry_run:
            super().__init__("gazebo_bridge_node")
            self.get_logger().info("GazeboBridgeNode starting...")

            self._pub_vel     = self.create_publisher(Twist,   TOPIC_CMD_VEL,  10)
            self._pub_intent  = self.create_publisher(String,  TOPIC_INTENT,   10)
            self._pub_action  = self.create_publisher(String,  TOPIC_ACTION,   10)
            self._pub_urgency = self.create_publisher(String,  TOPIC_URGENCY,  10)
            self._pub_latency = self.create_publisher(Float32, TOPIC_LATENCY,  10)
            self._pub_decision= self.create_publisher(String,  TOPIC_DECISION, 10)
            self._pub_fsm     = self.create_publisher(String,  TOPIC_FSM,      10)
            self._pub_cam     = self.create_publisher(RosImage,TOPIC_CAM_RAW,  2)

            self._sub_odom    = self.create_subscription(
                Odometry, TOPIC_ODOM, self._on_odom, 10
            )
            self.create_timer(1.0 / FAST_LOOP_HZ, self._fast_tick)
            self.get_logger().info("Publishers registered.")
        else:
            print("[NODE] Dry-run mode active.")

    # ------------------------------------------------------------------
    # Odom callback → update RobotState
    # ------------------------------------------------------------------

    def _on_odom(self, msg: "Odometry"):
        pos = msg.pose.pose.position
        # Convert quaternion yaw
        q   = msg.pose.pose.orientation
        yaw = _quat_to_yaw(q.x, q.y, q.z, q.w)
        import math
        state = RobotState(
            base_x  = pos.x,
            base_y  = pos.y,
            yaw     = math.degrees(yaw),
        )
        self._rs_ref[0] = state

    # ------------------------------------------------------------------
    # Fast loop tick
    # ------------------------------------------------------------------

    def _fast_tick(self):
        # Drain queue
        new_item = None
        while not self._dq.empty():
            try:
                new_item = self._dq.get_nowait()
            except queue.Empty:
                break

        if new_item is not None:
            decision, frame = new_item
            self._latest = decision
            self._publish_decision(decision)
            self._publish_cmd_vel(decision)
            self._publish_camera(frame)
            self._update_gazebo_overlay(decision)

        elif self._latest is not None and self._latest.urgency == "high":
            # Repeat emergency stop on every fast tick
            self._publish_cmd_vel(self._latest)

    # ------------------------------------------------------------------
    # Publishers
    # ------------------------------------------------------------------

    def _publish_cmd_vel(self, decision: "ParsedDecision"):
        linear, angular = INTENT_VELOCITY.get(decision.intent, (0.0, 0.0))

        twist          = Twist()
        twist.linear.x = float(linear)
        twist.angular.z = float(angular)
        self._pub_vel.publish(twist)

    def _publish_decision(self, decision: "ParsedDecision"):
        self._pub_intent.publish(String(data=decision.intent))
        self._pub_action.publish(String(data=decision.action))
        self._pub_urgency.publish(String(data=decision.urgency))
        self._pub_latency.publish(Float32(data=float(decision.latency_ms)))
        self._pub_decision.publish(String(data=json.dumps(asdict(decision))))
        self._pub_fsm.publish(String(data=decision.fsm_state))

    def _publish_camera(self, frame_bgr: np.ndarray):
        """Publish the raw webcam frame to /camera/image_raw."""
        msg            = RosImage()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "camera_link"
        msg.height     = frame_bgr.shape[0]
        msg.width      = frame_bgr.shape[1]
        msg.encoding   = "bgr8"
        msg.step       = frame_bgr.shape[1] * 3
        msg.data       = frame_bgr.tobytes()
        self._pub_cam.publish(msg)

    # ------------------------------------------------------------------
    # Gazebo marker overlay
    # ------------------------------------------------------------------

    def _update_gazebo_overlay(self, decision: "ParsedDecision"):
        """
        Push a coloured sphere marker above the robot to show urgency.
        Uses gz Python bindings if available, otherwise gz CLI subprocess.
        """
        r, g, b = _urgency_to_colour(decision.urgency)

        if GZ_PYTHON_AVAILABLE:
            # Native Gazebo marker message
            try:
                from gz.msgs.marker_pb2 import Marker
                node = gz.transport.Node()
                pub  = node.advertise("/marker", Marker)
                m    = Marker()
                m.ns    = "vla_status"
                m.id    = 1
                m.action = Marker.ADD_MODIFY
                m.type  = Marker.SPHERE
                m.pose.position.x = 0.0
                m.pose.position.y = 0.0
                m.pose.position.z = 0.7
                m.scale.x = m.scale.y = m.scale.z = 0.12
                m.material.diffuse.r = r
                m.material.diffuse.g = g
                m.material.diffuse.b = b
                m.material.diffuse.a = 1.0
                pub.publish(m)
            except Exception:
                pass
        else:
            # Fallback: gz CLI
            payload = (
                f"action: ADD_MODIFY type: SPHERE "
                f"pose {{ position {{ z: 0.7 }} }} "
                f"scale {{ x: 0.12 y: 0.12 z: 0.12 }} "
                f"material {{ diffuse {{ r: {r:.2f} g: {g:.2f} b: {b:.2f} a: 1.0 }} }}"
            )
            _gz_pub("/marker", "gz.msgs.Marker", payload)

    def destroy_node(self):
        if ROS2_AVAILABLE:
            super().destroy_node()


# ---------------------------------------------------------------------------
# Dry-run loop (no ROS2 / Gazebo required)
# ---------------------------------------------------------------------------

def _dry_run_loop(
    engine:   "IntentionEngine",
    parser:   "DecisionParser",
    camera:   CameraThread,
    collector: DataCollector,
):
    """
    Exercises the full two-path inference pipeline and prints results.
    Shows a live OpenCV window with intent overlay if cv2 is available.
    """
    print("[DRY] Dry-run loop started. Press Q in the cv2 window or Ctrl+C.")

    robot_state_ref: list = [None]
    dq: queue.Queue       = queue.Queue(maxsize=2)

    worker = InferenceWorker(
        engine         = engine,
        parser         = parser,
        camera         = camera,
        decision_queue = dq,
        collector      = collector,
        robot_state_ref= robot_state_ref,
        verbose        = True,
    )
    worker.start()

    try:
        while True:
            item = None
            while not dq.empty():
                try:
                    item = dq.get_nowait()
                except queue.Empty:
                    break

            if item is not None:
                decision, frame = item

                if CV2_AVAILABLE:
                    disp = frame.copy()
                    r, g, b = _urgency_to_colour(decision.urgency)
                    colour = (int(b*255), int(g*255), int(r*255))   # BGR
                    lines = [
                        f"Intent:  {decision.intent}",
                        f"Action:  {decision.action}",
                        f"FSM:     {decision.fsm_state}",
                        f"Urgency: {decision.urgency.upper()}",
                        f"Latency: {decision.latency_ms:.0f}ms [{decision.path_used}]",
                        f"Conf:    {decision.confidence}",
                    ]
                    for j, line in enumerate(lines):
                        cv2.putText(disp, line, (10, 24 + j*22),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
                    cv2.imshow("Edge VLA — Gazebo Demo (dry-run)", disp)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

            time.sleep(1.0 / FAST_LOOP_HZ)

    except KeyboardInterrupt:
        print("\n[DRY] Stopped.")
    finally:
        worker.stop()
        if CV2_AVAILABLE:
            cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Quaternion → yaw utility
# ---------------------------------------------------------------------------

def _quat_to_yaw(x: float, y: float, z: float, w: float) -> float:
    import math
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Edge VLA — Gazebo Harmonic Demo + Training Data Collector"
    )
    ap.add_argument("--model_path",   type=str,  default=DEFAULT_MODEL,
                    help="Path to SmolVLM HuggingFace snapshot")
    ap.add_argument("--fast_weights", type=str,  default=None,
                    help="Path to fine-tuned FastIntentClassifier weights (.pt)")
    ap.add_argument("--camera",       type=int,  default=CAMERA_INDEX,
                    help="Webcam device index (default 0)")
    ap.add_argument("--data_dir",     type=str,  default=DATA_DIR_DEFAULT,
                    help="Directory for world file and training data")
    ap.add_argument("--generate_world", action="store_true",
                    help="Write the Gazebo SDF world file and exit")
    ap.add_argument("--dry_run",      action="store_true",
                    help="Run without ROS2/Gazebo (cv2 window + console output)")
    ap.add_argument("--collect",      action="store_true",
                    help="Save frames + records for training data collection")
    ap.add_argument("--label",        type=str,  default=None,
                    help="Path to a .jsonl dataset file to label offline")
    ap.add_argument("--device",       type=str,  default=None,
                    help="Force inference device: cpu | cuda")
    ap.add_argument("--verbose",      action="store_true",
                    help="Print every inference result")
    args = ap.parse_args()

    # ── Offline labelling ────────────────────────────────────────────
    if args.label:
        run_labeller(args.label)
        return

    # ── World generation ─────────────────────────────────────────────
    if args.generate_world:
        world = generate_world(args.data_dir)
        print(f"\nLaunch Gazebo:\n  gz sim {world}\n")
        return

    # ── Guard: modules required for inference ────────────────────────
    if not ENGINE_AVAILABLE or not PARSER_AVAILABLE:
        print("[ERROR] inference_engine.py and decision_parser.py must be available.")
        sys.exit(1)

    print("=" * 60)
    print("  Edge VLA — Gazebo Harmonic Demo  v1")
    print("  Webcam → two-path CNN+VLM → Gazebo robot control")
    print("=" * 60)

    # ── Load models ──────────────────────────────────────────────────
    print("[INIT] Loading IntentionEngine...")
    engine = IntentionEngine(
        model_path   = args.model_path,
        device       = args.device,
        fast_weights = args.fast_weights,
        warmup       = True,
        verbose      = True,
    )
    parser    = DecisionParser(verbose=args.verbose)
    collector = DataCollector(data_dir=args.data_dir, enabled=args.collect)

    # ── Start camera ─────────────────────────────────────────────────
    camera = CameraThread(camera_index=args.camera)
    camera.start()

    # ── Dry-run path ─────────────────────────────────────────────────
    if args.dry_run or not ROS2_AVAILABLE:
        _dry_run_loop(engine, parser, camera, collector)
        camera.stop()
        collector.close()
        return

    # ── ROS2 + Gazebo path ───────────────────────────────────────────
    rclpy.init(args=sys.argv)

    robot_state_ref: list = [None]
    dq: queue.Queue       = queue.Queue(maxsize=2)

    # Slow loop
    worker = InferenceWorker(
        engine          = engine,
        parser          = parser,
        camera          = camera,
        decision_queue  = dq,
        collector       = collector,
        robot_state_ref = robot_state_ref,
        verbose         = args.verbose,
    )
    worker.start()

    # Fast loop (ROS2 node)
    node = GazeboBridgeNode(
        decision_queue  = dq,
        robot_state_ref = robot_state_ref,
        dry_run         = False,
    )

    executor = MultiThreadedExecutor()
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        print("\n[MAIN] Shutting down...")
    finally:
        worker.stop()
        camera.stop()
        collector.close()
        node.destroy_node()
        rclpy.shutdown()
        print("[MAIN] Done.")


if __name__ == "__main__":
    main()