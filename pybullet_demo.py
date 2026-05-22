"""
=============================================================
MODULE 4 — pybullet_demo.py
Edge VLA: PyBullet Simulation — Baymax-style Cobot Demo  v2
=============================================================

OVERVIEW
--------
Renders a real-time 3D simulation of a Baymax-inspired mobile cobot
reacting to human intention classifications from the pipeline. v2 adds:

  • Object-awareness overlay (Suggestion 4) — YOLOv8-nano detects objects
    in the webcam feed. Detected objects are represented as coloured cubes
    in the PyBullet scene. The decision system can trigger grasp/handover
    actions when a target object is detected near the human.

  • Spatial / distance awareness (Suggestion 5) — robot-to-human distance
    is computed each step and displayed. The robot adapts its motion target
    based on distance (mirrors the hierarchical policy in Module 2).

  • FSM state display (Suggestion 6) — the current FSM state is shown in
    the PyBullet overlay alongside intent and action.

  • Proprioception display (Suggestion 2) — the robot's base position and
    simulated arm extension are reflected in the overlay and fed back into
    a RobotState that is published to the inference engine.

  • Dual-loop architecture (Suggestion 8) — inference thread at ~10 Hz,
    sim render loop at ~60 Hz, identical to the production node structure.

OBJECT DETECTION PIPELINE (Suggestion 4)
-----------------------------------------
    Camera frame
        ├── SmolVLM   → human intent         (slow loop, ~10 Hz)
        └── YOLOv8n   → object bounding boxes (slow loop, ~10 Hz)

    Fusion (inside _inference_worker):
        if intent == "Request_Help" or "Offer_Collaboration":
            if target_object detected:
                action ← "Execute Handover Grasp"
                object_pos ← projected world position of bounding box centre

    The YOLOv8 detector is optional — if ultralytics is not installed or
    --no_yolo is passed, the pipeline runs without object detection.

SPATIAL REASONING (Suggestion 5)
----------------------------------
    robot_to_human_dist = ‖robot_pos − human_pos‖   (2D Euclidean)
    displayed on overlay; thresholds match Module 2 HUMAN_FAR_THRESHOLD_M.

MOTION TARGETS (extended)
--------------------------
    Hold Position          →  (0.0,  0.0)
    Approach for Handover  →  (0.0,  2.5)
    Navigate to Human      →  (0.0,  2.5)   ← new hierarchical action
    Extend Arm for Handover→  (0.0,  2.0)   ← new hierarchical action
    Execute Handover Grasp →  (0.0,  2.2)   ← new object-aware action
    Assist with Task       →  (0.0,  2.0)
    Alert Human            →  (0.0,  1.5)
    Emergency Stop         →  (0.0,  0.0)
    Yield Workspace        →  (0.0, -1.5)
    Resume Autonomous      →  (0.0,  0.8)

OPERATING MODES
---------------
A) INTEGRATED (default)
       python pybullet_demo.py --model_path "/home/tidas/edge_vla_ws/smolvlm_model"

B) ROS2 SUBSCRIBER (--ros2)
       python pybullet_demo.py --ros2

C) NO YOLO (--no_yolo)
       python pybullet_demo.py --model_path "..." --no_yolo

DEPENDENCIES
------------
    pip install pybullet opencv-python torch transformers pillow
    pip install ultralytics   ← for object detection (Suggestion 4)
    inference_engine.py and decision_parser.py on PYTHONPATH
=============================================================
"""

import sys
import time
import json
import queue
import threading
import argparse
import math
import numpy as np

try:
    import pybullet as p
    import pybullet_data
    PB_AVAILABLE = True
except ImportError:
    PB_AVAILABLE = False
    print("[SIM][ERROR] pybullet not found. Run: pip install pybullet")
    sys.exit(1)

try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False

try:
    from edge_vla.inference_engine import IntentionEngine, RobotState
    from edge_vla.decision_parser import DecisionParser, ParsedDecision
    PIPELINE_AVAILABLE = True
except ImportError:
    PIPELINE_AVAILABLE = False
    print("[SIM][WARN] inference_engine/decision_parser not found.")

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# Optional: YOLOv8 for object detection (Suggestion 4)
try:
    from ultralytics import YOLO as _YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[SIM][INFO] ultralytics not installed — object detection disabled.")
    print("            Install with: pip install ultralytics")

from typing import Optional, List, Dict, Tuple


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MOTION_TARGETS = {
    "Hold Position":           ( 0.0,  0.0),
    "Approach for Handover":   ( 0.0,  2.5),
    "Navigate to Human":       ( 0.0,  2.5),       # hierarchical policy
    "Extend Arm for Handover": ( 0.0,  2.0),        # hierarchical policy
    "Execute Handover Grasp":  ( 0.0,  2.2),        # object-aware
    "Assist with Task":        ( 0.0,  2.0),
    "Alert Human":             ( 0.0,  1.5),
    "Emergency Stop":          ( 0.0,  0.0),
    "Yield Workspace":         ( 0.0, -1.5),
    "Resume Autonomous":       ( 0.0,  0.8),
}

URGENCY_COLOUR = {
    "low":    (0.0, 0.9, 0.1),
    "medium": (1.0, 0.6, 0.0),
    "high":   (0.9, 0.05, 0.05),
}

FSM_COLOUR = {
    "Neutral":    (0.6, 0.6, 0.6),
    "Approaching":(0.2, 0.6, 1.0),
    "Handover":   (0.2, 0.9, 0.3),
    "Assisting":  (0.2, 0.9, 0.3),
    "Yielding":   (1.0, 0.8, 0.1),
    "Emergency":  (0.9, 0.05, 0.05),
}

ROBOT_SPEED      = 1.2
HUMAN_POS        = np.array([0.0, 3.5])   # fixed human world position
PRINT_INTERVAL   = 0.5

# YOLO classes to treat as handover objects
TARGET_OBJECT_CLASSES = {
    "bottle", "cup", "book", "cell phone", "remote",
    "scissors", "toothbrush", "fork", "knife", "spoon",
}


# ---------------------------------------------------------------------------
# YOLOv8 object detector wrapper (Suggestion 4)
# ---------------------------------------------------------------------------

class ObjectDetector:
    """
    Thin wrapper around YOLOv8-nano for lightweight object detection.
    Falls back to no-op if ultralytics is not installed.
    """

    def __init__(self, model_name: str = "yolov8n.pt", enabled: bool = True):
        self.enabled = enabled and YOLO_AVAILABLE
        self._model  = None

        if self.enabled:
            try:
                self._model = _YOLO(model_name)
                print(f"[YOLO] Loaded {model_name}")
            except Exception as exc:
                print(f"[YOLO] Could not load model: {exc}")
                self.enabled = False

    def detect(self, frame_bgr: np.ndarray) -> List[Dict]:
        """
        Returns list of dicts: {label, confidence, bbox: (x1,y1,x2,y2)}.
        bbox is in pixel coordinates.
        """
        if not self.enabled or self._model is None:
            return []
        try:
            results = self._model(frame_bgr, verbose=False)
            detections = []
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    label  = self._model.names[cls_id]
                    conf   = float(box.conf[0])
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
                    detections.append({
                        "label":      label,
                        "confidence": conf,
                        "bbox":       (x1, y1, x2, y2),
                    })
            return detections
        except Exception as exc:
            print(f"[YOLO][ERROR] {exc}")
            return []

    def target_objects(self, detections: List[Dict]) -> List[Dict]:
        """Filter detections to only handover-relevant target objects."""
        return [d for d in detections if d["label"] in TARGET_OBJECT_CLASSES]

    @staticmethod
    def bbox_centre(bbox: Tuple) -> Tuple[float, float]:
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


# ---------------------------------------------------------------------------
# PyBullet scene
# ---------------------------------------------------------------------------

class BaymaxScene:

    def __init__(self):
        self._physics_client = p.connect(p.GUI)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.resetDebugVisualizerCamera(
            cameraDistance=6,
            cameraYaw=30,
            cameraPitch=-25,
            cameraTargetPosition=[0, 1, 0],
        )
        p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)

        self._build_scene()
        self._build_robot()
        self._build_human()
        self._build_ui()

        self._robot_pos    = np.array([0.0, 0.0])
        self._goal_pos     = np.array([0.0, 0.0])
        self._urgency      = "low"
        self._fsm_state    = "Neutral"
        self._last_print   = 0.0

        # Object cubes in scene (Suggestion 4)
        self._object_bodies: Dict[str, int] = {}

    def _build_scene(self):
        p.loadURDF("plane.urdf")

        grid_colour = [0.75, 0.75, 0.78, 1.0]
        line_h = 0.005
        for i in range(-4, 5):
            vis = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[4.0, 0.01, line_h],
                rgbaColor=grid_colour,
            )
            p.createMultiBody(0, -1, vis, [0, i, line_h])
            vis2 = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[0.01, 4.0, line_h],
                rgbaColor=grid_colour,
            )
            p.createMultiBody(0, -1, vis2, [i, 0, line_h])

        wall_colour = [0.82, 0.87, 0.93, 1.0]
        for (pos, ext) in [
            ([-4.5, 0, 1.0], [0.1, 4.5, 1.0]),
            ([ 4.5, 0, 1.0], [0.1, 4.5, 1.0]),
            ([0, -4.5, 1.0], [4.5, 0.1, 1.0]),
        ]:
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=ext, rgbaColor=wall_colour)
            p.createMultiBody(0, -1, vis, pos)

    def _build_robot(self):
        robot_x, robot_y = 0.0, 0.0
        robot_z_base     = 0.12

        base_vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=0.32,
            length=0.12,
            rgbaColor=[0.3, 0.3, 0.35, 1.0],
        )
        self._robot_base = p.createMultiBody(0, -1, base_vis, [robot_x, robot_y, robot_z_base])

        torso_vis = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.45,
            rgbaColor=[0.97, 0.97, 0.97, 1.0],
        )
        self._robot_torso = p.createMultiBody(0, -1, torso_vis, [robot_x, robot_y, 0.68])

        head_vis = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.28,
            rgbaColor=[0.97, 0.97, 0.97, 1.0],
        )
        self._robot_head = p.createMultiBody(0, -1, head_vis, [robot_x, robot_y, 1.25])

        eye_vis = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.06,
            rgbaColor=[0.05, 0.05, 0.05, 1.0],
        )
        self._robot_eye_l = p.createMultiBody(0, -1, eye_vis, [robot_x - 0.12, robot_y + 0.22, 1.30])
        self._robot_eye_r = p.createMultiBody(0, -1, eye_vis, [robot_x + 0.12, robot_y + 0.22, 1.30])

        # Arm sphere (Suggestion 2 — visual proprioception)
        arm_vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=0.06,
            length=0.6,
            rgbaColor=[0.85, 0.85, 0.85, 1.0],
        )
        self._robot_arm = p.createMultiBody(0, -1, arm_vis, [robot_x + 0.5, robot_y, 0.68])

        light_vis = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.09,
            rgbaColor=[0.0, 0.9, 0.1, 1.0],
        )
        self._robot_light = p.createMultiBody(0, -1, light_vis, [robot_x, robot_y + 0.42, 0.72])

        self._robot_parts = [
            (self._robot_base,  [0.0,  0.0,  robot_z_base]),
            (self._robot_torso, [0.0,  0.0,  0.68]),
            (self._robot_head,  [0.0,  0.0,  1.25]),
            (self._robot_eye_l, [-0.12, 0.0, 1.30]),
            (self._robot_eye_r, [ 0.12, 0.0, 1.30]),
            (self._robot_light, [0.0,  0.42, 0.72]),
        ]

        # Arm tracked separately so we can extend it dynamically
        self._arm_extension = 0.0  # 0=retracted, 1=extended

    def _build_human(self):
        human_x, human_y = float(HUMAN_POS[0]), float(HUMAN_POS[1])

        body_vis = p.createVisualShape(
            p.GEOM_CAPSULE,
            radius=0.22,
            length=0.9,
            rgbaColor=[0.40, 0.55, 0.80, 1.0],
        )
        self._human_body = p.createMultiBody(0, -1, body_vis, [human_x, human_y, 0.8])

        head_vis = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.18,
            rgbaColor=[0.92, 0.78, 0.65, 1.0],
        )
        self._human_head = p.createMultiBody(0, -1, head_vis, [human_x, human_y, 1.55])

    def _build_ui(self):
        self._intent_text_id = p.addUserDebugText(
            "Initialising...",
            textPosition=[0, -3.5, 0.7],
            textColorRGB=[0.1, 0.1, 0.1],
            textSize=1.4,
        )
        self._action_text_id = p.addUserDebugText(
            "",
            textPosition=[0, -3.5, 0.4],
            textColorRGB=[0.3, 0.3, 0.7],
            textSize=1.1,
        )
        self._fsm_text_id = p.addUserDebugText(
            "",
            textPosition=[0, -3.5, 0.1],
            textColorRGB=[0.5, 0.5, 0.5],
            textSize=1.0,
        )
        self._latency_text_id = p.addUserDebugText(
            "",
            textPosition=[0, -3.5, -0.2],
            textColorRGB=[0.4, 0.4, 0.4],
            textSize=0.9,
        )
        self._dist_text_id = p.addUserDebugText(
            "",
            textPosition=[0, -3.5, -0.5],
            textColorRGB=[0.4, 0.6, 0.4],
            textSize=0.9,
        )
        self._object_text_id = p.addUserDebugText(
            "",
            textPosition=[0, -3.5, -0.8],
            textColorRGB=[0.8, 0.6, 0.1],
            textSize=0.9,
        )

    # ------------------------------------------------------------------
    # Object cubes (Suggestion 4)
    # ------------------------------------------------------------------

    def update_objects(self, detections: List[Dict]):
        """
        Represent each detected target object as a small coloured cube near
        the human. In a real system, (x,y,z) would come from depth data;
        here we place them in a fan around the human.
        """
        # Remove all existing object bodies
        for bid in self._object_bodies.values():
            try:
                p.removeBody(bid)
            except Exception:
                pass
        self._object_bodies.clear()

        for idx, det in enumerate(detections[:5]):   # cap at 5
            angle  = (idx / max(len(detections), 1)) * math.pi - math.pi / 2
            ox     = float(HUMAN_POS[0]) + 0.6 * math.cos(angle)
            oy     = float(HUMAN_POS[1]) + 0.6 * math.sin(angle)
            oz     = 0.5
            col    = [0.9, 0.6, 0.1, 0.9]
            vis    = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[0.1, 0.1, 0.1],
                rgbaColor=col,
            )
            bid = p.createMultiBody(0, -1, vis, [ox, oy, oz])
            self._object_bodies[det["label"]] = bid

        # Update object overlay text
        if detections:
            labels = ", ".join(d["label"] for d in detections[:5])
            obj_text = f"Objects: {labels}"
        else:
            obj_text = ""
        p.addUserDebugText(
            obj_text,
            textPosition=[0, -3.5, -0.8],
            textColorRGB=[0.8, 0.6, 0.1],
            textSize=0.9,
            replaceItemUniqueId=self._object_text_id,
        )

    # ------------------------------------------------------------------
    # Decision update
    # ------------------------------------------------------------------

    def set_decision(self, decision: "ParsedDecision", detections: Optional[List[Dict]] = None):
        action   = decision.action
        urgency  = decision.urgency
        fsm      = getattr(decision, "fsm_state", "Neutral")

        goal_xy         = MOTION_TARGETS.get(action, (0.0, 0.0))
        self._goal_pos  = np.array(goal_xy)
        self._urgency   = urgency
        self._fsm_state = fsm

        intent_label  = decision.intent.replace("_", " ")
        action_label  = f"→  {action}"
        fsm_label     = f"FSM: {fsm}"
        latency_label = f"{decision.latency_ms:.0f} ms  |  {urgency.upper()}"
        if decision.safety_override:
            latency_label += "  ⚠ SAFETY OVERRIDE"
        elif decision.smoothed:
            latency_label += "  (smoothed)"

        urgency_col = URGENCY_COLOUR.get(urgency, (0.5, 0.5, 0.5))
        fsm_col     = FSM_COLOUR.get(fsm, (0.5, 0.5, 0.5))

        p.addUserDebugText(
            intent_label,
            textPosition=[0, -3.5, 0.7],
            textColorRGB=list(urgency_col),
            textSize=1.4,
            replaceItemUniqueId=self._intent_text_id,
        )
        p.addUserDebugText(
            action_label,
            textPosition=[0, -3.5, 0.4],
            textColorRGB=[0.3, 0.3, 0.7],
            textSize=1.1,
            replaceItemUniqueId=self._action_text_id,
        )
        p.addUserDebugText(
            fsm_label,
            textPosition=[0, -3.5, 0.1],
            textColorRGB=list(fsm_col),
            textSize=1.0,
            replaceItemUniqueId=self._fsm_text_id,
        )
        p.addUserDebugText(
            latency_label,
            textPosition=[0, -3.5, -0.2],
            textColorRGB=list(urgency_col),
            textSize=0.9,
            replaceItemUniqueId=self._latency_text_id,
        )

        if detections is not None:
            self.update_objects(detections)

    # ------------------------------------------------------------------
    # Step (Suggestion 5 — distance display; Suggestion 2 — arm ext.)
    # ------------------------------------------------------------------

    def step(self, dt: float) -> RobotState:
        """
        Advance robot physics, update visuals.
        Returns the current RobotState for feeding back to the inference engine.
        """
        # Robot motion
        diff  = self._goal_pos - self._robot_pos
        dist  = np.linalg.norm(diff)
        if dist > 0.02:
            step_size = min(ROBOT_SPEED * dt, dist)
            self._robot_pos += (diff / dist) * step_size

        rx, ry = float(self._robot_pos[0]), float(self._robot_pos[1])

        # Arm extension proportional to proximity to goal (Suggestion 2)
        dist_to_goal = np.linalg.norm(self._goal_pos - self._robot_pos)
        dist_to_human = float(np.linalg.norm(self._robot_pos - HUMAN_POS))
        arm_ext = max(0.0, min(1.0, 1.0 - (dist_to_human - 0.5)))

        # Update all robot body parts
        for body_id, offset in self._robot_parts:
            ox, oy, oz = offset
            p.resetBasePositionAndOrientation(
                body_id,
                [rx + ox, ry + oy, oz],
                [0, 0, 0, 1],
            )

        # Arm extends toward human (visual)
        arm_reach = 0.3 + arm_ext * 0.7
        p.resetBasePositionAndOrientation(
            self._robot_arm,
            [rx + arm_reach, ry, 0.68],
            [0, 0, 0, 1],
        )

        # Status light colour
        colour = URGENCY_COLOUR.get(self._urgency, (0.5, 0.5, 0.5))
        p.changeVisualShape(self._robot_light, -1, rgbaColor=[*colour, 1.0])

        # Distance display (Suggestion 5)
        dist_text = f"Robot↔Human: {dist_to_human:.2f} m"
        if dist_to_human > 1.5:
            dist_text += "  (far — navigating)"
        else:
            dist_text += "  (in range)"
        p.addUserDebugText(
            dist_text,
            textPosition=[0, -3.5, -0.5],
            textColorRGB=[0.4, 0.7, 0.4],
            textSize=0.9,
            replaceItemUniqueId=self._dist_text_id,
        )

        p.stepSimulation()

        # Build and return RobotState for proprioception feedback (Suggestion 2)
        yaw = math.degrees(math.atan2(ry, rx)) if (rx != 0 or ry != 0) else 0.0
        return RobotState(
            base_x  = rx,
            base_y  = ry,
            yaw     = yaw,
            joint1  = arm_ext * 0.8,
            joint2  = arm_ext * 0.5,
            joint3  = arm_ext * 0.2,
            gripper = 1.0 if self._fsm_state in ("Handover", "Assisting") else 0.0,
        )

    def is_open(self) -> bool:
        try:
            p.getConnectionInfo(self._physics_client)
            return True
        except Exception:
            return False

    def close(self):
        try:
            p.disconnect(self._physics_client)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Integrated demo
# ---------------------------------------------------------------------------

class IntegratedDemo:

    def __init__(
        self,
        model_path: str,
        camera_index: int = 0,
        use_yolo: bool = True,
    ):
        if not PIPELINE_AVAILABLE:
            raise RuntimeError("inference_engine.py and decision_parser.py are required.")

        print("[DEMO] Loading inference engine...")
        self._engine   = IntentionEngine(model_path=model_path, warmup=True)
        self._parser   = DecisionParser(verbose=False)
        self._scene    = BaymaxScene()
        self._detector = ObjectDetector(enabled=use_yolo)

        self._camera_index    = camera_index
        self._decision_queue: queue.Queue = queue.Queue(maxsize=2)
        self._robot_state_ref: list       = [None]    # shared with inference worker
        self._stop = threading.Event()

    def _inference_worker(self):
        if not CV2_AVAILABLE:
            print("[DEMO] opencv not available — inference worker idle.")
            return

        cap = cv2.VideoCapture(self._camera_index)
        if not cap.isOpened():
            print(f"[DEMO] Could not open camera {self._camera_index}.")
            return

        frame_count = 0
        SKIP = 3

        while not self._stop.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            frame_count += 1
            if frame_count % SKIP != 0:
                continue

            try:
                robot_state = self._robot_state_ref[0]

                # Slow loop: VLM + YOLO run together (Suggestion 4)
                result     = self._engine.infer(frame, robot_state=robot_state)
                detections = self._detector.detect(frame)
                targets    = self._detector.target_objects(detections)

                # Object-aware action override (Suggestion 4)
                if targets and result.intent in ("Request_Help", "Offer_Collaboration"):
                    result.action = "Execute Handover Grasp"

                decision = self._parser.process(result, robot_state=robot_state)

                payload = (decision, targets)
                if self._decision_queue.full():
                    try:
                        self._decision_queue.get_nowait()
                    except queue.Empty:
                        pass
                self._decision_queue.put(payload)

            except Exception as exc:
                print(f"[DEMO][ERROR] Inference: {exc}")

        cap.release()

    def run(self):
        t_worker = threading.Thread(target=self._inference_worker, daemon=True)
        t_worker.start()

        print("[DEMO] PyBullet window open. Close the window or Ctrl+C to quit.")

        last_t     = time.perf_counter()
        last_print = 0.0

        try:
            while self._scene.is_open():
                now = time.perf_counter()
                dt  = now - last_t
                last_t = now

                # Drain decision queue
                payload = None
                while not self._decision_queue.empty():
                    try:
                        payload = self._decision_queue.get_nowait()
                    except queue.Empty:
                        break

                if payload is not None:
                    decision, targets = payload
                    self._scene.set_decision(decision, detections=targets)
                    if now - last_print > PRINT_INTERVAL:
                        print(decision)
                        if targets:
                            print(f"  Objects: {[t['label'] for t in targets]}")
                        last_print = now

                # Step sim, receive updated robot state (proprioception)
                robot_state = self._scene.step(dt)
                self._robot_state_ref[0] = robot_state   # feed back to inference

                time.sleep(1.0 / 60.0)

        except KeyboardInterrupt:
            print("\n[DEMO] Interrupted.")
        finally:
            self._stop.set()
            self._scene.close()
            print("[DEMO] Simulation closed.")


# ---------------------------------------------------------------------------
# ROS2 subscriber mode
# ---------------------------------------------------------------------------

class Ros2SimSubscriber(Node if ROS2_AVAILABLE else object):

    def __init__(self, scene: BaymaxScene):
        super().__init__("cobot_sim_subscriber")
        self._scene = scene
        self._sub   = self.create_subscription(
            String, "/cobot/decision", self._on_decision, 10
        )
        self.get_logger().info("Subscribed to /cobot/decision")

    def _on_decision(self, msg: "String"):
        try:
            data = json.loads(msg.data)
            class _D:
                pass
            d = _D()
            d.__dict__.update(data)
            self._scene.set_decision(d)
        except Exception as exc:
            self.get_logger().error(f"Failed to parse decision: {exc}")


def run_ros2_mode():
    if not ROS2_AVAILABLE:
        print("[SIM][ERROR] rclpy not available — cannot run ROS2 subscriber mode.")
        sys.exit(1)

    rclpy.init()
    scene = BaymaxScene()
    node  = Ros2SimSubscriber(scene)

    last_t = time.perf_counter()
    try:
        while scene.is_open():
            rclpy.spin_once(node, timeout_sec=0.001)
            now = time.perf_counter()
            scene.step(now - last_t)
            last_t = now
            time.sleep(1.0 / 60.0)
    except KeyboardInterrupt:
        print("\n[SIM] Interrupted.")
    finally:
        scene.close()
        node.destroy_node()
        rclpy.shutdown()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Edge VLA PyBullet Demo v2")
    ap.add_argument(
        "--model_path",
        type=str,
        default="/home/tidas/edge_vla_ws/smolvlm_model",
    )
    ap.add_argument("--camera", type=int, default=0,  help="Webcam device index")
    ap.add_argument("--ros2",   action="store_true",  help="Subscribe to /cobot/decision")
    ap.add_argument(
        "--no_yolo",
        action="store_true",
        help="Disable YOLOv8 object detection (runs VLM-only pipeline)",
    )
    args = ap.parse_args()

    if args.ros2:
        run_ros2_mode()
    else:
        demo = IntegratedDemo(
            model_path   = args.model_path,
            camera_index = args.camera,
            use_yolo     = not args.no_yolo,
        )
        demo.run()


if __name__ == "__main__":
    main()