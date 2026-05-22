"""
=============================================================
MODULE 3 — ros2_publisher_node.py
Edge VLA: ROS2 Jazzy Publisher Node  v2
=============================================================

OVERVIEW
--------
ROS2 Jazzy node that forms the real-time bridge between the camera,
the inference pipeline, and the rest of the robot stack.

ARCHITECTURE (v2 — Suggestion 8: dual fast/slow loop)
------------------------------------------------------
The node separates real-time control from inference:

    ┌─────────────────────────────────────────────────────┐
    │  CameraThread (daemon)                              │
    │  OpenCV capture → frame_queue (maxsize=2)           │
    └────────────────────────┬────────────────────────────┘
                             │ frames
    ┌────────────────────────▼────────────────────────────┐
    │  SLOW LOOP  — VLM inference + decision  (~10 Hz)    │
    │  Thread 2: _inference_worker()                      │
    │  engine.infer() → parser.process() → decision_queue │
    └────────────────────────┬────────────────────────────┘
                             │ decisions
    ┌────────────────────────▼────────────────────────────┐
    │  FAST LOOP  — ROS2 timer  (~30 Hz)                  │
    │  Thread 1 (ROS2 executor)                           │
    │  _fast_timer_callback(): drain decision_queue,      │
    │  publish to all topics, handle safety stops         │
    └─────────────────────────────────────────────────────┘

Why two loops?
    VLM inference is slow (50–300ms) and blocks the control thread.
    Safety stops, wheel control, and arm servos need <20ms latency.
    By running inference in a separate thread and sharing only a queue,
    we guarantee the ROS2 publish loop is never stalled by model latency.

ROS2 TOPICS PUBLISHED
----------------------
    /cobot/intent         std_msgs/String     validated intent label
    /cobot/action         std_msgs/String     cobot action string
    /cobot/urgency        std_msgs/String     "low" | "medium" | "high"
    /cobot/latency        std_msgs/Float32    inference latency in ms
    /cobot/decision       std_msgs/String     full ParsedDecision as JSON
    /cobot/robot_state    std_msgs/String     RobotState as JSON (Suggestion 2)
    /cobot/fsm_state      std_msgs/String     current FSM state (Suggestion 6)

ROS2 TOPICS SUBSCRIBED
-----------------------
    /cobot/robot_state_input  std_msgs/String   RobotState JSON from hardware

DRY-RUN MODE
------------
When rclpy is not available or --dry_run is passed, the node runs
_run_dry_loop() which exercises the full dual-loop pipeline without
any ROS2 calls.

RUN
---
    source /opt/ros/jazzy/setup.bash
    python ros2_publisher_node.py --model_path "/home/tidas/edge_vla_ws/smolvlm_model"

    Dry-run:
    python ros2_publisher_node.py --dry_run

TOPIC ECHO
----------
    ros2 topic echo /cobot/intent
    ros2 topic echo /cobot/decision
    ros2 topic echo /cobot/fsm_state

DEPENDENCIES
------------
    ROS2 Jazzy (sourced), rclpy, std_msgs
    pip install opencv-python transformers accelerate pillow torch
    inference_engine.py and decision_parser.py on PYTHONPATH
=============================================================
"""

import sys
import json
import time
import argparse
import threading
import queue
from pathlib import Path
from dataclasses import asdict

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import MultiThreadedExecutor
    from std_msgs.msg import String, Float32
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False
    print(
        "[NODE][WARN] rclpy not found — ROS2 features disabled.\n"
        "             Run in a sourced ROS2 Jazzy environment.\n"
        "             The node will still run in DRY-RUN mode (prints only)."
    )

try:
    from edge_vla.inference_engine import IntentionEngine, RobotState
except ImportError:
    raise ImportError(
        "inference_engine.py must be on PYTHONPATH. Cannot start publisher node."
    )

try:
    from edge_vla.decision_parser import DecisionParser, ParsedDecision
except ImportError:
    raise ImportError(
        "decision_parser.py must be on PYTHONPATH."
    )

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    print("[NODE][WARN] opencv-python not found — camera capture will fail.")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FAST_LOOP_HZ            = 30        # ROS2 publish / safety check loop
SLOW_LOOP_SKIP_FRAMES   = 3         # run VLM every Nth camera frame
CAMERA_INDEX            = 0
QOS_DEPTH               = 10

TOPIC_INTENT        = "/cobot/intent"
TOPIC_ACTION        = "/cobot/action"
TOPIC_URGENCY       = "/cobot/urgency"
TOPIC_LATENCY       = "/cobot/latency"
TOPIC_DECISION      = "/cobot/decision"
TOPIC_ROBOT_STATE   = "/cobot/robot_state"
TOPIC_FSM_STATE     = "/cobot/fsm_state"
TOPIC_STATE_INPUT   = "/cobot/robot_state_input"


# ---------------------------------------------------------------------------
# Camera thread (unchanged from v1)
# ---------------------------------------------------------------------------

class CameraThread(threading.Thread):

    def __init__(self, camera_index: int = 0, maxsize: int = 2):
        super().__init__(daemon=True, name="CameraThread")
        self.camera_index = camera_index
        self.frame_queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self._stop_event  = threading.Event()
        self._cap         = None

    def run(self):
        if not CV2_AVAILABLE:
            print("[CAMERA] opencv not available — camera thread idle.")
            return

        self._cap = cv2.VideoCapture(self.camera_index)
        if not self._cap.isOpened():
            print(f"[CAMERA] Could not open camera {self.camera_index}.")
            return

        print(f"[CAMERA] Opened camera {self.camera_index}")

        while not self._stop_event.is_set():
            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self.frame_queue.put(frame)

        self._cap.release()
        print("[CAMERA] Camera released.")

    def stop(self):
        self._stop_event.set()

    def get_frame(self, timeout: float = 0.1):
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None


# ---------------------------------------------------------------------------
# Inference worker (SLOW LOOP)
# ---------------------------------------------------------------------------

class InferenceWorker(threading.Thread):
    """
    Suggestion 8 — slow loop.

    Runs VLM inference at ~10 Hz in a dedicated thread.
    Publishes ParsedDecision objects to decision_queue.
    Reads the latest RobotState from robot_state_ref (set by ROS2 subscriber).
    """

    def __init__(
        self,
        engine: "IntentionEngine",
        parser: "DecisionParser",
        camera: CameraThread,
        decision_queue: queue.Queue,
        robot_state_ref: list,          # mutable single-element list for thread-safe read
        skip_frames: int = SLOW_LOOP_SKIP_FRAMES,
        verbose: bool = True,
    ):
        super().__init__(daemon=True, name="InferenceWorker")
        self._engine          = engine
        self._parser          = parser
        self._camera          = camera
        self._decision_queue  = decision_queue
        self._robot_state_ref = robot_state_ref
        self._skip_frames     = skip_frames
        self._verbose         = verbose
        self._stop_event      = threading.Event()
        self._frame_count     = 0

    def run(self):
        print("[SLOW_LOOP] Inference worker started.")
        while not self._stop_event.is_set():
            frame = self._camera.get_frame(timeout=0.5)
            if frame is None:
                continue

            self._frame_count += 1
            if self._frame_count % self._skip_frames != 0:
                continue

            try:
                robot_state = self._robot_state_ref[0]   # latest state from subscriber
                result      = self._engine.infer(frame, robot_state=robot_state)
                decision    = self._parser.process(result, robot_state=robot_state)

                if self._decision_queue.full():
                    try:
                        self._decision_queue.get_nowait()
                    except queue.Empty:
                        pass
                self._decision_queue.put(decision)

                if self._verbose:
                    print(f"[SLOW_LOOP] {decision}")

            except Exception as exc:
                print(f"[SLOW_LOOP][ERROR] Inference: {exc}")

        print("[SLOW_LOOP] Inference worker stopped.")

    def stop(self):
        self._stop_event.set()


# ---------------------------------------------------------------------------
# ROS2 Node
# ---------------------------------------------------------------------------

class CobotPublisherNode(Node if ROS2_AVAILABLE else object):

    def __init__(
        self,
        model_path: str,
        camera_index: int = CAMERA_INDEX,
        dry_run: bool = False,
    ):
        self._dry_run = dry_run or not ROS2_AVAILABLE

        if ROS2_AVAILABLE:
            super().__init__("cobot_publisher_node")
            self.get_logger().info("CobotPublisherNode v2 initialising...")

        # --- Publishers ---
        if not self._dry_run:
            self._pub_intent      = self.create_publisher(String,  TOPIC_INTENT,      QOS_DEPTH)
            self._pub_action      = self.create_publisher(String,  TOPIC_ACTION,      QOS_DEPTH)
            self._pub_urgency     = self.create_publisher(String,  TOPIC_URGENCY,     QOS_DEPTH)
            self._pub_latency     = self.create_publisher(Float32, TOPIC_LATENCY,     QOS_DEPTH)
            self._pub_decision    = self.create_publisher(String,  TOPIC_DECISION,    QOS_DEPTH)
            self._pub_robot_state = self.create_publisher(String,  TOPIC_ROBOT_STATE, QOS_DEPTH)
            self._pub_fsm_state   = self.create_publisher(String,  TOPIC_FSM_STATE,   QOS_DEPTH)

            # Subscriber: receive proprioceptive state from hardware (Suggestion 2)
            self._sub_robot_state = self.create_subscription(
                String,
                TOPIC_STATE_INPUT,
                self._on_robot_state,
                QOS_DEPTH,
            )
            self.get_logger().info("Publishers and state subscriber registered.")
        else:
            print("[NODE] DRY-RUN mode — no ROS2 topics will be published.")

        # Shared robot state (thread-safe single-element list)
        self._robot_state_ref: list = [None]

        # --- Load model ---
        print("[NODE] Loading inference engine...")
        self._engine = IntentionEngine(
            model_path=model_path,
            warmup=True,
            verbose=True,
        )
        self._parser = DecisionParser(verbose=False)

        # --- Start camera ---
        self._camera = CameraThread(camera_index=camera_index)
        self._camera.start()

        # --- Shared decision queue (between slow and fast loops) ---
        self._decision_queue: queue.Queue = queue.Queue(maxsize=4)
        self._latest_decision: Optional[ParsedDecision] = None

        # --- Slow loop: inference worker thread ---
        self._inference_worker = InferenceWorker(
            engine          = self._engine,
            parser          = self._parser,
            camera          = self._camera,
            decision_queue  = self._decision_queue,
            robot_state_ref = self._robot_state_ref,
            verbose         = not self._dry_run,
        )
        self._inference_worker.start()

        # --- Fast loop: ROS2 timer (FAST_LOOP_HZ) ---
        if not self._dry_run:
            self.create_timer(1.0 / FAST_LOOP_HZ, self._fast_timer_callback)
        else:
            self._run_dry_loop()

    # ------------------------------------------------------------------
    # RobotState subscriber (Suggestion 2)
    # ------------------------------------------------------------------

    def _on_robot_state(self, msg: "String"):
        """
        Receive proprioceptive robot state from the hardware driver.
        Parses JSON and updates the shared state reference consumed by
        the inference worker.
        """
        try:
            data  = json.loads(msg.data)
            state = RobotState(**{
                k: data.get(k, 0.0)
                for k in ("base_x", "base_y", "yaw", "joint1", "joint2", "joint3", "gripper")
            })
            self._robot_state_ref[0] = state
        except Exception as exc:
            self.get_logger().warning(f"Failed to parse robot state: {exc}")

    # ------------------------------------------------------------------
    # Fast loop callback (Suggestion 8)
    # ------------------------------------------------------------------

    def _fast_timer_callback(self):
        """
        ~30 Hz.  Drain the decision queue and publish the latest decision.
        This loop never blocks on VLM inference — it only reads from the queue.
        """
        # Drain queue, keep only the newest decision
        new_decision = None
        while not self._decision_queue.empty():
            try:
                new_decision = self._decision_queue.get_nowait()
            except queue.Empty:
                break

        if new_decision is not None:
            self._latest_decision = new_decision
            self._publish(new_decision)

        # Safety: if Emergency_Stop is the latest known intent, republish
        # every fast-loop tick to keep downstream nodes informed.
        elif (
            self._latest_decision is not None
            and self._latest_decision.urgency == "high"
        ):
            self._publish(self._latest_decision)

    # ------------------------------------------------------------------
    # Publisher
    # ------------------------------------------------------------------

    def _publish(self, decision: "ParsedDecision"):
        self._pub_intent.publish(String(data=decision.intent))
        self._pub_action.publish(String(data=decision.action))
        self._pub_urgency.publish(String(data=decision.urgency))
        self._pub_latency.publish(Float32(data=float(decision.latency_ms)))
        self._pub_decision.publish(String(data=json.dumps(decision.as_dict())))
        self._pub_fsm_state.publish(String(data=decision.fsm_state))

        # Echo current robot state back onto its topic
        state = self._robot_state_ref[0]
        if state is not None:
            self._pub_robot_state.publish(String(data=json.dumps(asdict(state))))

    # ------------------------------------------------------------------
    # Dry-run loop (no ROS2)
    # ------------------------------------------------------------------

    def _run_dry_loop(self):
        print("[NODE] Dry-run loop started. Press Ctrl+C to stop.")
        print("[NODE] Slow loop (VLM) running in background thread.")
        print("[NODE] Fast loop draining at stdout.")
        try:
            while True:
                new_decision = None
                while not self._decision_queue.empty():
                    try:
                        new_decision = self._decision_queue.get_nowait()
                    except queue.Empty:
                        break

                if new_decision is not None:
                    self._latest_decision = new_decision
                    print(f"[FAST_LOOP] {new_decision}")

                time.sleep(1.0 / FAST_LOOP_HZ)

        except KeyboardInterrupt:
            print("\n[NODE] Dry-run loop stopped.")
        finally:
            self._inference_worker.stop()
            self._camera.stop()

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def destroy_node(self):
        self._inference_worker.stop()
        self._camera.stop()
        if ROS2_AVAILABLE:
            super().destroy_node()


# ---------------------------------------------------------------------------
# Optional type hint import
# ---------------------------------------------------------------------------
from typing import Optional


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Edge VLA ROS2 Publisher Node v2")
    ap.add_argument(
        "--model_path",
        type=str,
        default="/home/tidas/edge_vla_ws/smolvlm_model",
        help="Path to SmolVLM HuggingFace snapshot folder",
    )
    ap.add_argument(
        "--camera",
        type=int,
        default=CAMERA_INDEX,
        help="OpenCV camera device index (default 0)",
    )
    ap.add_argument(
        "--dry_run",
        action="store_true",
        help="Run without ROS2 (prints decisions to console only)",
    )
    args = ap.parse_args()

    if ROS2_AVAILABLE and not args.dry_run:
        rclpy.init(args=sys.argv)
        node = CobotPublisherNode(
            model_path=args.model_path,
            camera_index=args.camera,
        )
        executor = MultiThreadedExecutor()
        executor.add_node(node)
        try:
            executor.spin()
        except KeyboardInterrupt:
            print("\n[NODE] Shutting down...")
        finally:
            node.destroy_node()
            rclpy.shutdown()
    else:
        node = CobotPublisherNode(
            model_path=args.model_path,
            camera_index=args.camera,
            dry_run=True,
        )


if __name__ == "__main__":
    main()