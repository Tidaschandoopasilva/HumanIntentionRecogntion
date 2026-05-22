"""
=============================================================
MODULE 2 — decision_parser.py  (v3 — fixed for v3 engine API)
Edge VLA: Decision Parser + Safety Gate
=============================================================

FIXES vs v2
-----------
1. _apply_safety_gate no longer reconstructs InferenceResult from scratch.
   It works directly on the intent string to avoid dataclass field mismatch
   with the v3 InferenceResult that added `path_used` and `smoothed`.

2. Safety threshold lowered from 300ms to 100ms to remain meaningful now
   that the fast path targets <30ms and the latency gate in Module 1 fires
   at 80ms.  The parser gate now catches pathological slow frames that slip
   through (e.g. first cold-start frame before JIT compilation).

3. Import path changed from `from edge_vla.inference_engine import ...`
   to a flat `from inference_engine import ...` with a sys.path insert so
   the module works both as a flat-directory install and inside a package.

4. Graceful fallback dataclass definitions are guarded so they do not
   shadow the real imports when the engine IS available.

All public API surface (DecisionParser, ParsedDecision, process()) is
unchanged.
=============================================================
"""

import sys
import time
import argparse
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Robust import: flat directory OR package
# ---------------------------------------------------------------------------

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    from inference_engine import (
        INTENT_CLASSES,
        INTENT_TO_ACTION,
        InferenceResult,
        RobotState,
    )
    _ENGINE_IMPORTED = True
except ImportError:
    _ENGINE_IMPORTED = False
    print("[PARSER][WARN] inference_engine not found — using local taxonomy.")

    INTENT_CLASSES = [
        "Neutral_Observation",
        "Request_Help",
        "Offer_Collaboration",
        "Signal_Danger",
        "Emergency_Stop",
        "Request_Space",
        "Confirm_Task",
        "Unknown",
    ]

    INTENT_TO_ACTION = {
        "Neutral_Observation": ("Hold Position",         "low"),
        "Request_Help":        ("Approach for Handover", "medium"),
        "Offer_Collaboration": ("Assist with Task",      "medium"),
        "Signal_Danger":       ("Alert Human",           "high"),
        "Emergency_Stop":      ("Emergency Stop",        "high"),
        "Request_Space":       ("Yield Workspace",       "low"),
        "Confirm_Task":        ("Resume Autonomous",     "low"),
        "Unknown":             ("Hold Position",         "low"),
    }

    @dataclass
    class InferenceResult:
        intent:     str
        action:     str
        urgency:    str
        latency_ms: float
        confidence: str
        raw_output: str
        smoothed:   bool = False
        path_used:  str  = "fast"

        def as_dict(self):
            return asdict(self)

    @dataclass
    class RobotState:
        base_x:  float = 0.0
        base_y:  float = 0.0
        yaw:     float = 0.0
        joint1:  float = 0.0
        joint2:  float = 0.0
        joint3:  float = 0.0
        gripper: float = 0.0


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# FIX: lowered from 300ms to 100ms — the fast path targets <30ms and Module 1
# already has an 80ms gate.  300ms was dead code; 100ms catches genuine stalls.
LATENCY_HARD_LIMIT_MS       = 100.0
LATENCY_SOFT_LIMIT_MS       = 60.0
HIGH_URGENCY_CONFIRM_FRAMES = 2
HISTORY_WINDOW              = 5
CONFIDENCE_TRUST_LEVELS     = {"high", "medium"}

HUMAN_FAR_THRESHOLD_M       = 1.5

FSM_STATES = {
    "Neutral", "Approaching", "Handover",
    "Assisting", "Yielding", "Emergency",
}

IGNORABLE_TRANSIENT_INTENTS = {"Neutral_Observation", "Unknown"}
ACTIVE_FSM_STATES           = {"Approaching", "Handover", "Assisting", "Yielding"}


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class ParsedDecision:
    intent:          str
    action:          str
    urgency:         str
    latency_ms:      float
    confidence:      str
    smoothed:        bool
    safety_override: bool
    fsm_state:       str
    timestamp:       float
    frame_index:     int
    path_used:       str = "fast"   # propagated from InferenceResult

    def as_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        flags = []
        if self.smoothed:        flags.append("SMOOTH")
        if self.safety_override: flags.append("SAFETY")
        tag = f"[{self.path_used.upper()}{'·' + '+'.join(flags) if flags else ''}]"
        return (
            f"[{self.latency_ms:5.0f}ms] {tag:<18s} "
            f"intent={self.intent:<24s} "
            f"action={self.action:<26s} "
            f"urgency={self.urgency:<6s} "
            f"fsm={self.fsm_state:<12s} "
            f"conf={self.confidence}"
        )


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

class DecisionParser:

    def __init__(self, verbose: bool = True):
        self.verbose            = verbose
        self._frame_index       = 0
        self._history: deque    = deque(maxlen=HISTORY_WINDOW)
        self._consecutive_high  = 0
        self._last_decision: Optional[ParsedDecision] = None
        self._fsm_state         = "Neutral"

    def _log(self, msg: str):
        if self.verbose:
            print(f"[PARSER] {msg}")

    # ------------------------------------------------------------------
    # Step 1 — Intent validation
    # ------------------------------------------------------------------

    def _validate_intent(self, intent: str) -> str:
        if intent in INTENT_CLASSES:
            return intent
        self._log(f"Unknown label '{intent}' → Unknown")
        return "Unknown"

    # ------------------------------------------------------------------
    # Step 2 — Safety gate
    # FIX: operates on intent string directly, not on a reconstructed
    # InferenceResult, so it is not affected by dataclass field changes.
    # ------------------------------------------------------------------

    def _apply_safety_gate(
        self, intent: str, latency_ms: float
    ) -> tuple[str, bool]:
        if latency_ms > LATENCY_HARD_LIMIT_MS:
            self._log(
                f"Safety gate: {latency_ms:.0f}ms > {LATENCY_HARD_LIMIT_MS:.0f}ms → Unknown"
            )
            return "Unknown", True
        if latency_ms > LATENCY_SOFT_LIMIT_MS:
            self._log(f"Latency warning: {latency_ms:.0f}ms")
        return intent, False

    # ------------------------------------------------------------------
    # Step 3 — Temporal smoothing (majority vote on history)
    # ------------------------------------------------------------------

    def _majority_vote(self) -> str:
        if not self._history:
            return "Unknown"
        counts: dict[str, int] = {}
        for h in self._history:
            counts[h] = counts.get(h, 0) + 1
        return max(counts, key=counts.__getitem__)

    def _smooth(self, intent: str, confidence: str) -> tuple[str, bool]:
        if confidence not in CONFIDENCE_TRUST_LEVELS:
            voted = self._majority_vote()
            if voted != intent:
                self._log(f"Low-conf '{intent}' → history vote '{voted}'")
                return voted, True
        return intent, False

    # ------------------------------------------------------------------
    # Step 4 — High-urgency confirmation gate
    # ------------------------------------------------------------------

    def _apply_high_urgency_gate(self, intent: str) -> str:
        high_urgency = {"Emergency_Stop", "Signal_Danger"}
        if intent in high_urgency:
            self._consecutive_high += 1
            if self._consecutive_high >= HIGH_URGENCY_CONFIRM_FRAMES:
                return intent
            self._log(
                f"High-urgency '{intent}': "
                f"confirming ({self._consecutive_high}/{HIGH_URGENCY_CONFIRM_FRAMES})"
            )
            return self._last_decision.intent if self._last_decision else "Neutral_Observation"
        else:
            self._consecutive_high = 0
            return intent

    # ------------------------------------------------------------------
    # Step 5 — FSM
    # ------------------------------------------------------------------

    def _update_state_machine(
        self, intent: str, robot_state: Optional[RobotState]
    ) -> str:
        prev_state       = self._fsm_state
        effective_intent = intent

        if self._fsm_state in ACTIVE_FSM_STATES and intent in IGNORABLE_TRANSIENT_INTENTS:
            self._log(f"FSM: suppressing transient '{intent}' in '{self._fsm_state}'")
            return self._last_decision.intent if self._last_decision else intent

        if intent in ("Emergency_Stop", "Signal_Danger"):
            self._fsm_state = "Emergency"
        elif intent == "Confirm_Task":
            self._fsm_state = "Neutral"
        elif intent == "Request_Help":
            if self._fsm_state not in ("Handover", "Approaching"):
                self._fsm_state = "Approaching" if self._is_human_far(robot_state) else "Handover"
        elif intent == "Offer_Collaboration":
            if self._fsm_state not in ("Assisting", "Approaching"):
                self._fsm_state = "Approaching" if self._is_human_far(robot_state) else "Assisting"
        elif intent == "Request_Space":
            self._fsm_state = "Yielding"
        elif intent == "Neutral_Observation" and self._fsm_state not in ACTIVE_FSM_STATES:
            self._fsm_state = "Neutral"

        if self._fsm_state != prev_state:
            self._log(f"FSM: {prev_state} → {self._fsm_state}  (intent={intent})")

        return effective_intent

    @staticmethod
    def _is_human_far(robot_state: Optional[RobotState]) -> bool:
        if robot_state is None:
            return True
        dist = (robot_state.base_x ** 2 + robot_state.base_y ** 2) ** 0.5
        return dist > HUMAN_FAR_THRESHOLD_M

    # ------------------------------------------------------------------
    # Step 6 — Hierarchical action policy
    # ------------------------------------------------------------------

    def _hierarchical_action(
        self, intent: str, robot_state: Optional[RobotState]
    ) -> tuple[str, str]:
        human_far = self._is_human_far(robot_state)

        if intent == "Request_Help":
            return ("Navigate to Human", "medium") if human_far else ("Extend Arm for Handover", "medium")
        if intent == "Offer_Collaboration":
            return ("Navigate to Human", "medium") if human_far else ("Assist with Task", "medium")
        if intent == "Emergency_Stop":
            return "Emergency Stop", "high"
        if intent == "Signal_Danger":
            return "Alert Human", "high"
        if intent == "Request_Space":
            return "Yield Workspace", "low"
        if intent == "Confirm_Task":
            return "Resume Autonomous", "low"
        if intent == "Neutral_Observation":
            return "Hold Position", "low"
        return INTENT_TO_ACTION.get(intent, ("Hold Position", "low"))

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def process(
        self,
        result:      InferenceResult,
        robot_state: Optional[RobotState] = None,
    ) -> ParsedDecision:
        self._frame_index += 1

        # Step 1
        intent = self._validate_intent(result.intent)

        # Step 2 — FIX: pass intent + latency_ms, not a reconstructed dataclass
        intent, safety_override = self._apply_safety_gate(intent, result.latency_ms)

        # Steps 3 & 4
        smoothed = False
        if not safety_override:
            intent, smoothed = self._smooth(intent, result.confidence)
            intent = self._apply_high_urgency_gate(intent)

        # Step 5
        intent = self._update_state_machine(intent, robot_state)

        # Step 6
        action, urgency = self._hierarchical_action(intent, robot_state)

        # Step 7
        self._history.append(intent)

        # Step 8
        decision = ParsedDecision(
            intent          = intent,
            action          = action,
            urgency         = urgency,
            latency_ms      = result.latency_ms,
            confidence      = result.confidence,
            smoothed        = smoothed or result.smoothed,
            safety_override = safety_override,
            fsm_state       = self._fsm_state,
            timestamp       = time.time(),
            frame_index     = self._frame_index,
            path_used       = getattr(result, "path_used", "fast"),  # safe compat
        )
        self._last_decision = decision
        return decision

    def reset(self):
        self._history.clear()
        self._consecutive_high  = 0
        self._last_decision     = None
        self._frame_index       = 0
        self._fsm_state         = "Neutral"
        self._log("Parser reset.")


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def _make_fake_result(intent: str, latency_ms: float, confidence: str = "high") -> InferenceResult:
    action, urgency = INTENT_TO_ACTION.get(intent, ("Hold Position", "low"))
    return InferenceResult(
        intent=intent, action=action, urgency=urgency,
        latency_ms=latency_ms, confidence=confidence,
        raw_output=intent, smoothed=False, path_used="fast",
    )


def _run_demo():
    print("=" * 60)
    print("  Decision Parser v3 — Demo")
    print("=" * 60)

    parser = DecisionParser(verbose=True)

    robot_far  = RobotState(base_x=2.0, base_y=2.0)
    robot_near = RobotState(base_x=0.3, base_y=0.4)

    scenarios = [
        ("Neutral_Observation",  30, "high",   "Idle, far",                   robot_far),
        ("Request_Help",         35, "high",   "Help — far → Navigate",       robot_far),
        ("Neutral_Observation",  28, "high",   "Transient neutral (suppress)", robot_far),
        ("Request_Help",         32, "high",   "Help — near → Extend Arm",    robot_near),
        ("Offer_Collaboration",  40, "medium", "Collab near",                 robot_near),
        ("Unknown",              55, "low",    "Low-conf → smoothing",        robot_near),
        ("Unknown",              60, "low",    "Still low — vote",            robot_near),
        ("Emergency_Stop",       25, "high",   "E-stop frame 1",              robot_near),
        ("Emergency_Stop",       27, "high",   "E-stop frame 2 (CONFIRMED)",  robot_near),
        ("Signal_Danger",        110,"high",   "Latency gate fires (>100ms)", robot_near),
        ("Confirm_Task",         28, "high",   "Confirm → Neutral",           robot_near),
    ]

    print(f"\n{'#':<4} {'Scenario':<38} Decision")
    print("─" * 110)
    for i, (intent, lat, conf, desc, rstate) in enumerate(scenarios, 1):
        fake     = _make_fake_result(intent, lat, conf)
        decision = parser.process(fake, robot_state=rstate)
        print(f"  {i:<3} {desc:<38} {decision}")
        time.sleep(0.02)
    print("\nDemo complete.")


def main():
    ap = argparse.ArgumentParser(description="Decision Parser v3 demo")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    if args.demo:
        _run_demo()
    else:
        print("Run with --demo")


if __name__ == "__main__":
    main()