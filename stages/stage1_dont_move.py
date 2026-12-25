"""Stage 1 - RED LIGHT, GREEN LIGHT.

Keeps the project's Stage contract and delegates all camera ownership to the
existing runner/game. Hand input is read through the shared hand_tracker module.
The course and chibi character are drawn procedurally with OpenCV.
"""

import math
import os
import random

import cv2
import numpy as np
try:
    import pygame
except Exception:
    pygame = None

import config
from stage_base import Stage, RUNNING, WIN, LOSE
from ui import draw_text

try:
    from hand_tracker import get_tracker
except Exception as exc:  # Stage can still be inspected/tested without MediaPipe.
    print("Stage 1 hand tracker unavailable:", exc)
    get_tracker = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GREEN_SOUND_FILE = "green_light-2.mp3"

# Course/gameplay tuning (kept local to Stage 1; shared config is untouched).
COURSE_LENGTH = 4700
WALK_SPEED = 175.0
JUMP_SPEED_X = 300.0
JUMP_VELOCITY = -950.0
GRAVITY = 1400.0
JUMP_LAUNCH_DISTANCE = 190.0
PLAYER_RADIUS = 25
RED_GRACE_SECONDS = 1.00
RED_MOVE_THRESHOLD = 25.0
RED_VIOLATION_FRAMES = 2
HAND_LOST_GRACE = 0.85
JUMP_COOLDOWN = 0.55
GESTURE_STABLE_SECONDS = 0.10

# BGR palette.
INK = (12, 10, 14)
DARK = (23, 13, 19)
DARK_RED = (42, 12, 25)
PINK = (190, 45, 180)
PINK_LIGHT = (224, 105, 213)
WHITE = (245, 242, 238)
MUTED = (140, 128, 133)
GREEN = (100, 220, 90)
RED = (45, 35, 235)
GOLD = (30, 190, 245)


class DontMoveStage(Stage):
    name = "Red Light, Green Light"
    description = "Fist: walk  |  V sign: jump  |  Open palm: freeze"
    time_limit = 60

    def start(self):
        self.tracker = None
        self.tracker_error = None
        if get_tracker is not None:
            try:
                self.tracker = get_tracker()
            except Exception as exc:
                self.tracker_error = str(exc)
                print("Stage 1 could not initialize shared hand tracker:", exc)

        self.elapsed = 0.0
        self.world_x = 95.0
        self.camera_x = 0.0
        self.player_y = float(config.H - 132)
        self.player_vy = 0.0
        self.on_ground = True
        self.jump_cooldown = 0.0
        self.jump_vx = 0.0
        self.jump_elapsed = 0.0
        self.jump_intent = False
        self.anim_time = 0.0
        self.animation = "idle"
        self.land_flash = 0.0

        self.light = "GREEN"
        self.light_started = 0.0
        self.light_duration = random.uniform(2.8, 4.2)
        self.red_reference = None
        self.red_violations = 0
        self.red_grace = RED_GRACE_SECONDS
        self.last_hand_seen = 0.0
        self.hand_seen = False
        self.hand_state = "NO HAND"
        self.hand_wrist = None
        self.prev_wrist_y = None
        self.jump_latched = False
        self.prev_v_gesture = False
        self.gesture_candidate = "HAND"
        self.gesture_candidate_time = 0.0
        self.stable_gesture = "HAND"
        self.hand_center = None
        self.hand_scale = 1.0

        self.obstacles = [
            {"x": 650, "w": 82, "h": 66, "type": "box"},
            {"x": 1110, "w": 65, "h": 112, "type": "barrier"},
            {"x": 1580, "w": 120, "h": 42, "type": "spikes"},
            {"x": 2070, "w": 90, "h": 70, "type": "moving"},
            {"x": 2580, "w": 80, "h": 82, "type": "box"},
            {"x": 3090, "w": 68, "h": 120, "type": "barrier"},
            {"x": 3550, "w": 130, "h": 42, "type": "spikes"},
            {"x": 4070, "w": 100, "h": 78, "type": "moving"},
        ]

        self.green_sound = None
        try:
            if pygame is not None:
                if not pygame.mixer.get_init():
                    pygame.mixer.init()
                sound_path = os.path.join(ROOT, GREEN_SOUND_FILE)
                if os.path.isfile(sound_path):
                    self.green_sound = pygame.mixer.Sound(sound_path)
                    self.green_sound.set_volume(0.28)
                    self.green_sound.play(loops=-1)
        except Exception as exc:
            print("Stage 1 sound disabled:", exc)

        self.finished = False
        self.result_reason = ""

    def stop(self):
        """Stop only Stage 1 audio; do not close the shared hand tracker."""
        try:
            if self.green_sound:
                self.green_sound.stop()
        except Exception:
            pass

    # -------------------------- hand input --------------------------
    @staticmethod
    def _lm_xy(lm, idx, w, h):
        p = lm[idx]
        return np.array([p.x * w, p.y * h], dtype=np.float32)

    @staticmethod
    def _joint_angle(a, b, c):
        """Return the angle ABC in degrees, robust to hand position in frame."""
        ba = a - b
        bc = c - b
        denom = float(np.linalg.norm(ba) * np.linalg.norm(bc))
        if denom < 1e-5:
            return 0.0
        cosine = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
        return math.degrees(math.acos(cosine))

    def _read_hand(self, frame, dt):
        if self.tracker is None:
            self.hand_seen = False
            self.hand_state = "TRACKER UNAVAILABLE"
            return False, False, False, None

        try:
            found = self.tracker.update(frame)
        except Exception as exc:
            self.tracker_error = str(exc)
            found = False

        if not found or getattr(self.tracker, "lm", None) is None:
            self.hand_seen = False
            self.hand_state = "NO HAND"
            self.prev_wrist_y = None
            self.jump_latched = False
            self.prev_v_gesture = False
            self.gesture_candidate = "HAND"
            self.gesture_candidate_time = 0.0
            self.stable_gesture = "HAND"
            return False, False, False, None

        h, w = frame.shape[:2]
        lm = self.tracker.lm
        wrist = self._lm_xy(lm, 0, w, h)
        palm = self._lm_xy(lm, 9, w, h)
        palm_scale = max(24.0, float(np.linalg.norm(palm - wrist)))
        center = (wrist + palm) * 0.5

        # Classify fingers from their PIP joint angles, not only fingertip
        # height. This is less sensitive to camera position and hand rotation.
        finger_angles = {}
        for name, mcp_i, pip_i, dip_i in (
            ("index", 5, 6, 7),
            ("middle", 9, 10, 11),
            ("ring", 13, 14, 15),
            ("pinky", 17, 18, 19),
        ):
            mcp = self._lm_xy(lm, mcp_i, w, h)
            pip = self._lm_xy(lm, pip_i, w, h)
            dip = self._lm_xy(lm, dip_i, w, h)
            tip = self._lm_xy(lm, dip_i + 1, w, h)
            angle = self._joint_angle(mcp, pip, dip)
            tip_reaches_out = np.linalg.norm(tip - wrist) > np.linalg.norm(pip - wrist) * 1.06
            finger_angles[name] = (angle, tip_reaches_out)

        index_extended = finger_angles["index"][0] >= 148 and finger_angles["index"][1]
        middle_extended = finger_angles["middle"][0] >= 148 and finger_angles["middle"][1]
        ring_extended = finger_angles["ring"][0] >= 148 and finger_angles["ring"][1]
        pinky_extended = finger_angles["pinky"][0] >= 148 and finger_angles["pinky"][1]

        index_curled = finger_angles["index"][0] <= 142
        middle_curled = finger_angles["middle"][0] <= 142
        ring_curled = finger_angles["ring"][0] <= 142
        pinky_curled = finger_angles["pinky"][0] <= 142

        # V sign = index + middle extended, ring + pinky curled.
        is_v_sign = index_extended and middle_extended and ring_curled and pinky_curled
        is_fist = index_curled and middle_curled and ring_curled and pinky_curled
        is_open = index_extended and middle_extended and ring_extended and pinky_extended
        raw_gesture = ("V SIGN" if is_v_sign else
                       ("FIST" if is_fist else
                        ("OPEN PALM" if is_open else "HAND")))

        # Require a short stable reading to prevent one-frame misclassification.
        if raw_gesture == self.gesture_candidate:
            self.gesture_candidate_time += dt
        else:
            self.gesture_candidate = raw_gesture
            self.gesture_candidate_time = 0.0
        if self.gesture_candidate_time >= GESTURE_STABLE_SECONDS:
            self.stable_gesture = self.gesture_candidate

        is_v_stable = self.stable_gesture == "V SIGN"
        jump = is_v_stable and not self.prev_v_gesture
        self.prev_v_gesture = is_v_stable
        self.prev_wrist_y = float(wrist[1])

        self.hand_seen = True
        self.last_hand_seen = self.elapsed
        self.hand_state = self.stable_gesture
        self.hand_wrist = wrist
        self.hand_center = center
        self.hand_scale = palm_scale
        return self.stable_gesture == "FIST", self.stable_gesture == "OPEN PALM", jump, center

    # -------------------------- light system --------------------------
    def _change_light(self):
        self.light = "RED" if self.light == "GREEN" else "GREEN"
        self.light_started = self.elapsed
        progress = min(1.0, self.world_x / COURSE_LENGTH)
        if self.light == "RED":
            self.light_duration = random.uniform(1.9, 3.0) - progress * 0.25
            self.red_reference = None
            self.red_violations = 0
            self.red_grace = RED_GRACE_SECONDS
            if self.green_sound:
                self.green_sound.stop()
        else:
            self.light_duration = random.uniform(2.5, 4.0) - progress * 0.35
            self.red_reference = None
            self.red_violations = 0
            if self.green_sound:
                try:
                    self.green_sound.play(loops=-1)
                except Exception:
                    pass

    def _check_red_light(self, is_open, center):
        if self.elapsed - self.light_started < self.red_grace:
            return False
        if center is None:
            # Brief tracking dropouts are tolerated, but a sustained missing hand
            # cannot satisfy the required open-palm freeze gesture.
            if self.elapsed - self.last_hand_seen > HAND_LOST_GRACE:
                self.red_violations += 1
                if self.red_violations >= RED_VIOLATION_FRAMES:
                    self.result_reason = "HAND NOT VISIBLE"
                    return True
            return False

        current = np.asarray(center, dtype=np.float32)
        if self.red_reference is None:
            self.red_reference = current.copy()
            self.red_violations = 0
            return False

        # Opening/closing the fingers is a required gesture adjustment, not
        # evidence that the whole hand moved. Only meaningful palm-centre
        # displacement counts as a red-light violation.
        movement_limit = max(RED_MOVE_THRESHOLD, self.hand_scale * 0.30)
        moved = float(np.linalg.norm(current - self.red_reference)) > movement_limit
        if moved:
            self.red_violations += 1
        else:
            self.red_violations = 0
            # Slowly follow tiny camera/landmark jitter without following
            # deliberate movement.
            self.red_reference = self.red_reference * 0.94 + current * 0.06
        if self.red_violations >= RED_VIOLATION_FRAMES:
            self.result_reason = "MOVEMENT DETECTED"
            return True
        return False

    # -------------------------- physics and collisions --------------------------
    def _obstacle_rect(self, obstacle):
        x = float(obstacle["x"])
        if obstacle["type"] == "moving":
            x += math.sin(self.elapsed * 2.2 + obstacle["x"] * 0.01) * 72
        return x, obstacle["w"], obstacle["h"]

    def _update_physics(self, dt, is_fist, jump_requested):
        # A V-sign press queues one obstacle jump. If the obstacle is still far
        # away, the character approaches it automatically and launches at a
        # safe distance. The gesture therefore does not need millisecond timing.
        if self.light == "GREEN" and jump_requested:
            self.jump_intent = True

        if self.on_ground and self.light == "GREEN" and self.jump_intent:
            upcoming = []
            for ob in self.obstacles:
                ox, ow, oh = self._obstacle_rect(ob)
                distance = ox - (self.world_x + 40)
                if distance >= -10:
                    upcoming.append((distance, ob))
            if upcoming:
                distance, _ = min(upcoming, key=lambda item: item[0])
                if distance > JUMP_LAUNCH_DISTANCE:
                    self.world_x += WALK_SPEED * dt
                    self.animation = "walk"
                elif self.jump_cooldown <= 0:
                    self.player_vy = JUMP_VELOCITY
                    self.jump_vx = JUMP_SPEED_X
                    self.jump_elapsed = 0.0
                    self.on_ground = False
                    self.jump_intent = False
                    self.jump_cooldown = JUMP_COOLDOWN
                    self.animation = "jump"
            else:
                # No obstacle remains to jump; discard the queued command.
                self.jump_intent = False
                self.animation = "idle"
        elif not self.on_ground and self.jump_vx > 0:
            # A launched jump is committed and keeps moving forward even if
            # the V sign is released or the light changes during the arc.
            self.world_x += self.jump_vx * dt
            self.jump_elapsed += dt
            self.animation = "jump"
        elif self.light == "GREEN" and is_fist:
            self.world_x += WALK_SPEED * dt
            self.animation = "walk"
        else:
            self.animation = "idle"

        self.jump_cooldown = max(0.0, self.jump_cooldown - dt)
        self.player_vy += GRAVITY * dt
        self.player_y += self.player_vy * dt
        ground_y = config.H - 132
        if self.player_y >= ground_y:
            if not self.on_ground:
                self.land_flash = 0.16
                self.animation = "land"
            self.player_y = float(ground_y)
            self.player_vy = 0.0
            self.jump_vx = 0.0
            self.jump_elapsed = 0.0
            self.on_ground = True
        self.land_flash = max(0.0, self.land_flash - dt)

        # Collision is checked against the character's feet. The stronger arc
        # clears the tallest existing barrier, while horizontal momentum carries
        # the character completely beyond its width before landing.
        px = self.world_x + 15
        feet_y = self.player_y + 34
        for ob in self.obstacles:
            ox, ow, oh = self._obstacle_rect(ob)
            if px + PLAYER_RADIUS < ox or px - PLAYER_RADIUS > ox + ow:
                continue
            # Small takeoff grace prevents a late-but-valid jump gesture from
            # losing on the first rising frames; the arc clears the barrier.
            if not self.on_ground and self.jump_elapsed < 0.22:
                continue
            top = ground_y - oh
            if ob["type"] == "spikes":
                top = ground_y - 32
            if feet_y > top + 3:
                self.result_reason = "OBSTACLE HIT"
                return True
        return False

    # -------------------------- character drawing --------------------------
    @staticmethod
    def _ellipse(img, center, axes, color, angle=0, thickness=-1):
        cv2.ellipse(img, center, axes, angle, 0, 360, color, thickness, cv2.LINE_AA)

    def _draw_character(self, frame, x, ground_y):
        t = self.anim_time
        bob = 0
        leg_swing = 0
        arm_swing = 0
        if self.animation == "walk" and self.on_ground:
            bob = int(math.sin(t * 13) * 3)
            leg_swing = int(math.sin(t * 13) * 11)
            arm_swing = int(math.sin(t * 13 + math.pi) * 9)
        elif self.animation == "jump":
            bob = -4
            leg_swing = -8
            arm_swing = -12
        elif self.animation == "land":
            bob = 3
        elif self.animation == "win":
            bob = -7
            leg_swing = -5
            arm_swing = -22
        elif self.animation == "lose":
            bob = 7
            leg_swing = 3
            arm_swing = 15
        cy = int(self.player_y + bob)

        # Shadow.
        cv2.ellipse(frame, (x, ground_y + 5), (31, 8), 0, 0, 360, (4, 4, 7), -1, cv2.LINE_AA)
        # Feet and legs.
        cv2.line(frame, (x - 10, cy + 15), (x - 13 + leg_swing, cy + 35), INK, 13, cv2.LINE_AA)
        cv2.line(frame, (x + 10, cy + 15), (x + 13 - leg_swing, cy + 35), INK, 13, cv2.LINE_AA)
        cv2.line(frame, (x - 10, cy + 15), (x - 13 + leg_swing, cy + 35), PINK, 8, cv2.LINE_AA)
        cv2.line(frame, (x + 10, cy + 15), (x + 13 - leg_swing, cy + 35), PINK, 8, cv2.LINE_AA)
        self._ellipse(frame, (x - 17 + leg_swing, cy + 37), (12, 7), INK)
        self._ellipse(frame, (x + 17 - leg_swing, cy + 37), (12, 7), INK)
        self._ellipse(frame, (x - 17 + leg_swing, cy + 36), (8, 4), WHITE)
        self._ellipse(frame, (x + 17 - leg_swing, cy + 36), (8, 4), WHITE)

        # Body / hooded suit.
        self._ellipse(frame, (x, cy + 1), (22, 27), INK)
        self._ellipse(frame, (x, cy), (18, 24), PINK)
        cv2.line(frame, (x - 13, cy - 9), (x + 13, cy + 13), PINK_LIGHT, 2, cv2.LINE_AA)
        # Arms.
        for side in (-1, 1):
            shoulder = (x + side * 15, cy - 10)
            if self.animation == "win":
                hand = (x + side * 25, cy - 32)
            elif self.animation == "lose":
                hand = (x + side * 27, cy + 22)
            else:
                hand = (x + side * (26 + arm_swing * (1 if side < 0 else -1)), cy + 12 + abs(arm_swing) // 4)
            cv2.line(frame, shoulder, hand, INK, 12, cv2.LINE_AA)
            cv2.line(frame, shoulder, hand, PINK, 8, cv2.LINE_AA)
            self._ellipse(frame, hand, (6, 6), WHITE)

        # Oversized hood and masked face.
        self._ellipse(frame, (x, cy - 28), (30, 31), INK)
        self._ellipse(frame, (x, cy - 29), (26, 27), PINK)
        self._ellipse(frame, (x, cy - 26), (20, 18), (25, 23, 29))
        # Simple white triangle emblem on the mask.
        pts = np.array([[x, cy - 36], [x - 8, cy - 19], [x + 8, cy - 19]], np.int32)
        cv2.fillConvexPoly(frame, pts, WHITE, cv2.LINE_AA)
        cv2.circle(frame, (x, cy - 26), 2, INK, -1, cv2.LINE_AA)
        # Hood seam.
        cv2.ellipse(frame, (x, cy - 29), (27, 28), 0, 205, 335, PINK_LIGHT, 2, cv2.LINE_AA)

    # -------------------------- environment drawing --------------------------
    def _draw_background(self, frame, w, h):
        frame[:] = (13, 9, 15)
        # Dark red atmospheric gradient.
        for y in range(0, h, 4):
            factor = y / max(1, h)
            col = (int(15 + 8 * factor), int(8 + 3 * factor), int(25 + 9 * factor))
            cv2.line(frame, (0, y), (w, y), col, 4)
        # Distant industrial silhouettes.
        offset = int(self.camera_x * 0.22) % 260
        for i in range(-1, w // 180 + 3):
            bx = i * 180 - offset
            bh = 100 + (i * 37 % 95)
            cv2.rectangle(frame, (bx, 300 - bh), (bx + 110, 300), (22, 14, 23), -1)
            for wy in range(315 - bh, 290, 32):
                for wx in range(bx + 15, bx + 100, 28):
                    cv2.rectangle(frame, (wx, wy), (wx + 7, wy + 10), (58, 17, 34), -1)
        # Floor.
        ground_y = h - 132
        cv2.rectangle(frame, (0, ground_y + 42), (w, h), (18, 15, 20), -1)
        cv2.line(frame, (0, ground_y + 42), (w, ground_y + 42), (95, 25, 43), 3)
        for i in range(-1, w // 100 + 2):
            sx = i * 100 - int(self.camera_x * 0.8) % 100
            cv2.line(frame, (sx, ground_y + 45), (sx - 35, h), (34, 22, 29), 1)
        # Surveillance rails and red lamps.
        cv2.line(frame, (0, 135), (w, 135), (65, 18, 35), 3)
        for cx in range(100 - int(self.camera_x * 0.35) % 330, w + 330, 330):
            cv2.line(frame, (cx, 135), (cx, 160), (75, 70, 75), 4)
            # Small surveillance camera housing with a glowing red recording lens.
            cv2.rectangle(frame, (cx - 18, 157), (cx + 14, 177), (32, 28, 35), -1)
            cv2.rectangle(frame, (cx - 15, 160), (cx + 9, 174), (78, 68, 76), 1)
            cv2.line(frame, (cx + 14, 167), (cx + 25, 167), (55, 48, 58), 5)
            cv2.circle(frame, (cx + 8, 167), 5, RED, -1, cv2.LINE_AA)
            cv2.circle(frame, (cx + 8, 167), 10, (35, 15, 55), 1, cv2.LINE_AA)

    def _draw_obstacles(self, frame, ground_y):
        for ob in self.obstacles:
            ox, ow, oh = self._obstacle_rect(ob)
            sx = int(ox - self.camera_x)
            if sx < -180 or sx > config.W + 180:
                continue
            typ = ob["type"]
            if typ == "box":
                cv2.rectangle(frame, (sx, ground_y - oh), (sx + ow, ground_y), INK, -1)
                cv2.rectangle(frame, (sx + 4, ground_y - oh + 4), (sx + ow - 4, ground_y - 4), (65, 25, 48), 3)
                cv2.line(frame, (sx + 8, ground_y - 18), (sx + ow - 8, ground_y - oh + 18), PINK, 3)
            elif typ == "barrier":
                cv2.rectangle(frame, (sx, ground_y - oh), (sx + ow, ground_y), (24, 20, 28), -1)
                cv2.rectangle(frame, (sx - 5, ground_y - oh - 8), (sx + ow + 5, ground_y - oh + 5), RED, -1)
                for k in range(0, ow, 22):
                    cv2.line(frame, (sx + k, ground_y - oh + 10), (sx + k + 18, ground_y - 10), (90, 35, 48), 4)
            elif typ == "spikes":
                count = max(3, ow // 22)
                for k in range(count):
                    x0 = sx + int(k * ow / count)
                    x1 = sx + int((k + 1) * ow / count)
                    pts = np.array([[x0, ground_y], [(x0 + x1) // 2, ground_y - 32], [x1, ground_y]], np.int32)
                    cv2.fillConvexPoly(frame, pts, (55, 40, 58), cv2.LINE_AA)
                    cv2.polylines(frame, [pts], True, PINK_LIGHT, 2, cv2.LINE_AA)
            else:  # moving padded crate
                cy = ground_y - oh
                cv2.rectangle(frame, (sx, cy), (sx + ow, ground_y), INK, -1)
                cv2.rectangle(frame, (sx + 5, cy + 5), (sx + ow - 5, ground_y - 5), (100, 38, 58), 3)
                cv2.circle(frame, (sx + ow // 2, cy + oh // 2), 12, GOLD, 2, cv2.LINE_AA)

    def _draw_start_finish(self, frame, ground_y):
        start_x = int(100 - self.camera_x)
        if -50 < start_x < config.W + 50:
            cv2.line(frame, (start_x, ground_y - 85), (start_x, ground_y + 40), GREEN, 4)
            draw_text(frame, "START", (start_x + 10, ground_y - 92), 0.65, GREEN, 2)
        finish_x = int(COURSE_LENGTH - self.camera_x)
        if -100 < finish_x < config.W + 100:
            cv2.line(frame, (finish_x, ground_y - 120), (finish_x, ground_y + 42), GOLD, 7)
            cv2.line(frame, (finish_x - 48, ground_y - 120), (finish_x + 48, ground_y - 120), GOLD, 5)
            cv2.rectangle(frame, (finish_x - 43, ground_y - 115), (finish_x + 43, ground_y + 38), (25, 20, 30), 3)
            draw_text(frame, "FINISH", (finish_x, ground_y - 135), 0.8, GOLD, 2, center=True)

    def _draw_stage_hud(self, frame):
        w = config.W
        # Header content stays below the shared game.py HUD at y=0..60.
        draw_text(frame, "DON'T BLINK", (24, 94), 0.72, WHITE, 2)
        draw_text(frame, "THE SYSTEM IS WATCHING", (24, 119), 0.43, MUTED, 1)
        is_green = self.light == "GREEN"
        badge_color = GREEN if is_green else RED
        cv2.rectangle(frame, (w - 270, 78), (w - 24, 126), (25, 20, 28), -1)
        cv2.rectangle(frame, (w - 270, 78), (w - 24, 126), badge_color, 2)
        draw_text(frame, self.light + " LIGHT", (w - 147, 109), 0.8, badge_color, 2, center=True)

        progress = max(0.0, min(1.0, self.world_x / COURSE_LENGTH))
        bx, by, bw = 24, 148, w - 48
        cv2.rectangle(frame, (bx, by), (bx + bw, by + 10), (42, 35, 42), -1)
        cv2.rectangle(frame, (bx, by), (bx + int(bw * progress), by + 10), GREEN, -1)
        draw_text(frame, f"COURSE PROGRESS  {int(progress * 100)}%", (bx, by + 34), 0.48, WHITE, 1)
        draw_text(frame, f"ROUND {1 + int(progress * 3)}", (w - 150, by + 34), 0.48, MUTED, 1)

        # Gesture legend.
        legend_y = config.H - 30
        draw_text(frame, "FIST: WALK", (24, legend_y), 0.48, WHITE, 1)
        draw_text(frame, "V SIGN: JUMP", (190, legend_y), 0.48, WHITE, 1)
        draw_text(frame, "OPEN PALM: FREEZE", (430, legend_y), 0.48, WHITE, 1)
        hand_col = GREEN if self.hand_seen else MUTED
        draw_text(frame, "HAND: " + self.hand_state, (w - 260, legend_y), 0.48, hand_col, 1)

        if self.light == "RED" and self.red_violations:
            draw_text(frame, "MOVEMENT DETECTED", (w // 2, 208), 0.9, RED, 3, center=True)

    # -------------------------- frame update --------------------------
    def update(self, frame, dt):
        if self.finished:
            return LOSE
        dt = max(0.0, min(float(dt), 0.05))
        self.elapsed += dt
        self.anim_time += dt
        if self.elapsed >= self.time_limit:
            self.finished = True
            self.result_reason = "TIME UP"
            self.stop()
            return LOSE

        if self.world_x >= COURSE_LENGTH:
            self.finished = True
            self.animation = "win"
            self.stop()
            return WIN

        if self.elapsed - self.light_started >= self.light_duration:
            self._change_light()

        is_fist, is_open, jump_requested, center = self._read_hand(frame, dt)
        if self.light == "RED":
            if self._check_red_light(is_open, center):
                self.finished = True
                self.animation = "lose"
                self.stop()
                self._draw_scene(frame)
                draw_text(frame, "GAME OVER", (config.W // 2, config.H // 2), 2.2, RED, 5, center=True)
                return LOSE
            # Character remains stationary during red, regardless of gesture.
            is_fist = False
            jump_requested = False

        if self._update_physics(dt, is_fist, jump_requested):
            self.finished = True
            self.animation = "lose"
            self.stop()
            self._draw_scene(frame)
            draw_text(frame, "GAME OVER", (config.W // 2, config.H // 2), 2.2, RED, 5, center=True)
            return LOSE

        # Smooth camera follow; character stays left of center as the course scrolls.
        target_camera = max(0.0, self.world_x - config.W * 0.34)
        self.camera_x += (target_camera - self.camera_x) * min(1.0, dt * 5.5)

        if self.world_x >= COURSE_LENGTH:
            self.finished = True
            self.animation = "win"
            self.stop()
            self._draw_scene(frame)
            draw_text(frame, "YOU SURVIVED", (config.W // 2, config.H // 2), 2.0, GREEN, 5, center=True)
            return WIN

        self._draw_scene(frame)
        return RUNNING

    def _draw_scene(self, frame):
        h, w = frame.shape[:2]
        self._draw_background(frame, w, h)
        ground_y = h - 132
        self._draw_start_finish(frame, ground_y)
        self._draw_obstacles(frame, ground_y)
        player_screen_x = int(self.world_x - self.camera_x)
        self._draw_character(frame, player_screen_x, ground_y)
        self._draw_stage_hud(frame)
