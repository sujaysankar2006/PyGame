import os
os.environ["SDL_VIDEODRIVER"] = "dummy"  # headless pygame for Streamlit

import streamlit as st
import pygame
import numpy as np
import random
from dataclasses import dataclass, field

# -----------------------------
# Config
# -----------------------------
W, H = 420, 720
LANES_X = [90, 210, 330]  # x centers of 3 lanes
GROUND_Y = H - 110
PLAYER_W, PLAYER_H = 46, 64
OB_W, OB_H = 60, 60
COIN_R = 12
BG_COLOR = (15, 16, 20)
LANE_COLOR = (40, 42, 50)
GRID_COLOR = (35, 35, 40)
PLAYER_COLOR = (30, 144, 255)
OB_COLOR = (220, 20, 60)
COIN_COLOR = (252, 220, 50)
TEXT_COLOR = (230, 230, 235)

# Physics
GRAVITY = 1.2
JUMP_VEL = -18

@dataclass
class RunnerGame:
    rng: random.Random = field(default_factory=lambda: random.Random())
    speed: float = 7.0
    tick: int = 0
    score: int = 0
    coins: int = 0
    best: int = 0
    lane: int = 1  # 0,1,2
    vy: float = 0.0
    y: float = GROUND_Y
    obstacles: list = field(default_factory=list)  # list of dicts: {"lane":int, "y":float, "type":"ob"|"coin"}
    game_over: bool = False

    def reset(self):
        self.speed = 7.0
        self.tick = 0
        self.score = 0
        self.coins = 0
        self.lane = 1
        self.vy = 0.0
        self.y = GROUND_Y
        self.obstacles = []
        self.game_over = False

    # --- Player actions ---
    def move_left(self):
        if not self.game_over and self.lane > 0:
            self.lane -= 1

    def move_right(self):
        if not self.game_over and self.lane < 2:
            self.lane += 1

    def jump(self):
        if not self.game_over and abs(self.y - GROUND_Y) < 1e-3:
            self.vy = JUMP_VEL

    # --- Spawning ---
    def maybe_spawn(self):
        # Spawn obstacles/coins with some randomness
        if self.tick % 12 == 0:
            # 60% chance obstacle, 40% chance coin
            if self.rng.random() < 0.6:
                lanes = list(range(3))
                self.rng.shuffle(lanes)
                n_obs = 1 if self.rng.random() < 0.75 else 2  # sometimes two obstacles
                for i in range(n_obs):
                    self.obstacles.append({"lane": lanes[i], "y": -80, "type": "ob"})
            else:
                self.obstacles.append({"lane": self.rng.randrange(3), "y": -80, "type": "coin"})

    # --- Update game physics and rules ---
    def step(self):
        if self.game_over:
            return
        self.tick += 1
        self.maybe_spawn()

        # increase speed slowly
        if self.tick % 180 == 0:
            self.speed = min(self.speed + 0.6, 18)

        # update player vertical
        self.vy += GRAVITY
        self.y += self.vy
        if self.y > GROUND_Y:
            self.y = GROUND_Y
            self.vy = 0

        # move obstacles downward
        for obj in self.obstacles:
            obj["y"] += self.speed

        # remove passed objects & update score
        kept = []
        for obj in self.obstacles:
            if obj["y"] > H + 80:
                # passed safely
                if obj["type"] == "ob":
                    self.score += 10
                kept.append(None)  # drop
            else:
                kept.append(obj)
        self.obstacles = [o for o in kept if o]

        # collision & coin collection
        px = LANES_X[self.lane]
        player_rect = pygame.Rect(px - PLAYER_W//2, int(self.y) - PLAYER_H, PLAYER_W, PLAYER_H)
        to_keep = []
        for obj in self.obstacles:
            if obj["type"] == "ob":
                ox = LANES_X[obj["lane"]]
                ob_rect = pygame.Rect(ox - OB_W//2, int(obj["y"]) - OB_H//2, OB_W, OB_H)
                if player_rect.colliderect(ob_rect) and (self.y >= GROUND_Y - 8):
                    self.game_over = True
                    self.best = max(self.best, self.score)
                    continue
            else:  # coin
                cx = LANES_X[obj["lane"]]
                coin_rect = pygame.Rect(cx - COIN_R, int(obj["y"]) - COIN_R, COIN_R*2, COIN_R*2)
                if player_rect.colliderect(coin_rect):
                    self.coins += 1
                    self.score += 5
                    continue
            to_keep.append(obj)
        self.obstacles = to_keep

    # --- Render to numpy frame ---
    def render(self):
        surf = pygame.Surface((W, H))
        surf.fill(BG_COLOR)

        # scrolling background stripes
        stripe_h = 40
        offset = (self.tick * int(self.speed)) % (stripe_h * 2)
        for y in range(-offset, H, stripe_h * 2):
            pygame.draw.rect(surf, (22, 24, 30), (0, y, W, stripe_h))

        # lane dividers
        for x in LANES_X:
            pygame.draw.line(surf, LANE_COLOR, (x, 0), (x, H), width=2)

        # ground line
        pygame.draw.line(surf, GRID_COLOR, (0, GROUND_Y+2), (W, GROUND_Y+2), width=3)

        # obstacles & coins
        for obj in self.obstacles:
            x = LANES_X[obj["lane"]]
            if obj["type"] == "ob":
                pygame.draw.rect(surf, OB_COLOR, (x - OB_W//2, int(obj["y"]) - OB_H//2, OB_W, OB_H), border_radius=8)
            else:
                pygame.draw.circle(surf, COIN_COLOR, (x, int(obj["y"])), COIN_R)

        # player
        px = LANES_X[self.lane]
        pygame.draw.rect(surf, PLAYER_COLOR, (px - PLAYER_W//2, int(self.y) - PLAYER_H, PLAYER_W, PLAYER_H), border_radius=10)

        # HUD
        font = pygame.font.SysFont(None, 24)
        hud = font.render(f"Score: {self.score}   Coins: {self.coins}   Speed: {self.speed:.1f}   Best: {self.best}", True, TEXT_COLOR)
        surf.blit(hud, (12, 10))
        if self.game_over:
            big = pygame.font.SysFont(None, 58)
            over = big.render("GAME OVER", True, (245, 80, 80))
            surf.blit(over, (W//2 - over.get_width()//2, H//2 - 40))
            tip = font.render("Press Reset or Step to restart.", True, TEXT_COLOR)
            surf.blit(tip, (W//2 - tip.get_width()//2, H//2 + 10))

        arr = pygame.surfarray.array3d(surf)
        frame = np.transpose(arr, (1, 0, 2))
        return frame

# -----------------------------
# Streamlit App
# -----------------------------
pygame.init()
st.set_page_config(page_title="2D Endless Runner (Streamlit + Pygame)", page_icon="🏃", layout="centered")

st.title("🏃 2D Endless Runner — Subway-Style")
st.caption("Move left/right and jump to dodge obstacles, collect coins, and survive! Works in Streamlit with Pygame rendering.")

if "runner" not in st.session_state:
    st.session_state.runner = RunnerGame()

game: RunnerGame = st.session_state.runner

# Sidebar controls
with st.sidebar:
    st.header("Controls")
    if st.button("🔄 Reset Game"):
        game.reset()
    speed = st.slider("Base Speed", 4.0, 14.0, value=game.speed, step=0.5)
    game.speed = speed
    st.markdown("**Tips**: Jump over red obstacles; grab yellow coins for +5!")

# Show frame
frame = game.render()
st.image(frame, use_column_width=True)

# Action buttons
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    if st.button("⬅️ Left", use_container_width=True):
        game.move_left()
with c2:
    if st.button("⤴️ Jump", use_container_width=True):
        game.jump()
with c3:
    if st.button("➡️ Right", use_container_width=True):
        game.move_right()
with c4:
    if st.button("⏭ Next Frame", use_container_width=True):
        if game.game_over:
            game.reset()
        game.step()
        st.rerun()
with c5:
    if st.button("⏩ +10 Frames", use_container_width=True):
        if game.game_over:
            game.reset()
        for _ in range(10):
            game.step()
        st.rerun()

st.divider()

# Optional: simple heuristic agent (choose safe lane)
if st.toggle("🤖 Auto-Player (heuristic)", value=False):
    # run a few frames automatically choosing lane with no imminent obstacle
    def safe_lane(current_lane):
        lanes = [0,1,2]
        # check obstacles within next 160px in each lane
        danger = {l: False for l in lanes}
        for obj in game.obstacles:
            if obj["type"] == "ob" and (H - 160) < obj["y"] < H - 40:
                danger[obj["lane"]] = True
        choices = [l for l in lanes if not danger[l]] or [current_lane]
        target = min(choices, key=lambda l: abs(l - current_lane))
        return target

    for _ in range(5):  # advance 5 frames per click
        target = safe_lane(game.lane)
        if target < game.lane:
            game.move_left()
        elif target > game.lane:
            game.move_right()
        if game.rng.random() < 0.15:
            game.jump()
        game.step()
    st.toast("Auto-Player advanced 5 frames")
    st.rerun()

st.caption("Save this as app.py, then run: `pip install streamlit pygame numpy` and `streamlit run app.py`.")
