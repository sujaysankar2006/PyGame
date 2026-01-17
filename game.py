import os
os.environ["SDL_VIDEODRIVER"] = "dummy"  # headless pygame for Streamlit

import streamlit as st
import numpy as np
import pygame
import random
from dataclasses import dataclass, field

# -----------------------------
# Config
# -----------------------------
GRID_W, GRID_H = 12, 12
CELL = 28
SURF_W, SURF_H = GRID_W * CELL, GRID_H * CELL
ACTIONS = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}  # Up, Down, Left, Right
ACTION_NAMES = {0: "⬆️ Up", 1: "⬇️ Down", 2: "⬅️ Left", 3: "➡️ Right"}

PLAYER_COLOR = (30, 144, 255)
ENEMY_COLOR = (220, 20, 60)
GOAL_COLOR = (60, 179, 113)
WALL_COLOR = (120, 120, 120)
GRID_COLOR = (35, 35, 40)
BG_COLOR = (18, 18, 20)

# Rewards for RL
REWARD_STEP = -0.01
REWARD_GOAL = 1.0
REWARD_HIT = -1.0

# -----------------------------
# Simple Grid Game Environment
# -----------------------------
@dataclass
class GridEnv:
    width: int = GRID_W
    height: int = GRID_H
    num_walls: int = 20
    rng: random.Random = field(default_factory=lambda: random.Random(42))

    def __post_init__(self):
        self.reset()

    def reset(self):
        # Create empty grid
        self.walls = set()
        # place random walls
        while len(self.walls) < self.num_walls:
            x = self.rng.randrange(self.width)
            y = self.rng.randrange(self.height)
            if (x, y) not in {(0, 0), (self.width-1, self.height-1)}:
                self.walls.add((x, y))

        self.player = [0, 0]
        self.goal = [self.width - 1, self.height - 1]
        # enemy starts near center
        self.enemy = [self.width // 2, self.height // 2]
        self.done = False
        self.ticks = 0
        return self._state()

    def _state(self):
        # Compact discrete state: positions + enemy
        return (self.player[0], self.player[1], self.enemy[0], self.enemy[1])

    def _valid(self, x, y):
        return 0 <= x < self.width and 0 <= y < self.height and (x, y) not in self.walls

    def step(self, action):
        if self.done:
            return self._state(), 0.0, True, {}

        dx, dy = ACTIONS[action]
        nx, ny = self.player[0] + dx, self.player[1] + dy
        if self._valid(nx, ny):
            self.player = [nx, ny]

        # enemy chases with a tiny bit of randomness (this is the "environment AI")
        ex, ey = self.enemy
        choices = []
        if self.player[0] < ex: choices.append((-1, 0))
        if self.player[0] > ex: choices.append((1, 0))
        if self.player[1] < ey: choices.append((0, -1))
        if self.player[1] > ey: choices.append((0, 1))
        if not choices:
            choices = [(0, 0)]
        # add some randomness
        if self.rng.random() < 0.2:
            choices.append(self.rng.choice(list(ACTIONS.values())))
        cdx, cdy = self.rng.choice(choices)
        enx, eny = ex + cdx, ey + cdy
        if self._valid(enx, eny):
            self.enemy = [enx, eny]

        self.ticks += 1
        reward = REWARD_STEP
        if self.player == self.goal:
            reward = REWARD_GOAL
            self.done = True
        elif self.player == self.enemy:
            reward = REWARD_HIT
            self.done = True
        elif self.ticks >= 400:
            self.done = True
        return self._state(), reward, self.done, {}

    def render(self):
        # Pygame surface rendering to numpy
        surf = pygame.Surface((SURF_W, SURF_H))
        surf.fill(BG_COLOR)
        # grid
        for x in range(self.width + 1):
            pygame.draw.line(surf, GRID_COLOR, (x * CELL, 0), (x * CELL, SURF_H))
        for y in range(self.height + 1):
            pygame.draw.line(surf, GRID_COLOR, (0, y * CELL), (SURF_W, y * CELL))
        # walls
        for (wx, wy) in self.walls:
            pygame.draw.rect(surf, WALL_COLOR, (wx * CELL + 1, wy * CELL + 1, CELL - 2, CELL - 2), border_radius=6)
        # goal
        pygame.draw.rect(surf, GOAL_COLOR, (self.goal[0] * CELL + 2, self.goal[1] * CELL + 2, CELL - 4, CELL - 4), border_radius=6)
        # enemy
        pygame.draw.rect(surf, ENEMY_COLOR, (self.enemy[0] * CELL + 4, self.enemy[1] * CELL + 4, CELL - 8, CELL - 8), border_radius=6)
        # player
        pygame.draw.rect(surf, PLAYER_COLOR, (self.player[0] * CELL + 6, self.player[1] * CELL + 6, CELL - 12, CELL - 12), border_radius=6)

        arr = pygame.surfarray.array3d(surf)
        frame = np.transpose(arr, (1, 0, 2))  # (H, W, 3)
        return frame

# -----------------------------
# Tiny Q-Learning Agent (AI/ML)
# -----------------------------
@dataclass
class QAgent:
    alpha: float = 0.2
    gamma: float = 0.95
    epsilon: float = 0.15
    q: dict = field(default_factory=dict)  # key: (state, action) -> value

    def policy(self, state):
        # epsilon-greedy
        if random.random() < self.epsilon:
            return random.choice(list(ACTIONS.keys()))
        return self.best_action(state)

    def best_action(self, state):
        qs = [self.q.get((state, a), 0.0) for a in ACTIONS]
        # tie-break randomly among max actions
        maxq = max(qs)
        best = [a for a, qv in enumerate(qs) if qv == maxq]
        return random.choice(best)

    def learn(self, s, a, r, s2, done):
        old = self.q.get((s, a), 0.0)
        next_best = 0.0 if done else max(self.q.get((s2, a2), 0.0) for a2 in ACTIONS)
        new = old + self.alpha * (r + self.gamma * next_best - old)
        self.q[(s, a)] = new

# -----------------------------
# Streamlit App
# -----------------------------
pygame.init()
st.set_page_config(page_title="Pygame in Streamlit + Q-Learning", page_icon="🎮", layout="centered")

st.title("🎮 Pygame in Streamlit + Q-Learning (AI/ML)")
st.caption("Use the buttons to move. Train the AI to solve the maze while dodging the enemy.")

# Session state
if "env" not in st.session_state:
    st.session_state.env = GridEnv()
if "agent" not in st.session_state:
    st.session_state.agent = QAgent()
if "last_reward" not in st.session_state:
    st.session_state.last_reward = 0.0
if "human_mode" not in st.session_state:
    st.session_state.human_mode = True

env: GridEnv = st.session_state.env
agent: QAgent = st.session_state.agent

# Sidebar controls
with st.sidebar:
    st.header("Controls")
    colA, colB = st.columns(2)
    with colA:
        if st.button("🔄 Reset Env"):
            env.reset()
            st.session_state.last_reward = 0.0
    with colB:
        if st.button("🧠 Reset Agent"):
            st.session_state.agent = QAgent()
            agent = st.session_state.agent

    st.toggle("Human controls", value=st.session_state.human_mode, key="human_mode")

    episodes = st.number_input("Train episodes", min_value=1, max_value=5000, value=200, step=50)
    if st.button("🏋️ Train AI"):
        total = 0.0
        for _ in range(int(episodes)):
            s = env.reset()
            for t in range(300):
                a = agent.policy(s)
                s2, r, done, _ = env.step(a)
                agent.learn(s, a, r, s2, done)
                s = s2
                total += r
                if done:
                    break
        st.success(f"Training complete over {episodes} episodes. Avg reward ≈ {total/max(1,episodes):.3f}")

# Main view
frame = env.render()
st.image(frame, caption=f"Reward: {st.session_state.last_reward:+.2f} | Player {env.player} | Enemy {env.enemy}", use_column_width=True)

# Action buttons
btn_cols = st.columns(3)

# Up
with btn_cols[1]:
    if st.button("⬆️ Up", use_container_width=True):
        s = env._state()
        s2, r, done, _ = env.step(0)
        if not st.session_state.human_mode:
            agent.learn(s, 0, r, s2, done)
        st.session_state.last_reward = r
        if done:
            st.toast("Episode finished. Resetting.")
            env.reset()
        st.rerun()

left_col, mid_col, right_col = st.columns(3)
# Left
with left_col:
    if st.button("⬅️ Left", use_container_width=True):
        s = env._state()
        s2, r, done, _ = env.step(2)
        if not st.session_state.human_mode:
            agent.learn(s, 2, r, s2, done)
        st.session_state.last_reward = r
        if done:
            st.toast("Episode finished. Resetting.")
            env.reset()
        st.rerun()
# Down
with mid_col:
    if st.button("⬇️ Down", use_container_width=True):
        s = env._state()
        s2, r, done, _ = env.step(1)
        if not st.session_state.human_mode:
            agent.learn(s, 1, r, s2, done)
        st.session_state.last_reward = r
        if done:
            st.toast("Episode finished. Resetting.")
            env.reset()
        st.rerun()
# Right
with right_col:
    if st.button("➡️ Right", use_container_width=True):
        s = env._state()
        s2, r, done, _ = env.step(3)
        if not st.session_state.human_mode:
            agent.learn(s, 3, r, s2, done)
        st.session_state.last_reward = r
        if done:
            st.toast("Episode finished. Resetting.")
            env.reset()
        st.rerun()

st.divider()

# Let the agent play one move at a time for demonstration
col1, col2, col3 = st.columns(3)
with col2:
    if st.button("🤖 Agent Move", use_container_width=True):
        s = env._state()
        a = agent.best_action(s)
        s2, r, done, _ = env.step(a)
        agent.learn(s, a, r, s2, done)
        st.session_state.last_reward = r
        if done:
            st.toast("Agent episode finished. Resetting.")
            env.reset()
        st.rerun()

st.caption("Tip: Click 🏋️ Train AI to learn a Q-table, then press 🤖 Agent Move repeatedly to watch it play.")
