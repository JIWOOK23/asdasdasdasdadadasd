import random
from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler

import json
from dataclasses import asdict
import os
import time
from config import *


if torch.cuda.is_available():
    try:
        torch.set_float32_matmul_precision('high')
    except Exception:
        pass

# Training/Model config - Optimized for RTX 4060
REPLAY_CAP = TRAINING_CONFIG["replay_capacity"]
MODEL_HIDDEN_SIZES = MODEL_CONFIG["hidden_sizes"]
DEFAULT_BATCH_SIZE = TRAINING_CONFIG["batch_size"]
TRAIN_UPDATES_PER_ROLLOUT = TRAINING_CONFIG["train_updates_per_rollout"]
STATE_DIM = 27
ACTION_DIM = 20
TARGET_TAU = TRAINING_CONFIG["target_tau"]


class DiceRule(Enum):
    ONE = 0
    TWO = 1
    THREE = 2
    FOUR = 3
    FIVE = 4
    SIX = 5
    CHOICE = 6
    FOUR_OF_A_KIND = 7
    FULL_HOUSE = 8
    SMALL_STRAIGHT = 9
    LARGE_STRAIGHT = 10
    YACHT = 11


@dataclass
class Bid:
    group: str
    amount: int


@dataclass
class DicePut:
    rule: DiceRule
    dice: list[int]
    score: int

@dataclass
class StrategyProfile:
    name: str
    upper_weight: float
    combo_weight: float
    straight_weight: float
    four_kind_weight: float
    yacht_weight: float
    tempo_weight: float
    risk_weight: float
    bid_aggressiveness: float
    noise_level: float


@dataclass
class OpponentProfile:
    name: str
    upper_weight: float
    combo_weight: float
    straight_weight: float
    four_kind_weight: float
    aggressiveness: float
    bluffiness: float
    noise: int


class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.states = torch.empty((capacity, state_dim), dtype=torch.float32, device=device)
        self.actions = torch.empty((capacity,), dtype=torch.long, device=device)
        self.rewards = torch.empty((capacity,), dtype=torch.float32, device=device)
        self.next_states = torch.empty((capacity, state_dim), dtype=torch.float32, device=device)
        self.dones = torch.empty((capacity,), dtype=torch.float32, device=device)
        # Simple priority weights for faster learning
        self.priorities = torch.ones((capacity,), dtype=torch.float32, device=device)
        self.size = 0
        self.ptr = 0
        self.alpha = 0.6  # Priority exponent
        self.beta = 0.4   # Importance sampling

    def add_batch(self, states_np: np.ndarray, actions_list: list[int], rewards_list: list[float], next_states_np: np.ndarray, dones_list: list[int]):
        n = len(actions_list)
        if n == 0:
            return
        idxs = (torch.arange(n, device=self.device) + self.ptr) % self.capacity
        
        states_t = torch.from_numpy(states_np).to(self.device)
        next_states_t = torch.from_numpy(next_states_np).to(self.device)
        actions_t = torch.tensor(actions_list, dtype=torch.long, device=self.device)
        rewards_t = torch.tensor(rewards_list, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(dones_list, dtype=torch.float32, device=self.device)
        
        self.states.index_copy_(0, idxs, states_t)
        self.actions.index_copy_(0, idxs, actions_t)
        self.rewards.index_copy_(0, idxs, rewards_t)
        self.next_states.index_copy_(0, idxs, next_states_t)
        self.dones.index_copy_(0, idxs, dones_t)
        
        # Set high priority for new experiences
        max_priority = self.priorities[:self.size].max() if self.size > 0 else 1.0
        self.priorities.index_fill_(0, idxs, max_priority)
        
        self.ptr = int((self.ptr + n) % self.capacity)
        self.size = int(min(self.capacity, self.size + n))

    def can_sample(self, batch_size: int) -> bool:
        return self.size >= batch_size

    def sample(self, batch_size: int):
        # Prioritized sampling for faster learning
        probs = self.priorities[:self.size] ** self.alpha
        probs = probs / probs.sum()
        
        idx = torch.multinomial(probs, batch_size, replacement=True)
        
        # Importance sampling weights
        weights = (self.size * probs[idx]) ** (-self.beta)
        weights = weights / weights.max()
        
        return (
            self.states.index_select(0, idx),
            self.actions.index_select(0, idx),
            self.rewards.index_select(0, idx),
            self.next_states.index_select(0, idx),
            self.dones.index_select(0, idx),
            weights,
            idx
        )
    
    def update_priorities(self, indices, td_errors):
        priorities = torch.abs(td_errors) + 1e-6
        self.priorities.index_copy_(0, indices, priorities)


class GameState:
    def __init__(self):
        self.dice: list[int] = []
        self.rule_score: list[int | None] = [None] * 12
        self.bid_score = 0
        self.turn = 0
        self.opp_bid_history = []
        self.cumulative_potential = 0

    def get_total_score(self) -> int:
        basic = sum(score for score in self.rule_score[0:6] if score is not None)
        bonus = 35000 if basic >= 63000 else 0
        combination = sum(score for score in self.rule_score[6:12] if score is not None)
        return basic + bonus + combination + self.bid_score

    def is_rule_used(self, rule: DiceRule) -> bool:
        return self.rule_score[rule.value] is not None

    def bid(self, is_successful: bool, amount: int):
        self.bid_score += -amount if is_successful else amount

    def add_dice(self, new_dice: list[int]):
        self.dice.extend(new_dice)

    def use_dice(self, new_put: DicePut):
        for d in new_put.dice:
            if d in self.dice:
                self.dice.remove(d)
        self.rule_score[new_put.rule.value] = new_put.score

    def calculate_score(self, rule: DiceRule, dice: list[int]) -> int:
        counts = Counter(dice)
        dice_sum = sum(dice)
        s = set(dice)
        if rule.value < 6:
            return counts[rule.value + 1] * 1000
        if rule == DiceRule.CHOICE:
            return dice_sum * 1000
        if rule == DiceRule.FOUR_OF_A_KIND:
            return dice_sum * 1000 if any(v >= 4 for v in counts.values()) else 0
        if rule == DiceRule.FULL_HOUSE:
            return dice_sum * 1000 if sorted(counts.values()) in [[2, 3], [5]] else 0
        if rule == DiceRule.SMALL_STRAIGHT:
            straights = [{1, 2, 3, 4}, {2, 3, 4, 5}, {3, 4, 5, 6}]
            return 15000 if any(st.issubset(s) for st in straights) else 0
        if rule == DiceRule.LARGE_STRAIGHT:
            straights = [{1, 2, 3, 4, 5}, {2, 3, 4, 5, 6}]
            return 30000 if any(st.issubset(s) for st in straights) else 0
        if rule == DiceRule.YACHT:
            return 50000 if any(v == 5 for v in counts.values()) else 0
        return 0


class DQN(nn.Module):
    def __init__(self, state_size: int, action_size: int, hidden_sizes: list[int] | None = None):
        super().__init__()
        hidden = hidden_sizes if hidden_sizes is not None else [256, 256, 256]
        
        # Optimized feature extraction with residual connections
        self.input_layer = nn.Linear(state_size, hidden[0])
        self.input_norm = nn.LayerNorm(hidden[0])
        
        # Residual blocks for better gradient flow
        self.blocks = nn.ModuleList()
        for i in range(len(hidden) - 1):
            block = nn.Sequential(
                nn.Linear(hidden[i], hidden[i+1]),
                nn.LayerNorm(hidden[i+1]),
                nn.ReLU(),
                nn.Dropout(0.05)  # Reduced dropout for faster learning
            )
            self.blocks.append(block)
        
        # Dueling heads with batch normalization for stability
        head_dim = max(128, hidden[-1] // 2)  # Larger heads for better representation
        self.value_head = nn.Sequential(
            nn.Linear(hidden[-1], head_dim),
            nn.LayerNorm(head_dim),
            nn.ReLU(),
            nn.Linear(head_dim, 1),
        )
        self.adv_head = nn.Sequential(
            nn.Linear(hidden[-1], head_dim),
            nn.LayerNorm(head_dim),
            nn.ReLU(),
            nn.Linear(head_dim, action_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input processing
        h = torch.relu(self.input_norm(self.input_layer(x)))
        
        # Sequential blocks (no residual connections for simplicity)
        for block in self.blocks:
            h = block(h)
        
        # Dueling architecture with improved advantage normalization
        v = self.value_head(h)
        a = self.adv_head(h)
        
        # Improved dueling formula for faster learning
        q = v + (a - a.mean(dim=1, keepdim=True))
        return q


class Game:
    def __init__(
        self,
        device: torch.device | None = None,
        shared_model: nn.Module | None = None,
        shared_target_model: nn.Module | None = None,
        shared_optimizer: optim.Optimizer | None = None,
        shared_scaler: GradScaler | None = None,
        shared_replay: ReplayBuffer | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ):
        self.my_state = GameState()
        self.opp_state = GameState()
        # Device 선택
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 현재 라운드 주사위 저장
        self.cur_dice_a: list[int] | None = None
        self.cur_dice_b: list[int] | None = None
        self.model = shared_model if shared_model is not None else DQN(STATE_DIM, ACTION_DIM, hidden_sizes=MODEL_HIDDEN_SIZES).to(self.device)
        # Double DQN: target network
        if shared_target_model is not None:
            self.target_model = shared_target_model
        else:
            self.target_model = DQN(STATE_DIM, ACTION_DIM, hidden_sizes=MODEL_HIDDEN_SIZES).to(self.device)
            self.target_model.load_state_dict(self.model.state_dict())
        self.replay = shared_replay if shared_replay is not None else ReplayBuffer(REPLAY_CAP, STATE_DIM, self.device)
        self.optimizer = shared_optimizer if shared_optimizer is not None else optim.AdamW(self.model.parameters(), lr=0.003, weight_decay=1e-4)
        self.gamma = 0.95  # Lower for faster learning
        self.epsilon = 0.8  # Start lower for faster exploitation
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.998  # Faster decay for quicker convergence
        self.batch_size = batch_size
        # AMP
        self.use_amp = self.device.type == "cuda"
        self.scaler = shared_scaler if shared_scaler is not None else GradScaler(device=self.device.type if self.use_amp else "cpu", enabled=self.use_amp)
        # 전략 프로필
        self.strategies: list[StrategyProfile] = [
            StrategyProfile("UpperRush", upper_weight=1.4, combo_weight=0.6, straight_weight=0.6,
                             four_kind_weight=0.4, yacht_weight=0.3, tempo_weight=1.1,
                             risk_weight=0.3, bid_aggressiveness=0.9, noise_level=150),
            StrategyProfile("ComboChaser", upper_weight=0.7, combo_weight=1.3, straight_weight=1.0,
                             four_kind_weight=1.2, yacht_weight=1.1, tempo_weight=0.7,
                             risk_weight=0.6, bid_aggressiveness=1.1, noise_level=200),
            StrategyProfile("Balanced", upper_weight=1.0, combo_weight=1.0, straight_weight=1.0,
                             four_kind_weight=1.0, yacht_weight=0.9, tempo_weight=1.0,
                             risk_weight=0.5, bid_aggressiveness=1.0, noise_level=120),
            StrategyProfile("StraightFocus", upper_weight=0.6, combo_weight=0.9, straight_weight=1.6,
                             four_kind_weight=0.5, yacht_weight=0.6, tempo_weight=0.9,
                             risk_weight=0.4, bid_aggressiveness=0.95, noise_level=150),
        ]
        self.current_strategy: StrategyProfile = random.choice(self.strategies)
        # 상대 프로필/유형
        self.opp_profiles: list[OpponentProfile] = [
            OpponentProfile("Aggressive", upper_weight=1.2, combo_weight=0.8, straight_weight=0.7,
                            four_kind_weight=1.0, aggressiveness=1.2, bluffiness=0.3, noise=100),
            OpponentProfile("Balanced", upper_weight=1.0, combo_weight=1.0, straight_weight=1.0,
                            four_kind_weight=1.0, aggressiveness=1.0, bluffiness=0.5, noise=120),
            OpponentProfile("Defensive", upper_weight=0.8, combo_weight=1.2, straight_weight=1.1,
                            four_kind_weight=0.9, aggressiveness=0.8, bluffiness=0.7, noise=150),
        ]
        self.opp_profile = random.choice(self.opp_profiles)
        self.opp_type: str = random.choice(["A", "B", "Profile"])  # A: 점수차 기반, B: 스트레이트 우선, Profile: 가중치 기반
        self.opp_last_bid: int = 0

    def simple_potential(self, dice: list[int], state_for_rules: GameState) -> int:
        counts = Counter(dice)
        s = set(dice)
        pot = 0
        # 포카드/풀하우스/스트레이트
        if any(c >= 4 for c in counts.values()):
            pot += sum(dice) * 1000 + 25000
        if sorted(counts.values()) in ([2, 3], [5]):
            pot += sum(dice) * 1000
        if any(st.issubset(s) for st in ({1, 2, 3, 4}, {2, 3, 4, 5}, {3, 4, 5, 6})):
            pot += 15000
        if any(st.issubset(s) for st in ({1, 2, 3, 4, 5}, {2, 3, 4, 5, 6})):
            pot += 30000
        # 상단 시너지
        for face in range(1, 7):
            if not state_for_rules.is_rule_used(DiceRule(face - 1)):
                pot += counts[face] * face * 300
        # 합 보정
        pot += sum(dice) * 100
        return pot

    def maybe_switch_strategy(self):
        # 턴, 상단 보너스 진행도, 점수차에 따라 전략 전환 가능
        turn = self.my_state.turn
        upper_basic = sum(s for s in self.my_state.rule_score[0:6] if s is not None)
        remaining_upper = sum(1 for i in range(6) if self.my_state.rule_score[i] is None)
        upper_need = max(0, 63000 - upper_basic)
        upper_pressure = (upper_need / max(1, remaining_upper)) if remaining_upper > 0 else 0
        lead = self.my_state.get_total_score() - self.opp_state.get_total_score()

        # 기본 전환 확률
        switch_prob = 0.05
        if turn <= 3 and upper_pressure > 8000:
            self.current_strategy = self.strategies[0]  # UpperRush
            return
        if turn >= 8 and lead < 0:
            self.current_strategy = self.strategies[1]  # ComboChaser
            return
        # 확률적 전환
        if random.random() < switch_prob:
            self.current_strategy = random.choice(self.strategies)

    def maybe_switch_opp_profile(self):
        # 소확률로 상대 프로필 전환
        if random.random() < 0.07:
            self.opp_profile = random.choice(self.opp_profiles)

    def get_state(self):
        dice_counts = [self.my_state.dice.count(i) for i in range(1, 7)]
        used_rules = [1 if self.my_state.is_rule_used(DiceRule(i)) else 0 for i in range(12)]
        
        # Normalized features for better learning
        bid_norm = np.tanh(self.my_state.bid_score / 50000.0)  # Tanh normalization
        turn_norm = self.my_state.turn / 12.0  # 0-11 -> 0-1
        pot_norm = np.tanh(self.my_state.cumulative_potential / 50000.0)
        
        # Strategy encoding (more compact)
        strat_features = [
            self.current_strategy.upper_weight / 2.0,
            self.current_strategy.combo_weight / 2.0,
            self.current_strategy.straight_weight / 2.0,
            self.current_strategy.tempo_weight / 2.0
        ]
        
        # Current round potential difference
        if self.cur_dice_a is not None and self.cur_dice_b is not None:
            pot_a = self.simple_potential(self.cur_dice_a, self.my_state)
            pot_b = self.simple_potential(self.cur_dice_b, self.my_state)
            pot_diff = np.tanh((pot_a - pot_b) / 20000.0)
        else:
            pot_diff = 0.0
            
        # Score difference feature
        score_diff = np.tanh((self.my_state.get_total_score() - self.opp_state.get_total_score()) / 50000.0)
        
        return np.array(
            dice_counts + used_rules + [bid_norm, turn_norm, pot_norm] + 
            strat_features + [pot_diff, score_diff], dtype=np.float32
        )

    def decode_action(self, action):
        group = "A" if action // 10 == 0 else "B"
        amount = (action % 10) * 500
        return group, amount

    def act(self, state, valid_actions=None):
        if random.random() < self.epsilon:
            if valid_actions is not None:
                return random.choice(valid_actions)
            return random.randrange(ACTION_DIM)
        
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        q_values = self.model(state_tensor)
        
        # Apply action masking if provided
        if valid_actions is not None:
            masked_q = torch.full_like(q_values, float('-inf'))
            masked_q[0, valid_actions] = q_values[0, valid_actions]
            return int(torch.argmax(masked_q, dim=1).item())
        
        return int(torch.argmax(q_values, dim=1).item())

    def evaluate_four_kind_potential(self, dice: list[int]) -> int:
        counts = Counter(dice)
        potential = 0
        for num, count in counts.items():
            if count >= 4:
                potential = max(potential, sum(dice) * 1000 + 25000)
            elif count == 3:
                potential = max(potential, (num * 4 + max(dice)) * 1000 + 15000)
            elif count == 2:
                potential = max(potential, (num * 4 + max(dice)) * 1000 + 8000)
        if self.my_state.get_total_score() < 63000:
            potential += int(15000 * (63000 - self.my_state.get_total_score()) / 63000)
        return int(potential)

    def opp_calculate_bid(self, dice_a: list[int], dice_b: list[int]) -> Bid:
        # 고도화된 그룹 잠재력 평가 기반 입찰 + 프로필 다양성
        profile = self.opp_profile
        def four_kind_potential_local(d, total_score):
            counts = Counter(d)
            potential = 0
            for num, count in counts.items():
                if count >= 4:
                    potential = max(potential, sum(d) * 1000 + 25000)
                elif count == 3:
                    potential = max(potential, (num * 4 + max(d)) * 1000 + 15000)
                elif count == 2:
                    potential = max(potential, (num * 4 + max(d)) * 1000 + 8000)
            if total_score < 63000:
                potential += int(15000 * (63000 - total_score) / 63000)
            return potential

        def straight_potential(d):
            s = set(d)
            small = any(st.issubset(s) for st in ({1, 2, 3, 4}, {2, 3, 4, 5}, {3, 4, 5, 6}))
            large = any(st.issubset(s) for st in ({1, 2, 3, 4, 5}, {2, 3, 4, 5, 6}))
            value = 0
            if small:
                value += 15000
            if large:
                value += 30000
            if not small and not large:
                if len(s) >= 4 and max(s) - min(s) <= 5:
                    value += 5000
            return value

        def full_house_potential(d):
            counts = Counter(d)
            values = sorted(counts.values(), reverse=True)
            if len(values) >= 2 and values[0] >= 3 and values[1] >= 2:
                return sum(d) * 1000
            if 3 in values:
                return 7000
            if values.count(2) >= 2:
                return 6000
            return 0

        def upper_synergy(d, state_for_rules: GameState):
            counts = Counter(d)
            score = 0
            for face in range(1, 7):
                if not state_for_rules.is_rule_used(DiceRule(face - 1)):
                    score += counts[face] * face * 300
            return score

        def evaluate_group_potential(d, state_for_rules: GameState):
            pot = 0
            pot += int(four_kind_potential_local(d, state_for_rules.get_total_score()) * profile.four_kind_weight)
            pot += int(straight_potential(d) * profile.straight_weight)
            pot += int(full_house_potential(d) * profile.combo_weight)
            pot += int(upper_synergy(d, state_for_rules) * profile.upper_weight)
            pot += sum(d) * 100
            return pot

        pot_a = evaluate_group_potential(dice_a, self.opp_state)
        pot_b = evaluate_group_potential(dice_b, self.opp_state)

        # Opponent type A: 점수차+합 차 기반 단순 휴리스틱
        if self.opp_type == "A":
            sum_a, sum_b = sum(dice_a), sum(dice_b)
            if sum_a >= sum_b:
                preferred_group = "A"
                my_val, opp_val = sum_a, sum_b
            else:
                preferred_group = "B"
                my_val, opp_val = sum_b, sum_a
            score_diff = self.opp_state.get_total_score() - self.my_state.get_total_score()
            diff = abs(my_val - opp_val)
            amount = max(0, int(score_diff / 10 + diff * 100))
            if amount <= self.opp_last_bid:
                amount = self.opp_last_bid + 1
            self.opp_last_bid = amount
            return Bid(preferred_group, min(5000, max(1000, amount)))

        # Opponent type B: 스트레이트/456 패턴 우선
        if self.opp_type == "B":
            def can_large(d):
                s = set(d)
                return {1,2,3,4,5}.issubset(s) or {2,3,4,5,6}.issubset(s)
            def cond_456(d):
                return sum(1 for x in d if x in (4,5,6)) >= 4
            # 그룹 선택: 합이 큰 쪽
            group = "A" if sum(dice_a) >= sum(dice_b) else "B"
            target = dice_a if group == "A" else dice_b
            strong = can_large(target) or cond_456(target)
            base = 2000 if strong else 100
            return Bid(group, base)

        # Default: profile 기반 확률적/가중치형
        if pot_a > pot_b:
            preferred_group = "A"
        elif pot_b > pot_a:
            preferred_group = "B"
        else:
            preferred_group = "A" if sum(dice_a) >= sum(dice_b) else "B"

        potential_diff = abs(pot_a - pot_b)
        opp_avg_bid = (
            sum(self.opp_state.opp_bid_history) / len(self.opp_state.opp_bid_history)
            if self.opp_state.opp_bid_history
            else 0
        )

        base = max(1000, int(potential_diff / 20))
        early_factor = 0.8 if self.my_state.turn < 4 else 1.0
        late_factor = 1.2 if self.my_state.turn >= 9 else 1.0
        adjustment = int(0.3 * opp_avg_bid)
        noise = random.randint(-profile.noise, profile.noise)

        amount = int(min(5000, max(1000, (base * early_factor * late_factor + adjustment + noise) * profile.aggressiveness)))

        # 블러핑: 차이가 작으면 반대 그룹 선택 가능성
        if potential_diff < 6000 and random.random() < (0.15 + profile.bluffiness):
            preferred_group = "B" if preferred_group == "A" else "A"

        return Bid(preferred_group, amount)

    def calculate_put(self) -> DicePut:
        dice = sorted(self.my_state.dice, reverse=True)
        counts = Counter(dice)

        def candidate_for_rule(rule: DiceRule):
            s = set(dice)
            if rule == DiceRule.YACHT:
                for num in range(6, 0, -1):
                    if counts[num] >= 5:
                        selected = [num] * 5
                        return DicePut(DiceRule.YACHT, selected, 50000)
                return None
            if rule == DiceRule.FOUR_OF_A_KIND:
                for num in range(6, 0, -1):
                    if counts[num] >= 4:
                        kicker = max([d for d in dice if d != num], default=num)
                        selected = [num] * 4 + [kicker]
                        return DicePut(DiceRule.FOUR_OF_A_KIND, selected, sum(selected) * 1000)
                return None
            if rule == DiceRule.FULL_HOUSE:
                triples = [n for n, c in counts.items() if c >= 3]
                pairs = [n for n, c in counts.items() if c >= 2 and n not in triples]
                if triples and pairs:
                    triple = max(triples)
                    pair = max(pairs)
                    selected = [triple] * 3 + [pair] * 2
                    return DicePut(DiceRule.FULL_HOUSE, selected, sum(selected) * 1000)
                return None
            if rule == DiceRule.LARGE_STRAIGHT:
                if {1, 2, 3, 4, 5}.issubset(s) or {2, 3, 4, 5, 6}.issubset(s):
                    seq = [1, 2, 3, 4, 5] if {1, 2, 3, 4, 5}.issubset(s) else [2, 3, 4, 5, 6]
                    return DicePut(DiceRule.LARGE_STRAIGHT, seq, 30000)
                return None
            if rule == DiceRule.SMALL_STRAIGHT:
                if {1, 2, 3, 4}.issubset(s) or {2, 3, 4, 5}.issubset(s) or {3, 4, 5, 6}.issubset(s):
                    if {1, 2, 3, 4}.issubset(s):
                        seq = [1, 2, 3, 4]
                    elif {2, 3, 4, 5}.issubset(s):
                        seq = [2, 3, 4, 5]
                    else:
                        seq = [3, 4, 5, 6]
                    selected = seq + [max(dice)]
                    return DicePut(DiceRule.SMALL_STRAIGHT, selected, 15000)
                return None
            if rule == DiceRule.CHOICE:
                selected = sorted(dice, reverse=True)[:5]
                return DicePut(DiceRule.CHOICE, selected, sum(selected) * 1000)
            if rule.value < 6:
                target = rule.value + 1
                count = counts[target]
                if count == 0:
                    # 해당 상단 칸을 희생 처리(점수 0)하되, 실제 가진 주사위 5개를 선택
                    selected = sorted(dice, reverse=True)[:5]
                    return DicePut(rule, selected, 0)
                selected = [target] * count + sorted([d for d in dice if d != target], reverse=True)[: 5 - count]
                score = count * target * 1000
                return DicePut(rule, selected, score)
            return None

        def opportunity_cost(selected):
            selected_counts = Counter(selected)
            penalty = 0
            for num, c in counts.items():
                if c >= 4 and selected_counts[num] > 0:
                    penalty += 4000 * selected_counts[num]
                elif c == 3 and selected_counts[num] > 0:
                    penalty += 2500 * selected_counts[num]
            return penalty

        def value_of_candidate(cand: DicePut) -> float:
            s = self.current_strategy
            val = cand.score
            # 상단 보너스 압박 반영
            if cand.rule.value < 6:
                upper_basic = sum(sc for sc in self.my_state.rule_score[0:6] if sc is not None)
                remaining = sum(1 for i in range(6) if self.my_state.rule_score[i] is None)
                need = max(0, 63000 - upper_basic)
                pressure = (need / max(1, remaining)) / 1000.0
                val += 800.0 * pressure * s.upper_weight
            # 조합 우선가치
            if cand.rule in (DiceRule.LARGE_STRAIGHT, DiceRule.YACHT):
                val += 8000 * (s.straight_weight if cand.rule == DiceRule.LARGE_STRAIGHT else s.yacht_weight)
            elif cand.rule in (DiceRule.FULL_HOUSE, DiceRule.FOUR_OF_A_KIND):
                val += 4000 * s.combo_weight
            # 남은 주사위 잠재력과 기회비용
            leftover = list(dice)
            for d in cand.dice:
                if d in leftover:
                    leftover.remove(d)
            val += 0.1 * self.evaluate_four_kind_potential(leftover) * s.four_kind_weight
            val -= opportunity_cost(cand.dice) * (0.8 + 0.4 * s.risk_weight)
            # 템포: 후반에 고점 노리기
            val += (self.my_state.turn / 11.0) * 500 * s.tempo_weight
            # 노이즈
            val += random.uniform(-1, 1) * s.noise_level
            return val

        candidates = []
        for rule in DiceRule:
            if not self.my_state.is_rule_used(rule):
                cand = candidate_for_rule(rule)
                if cand is not None:
                    candidates.append(cand)
        if not candidates:
            return DicePut(DiceRule.CHOICE, [], 0)
        best = max(candidates, key=value_of_candidate)
        return best

    def update_get(self, dice_a: list[int], dice_b: list[int], my_bid: Bid, opp_bid: Bid, my_group: str):
        # 라운드별 주사위는 누적하지 않고 교체
        if my_group == "A":
            self.my_state.dice = list(dice_a)
            self.opp_state.dice = list(dice_b)
        else:
            self.my_state.dice = list(dice_b)
            self.opp_state.dice = list(dice_a)
        self.my_state.bid(my_bid.group == my_group, my_bid.amount)
        opp_group = "B" if my_group == "A" else "A"
        self.opp_state.bid(opp_bid.group == opp_group, opp_bid.amount)
        # 각 관점에서 상대 입찰 기록 저장
        self.my_state.opp_bid_history.append(opp_bid.amount)
        self.opp_state.opp_bid_history.append(my_bid.amount)
        self.my_state.cumulative_potential += self.evaluate_four_kind_potential(
            self.my_state.dice
        )

    def update_put(self, put: DicePut):
        self.my_state.use_dice(put)

    def train_step(self):
        if not self.replay.can_sample(self.batch_size):
            return
        
        # Sample with priorities for faster learning
        states, actions, rewards, next_states, dones, weights, indices = self.replay.sample(self.batch_size)

        self.optimizer.zero_grad(set_to_none=True)

        with autocast(device_type=self.device.type, enabled=self.use_amp):
            q_values_all = self.model(states)
            q_values = q_values_all.gather(1, actions.unsqueeze(1)).squeeze(1)
            
            with torch.no_grad():
                # Double DQN with faster target updates
                next_q_online = self.model(next_states)
                next_actions = torch.argmax(next_q_online, dim=1)
                next_q_target_all = self.target_model(next_states)
                next_q_values = next_q_target_all.gather(1, next_actions.unsqueeze(1)).squeeze(1)
                targets = rewards + (1 - dones) * self.gamma * next_q_values
            
            # TD errors for priority updates
            td_errors = targets - q_values
            
            # Weighted loss for prioritized replay
            loss = (weights * nn.SmoothL1Loss(reduction='none')(q_values, targets)).mean()

        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)  # Tighter clipping
        self.scaler.step(self.optimizer)
        self.scaler.update()

        # Update priorities
        self.replay.update_priorities(indices, td_errors.detach())

        # Faster target network updates
        with torch.no_grad():
            for target_param, param in zip(self.target_model.parameters(), self.model.parameters()):
                target_param.data.lerp_(param.data, TARGET_TAU)

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


VEC_ENVS = ENV_CONFIG["vec_envs"]  # Optimized for RTX 4060 memory


def rollout_batch(vec_envs: int = VEC_ENVS, device: torch.device | None = None):
    device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 공유 모델/옵티마이저/스케일러 생성
    shared_model = DQN(STATE_DIM, ACTION_DIM, hidden_sizes=MODEL_HIDDEN_SIZES).to(device)
    shared_target_model = DQN(STATE_DIM, ACTION_DIM, hidden_sizes=MODEL_HIDDEN_SIZES).to(device)
    shared_target_model.load_state_dict(shared_model.state_dict())
    shared_optimizer = optim.AdamW(shared_model.parameters(), lr=0.003, weight_decay=1e-4)
    # Add learning rate scheduler for faster convergence
    scheduler = optim.lr_scheduler.StepLR(shared_optimizer, step_size=50, gamma=0.8)
    use_amp = device.type == "cuda"
    shared_scaler = GradScaler(device=device.type if use_amp else "cpu", enabled=use_amp)
    shared_replay = ReplayBuffer(REPLAY_CAP, STATE_DIM, device)

    games = [
        Game(
            device=device,
            shared_model=shared_model,
            shared_target_model=shared_target_model,
            shared_optimizer=shared_optimizer,
            shared_scaler=shared_scaler,
            shared_replay=shared_replay,
            batch_size=DEFAULT_BATCH_SIZE,
        )
        for _ in range(vec_envs)
    ]

    def roll_five():
        return [random.randint(1, 6) for _ in range(5)]

    for i in range(12):
        # 배치로 라운드 설정 및 주사위 생성
        for g in games:
            g.my_state.turn = i
            # 모든 env 동일 epsilon 공유
            g.epsilon = games[0].epsilon
            # 에피소드 시작 시 상대 프로필/유형 리샘플
            if i == 0:
                g.opp_profile = random.choice(g.opp_profiles)
                g.opp_type = random.choice(["A", "B", "Profile"])
                g.opp_last_bid = 0
            dice_a, dice_b = roll_five(), roll_five()
            g.cur_dice_a, g.cur_dice_b = dice_a, dice_b

        # 배치 상태 수집 및 텐서화
        states = [g.get_state() for g in games]
        states_np = np.array(states, dtype=np.float32)
        states_tensor = torch.from_numpy(states_np).to(games[0].device)

        # 배치 정책 실행 with action masking
        with torch.no_grad():
            q_values = shared_model(states_tensor)
            # Simple action masking: prevent extreme bids in early rounds
            if i < 3:  # Early rounds
                mask = torch.ones_like(q_values)
                mask[:, 15:] = 0.1  # Reduce probability of high bids (3500-4500)
                q_values = q_values * mask
            actions_tensor = torch.argmax(q_values, dim=1)
        actions = actions_tensor.tolist()

        # 배치로 환경 진행
        rewards_list: list[float] = []
        dones_list: list[int] = []
        next_states_list: list[np.ndarray] = []
        actions_list: list[int] = []
        for idx, g in enumerate(games):
            # Use epsilon from shared model for consistency
            action = actions[idx] if random.random() >= games[0].epsilon else random.randrange(ACTION_DIM)
            actions_list.append(action)
            group, amount = g.decode_action(action)
            assert g.cur_dice_a is not None and g.cur_dice_b is not None
            opp_bid = g.opp_calculate_bid(g.cur_dice_a, g.cur_dice_b)
            my_group = group if amount > opp_bid.amount else ("B" if group == "A" else "A")
            g.update_get(g.cur_dice_a, g.cur_dice_b, Bid(group, amount), opp_bid, my_group)
            # Optimized reward shaping for faster learning
            base_reward = -amount if my_group == group else amount
            reward = base_reward / 2000.0  # Smaller normalization for stronger signals
            
            g.maybe_switch_strategy()
            g.maybe_switch_opp_profile()
            if random.random() < 0.05:  # More frequent strategy switches
                g.opp_type = random.choice(["A", "B", "Profile"])
                
            if len(g.my_state.dice) >= 5 and i >= 2:
                put = g.calculate_put()
                if put and put.dice:
                    g.update_put(put)
                    opp_put = opponent_calculate_put(g.opp_state, g.opp_profile)
                    g.opp_state.use_dice(opp_put)
                    
                    # Enhanced score rewards for faster learning
                    score_reward = put.score / 5000.0  # Stronger signal
                    if put.rule in [DiceRule.YACHT, DiceRule.LARGE_STRAIGHT]:
                        score_reward *= 2.0  # Higher bonus for rare combinations
                    elif put.rule in [DiceRule.FOUR_OF_A_KIND, DiceRule.FULL_HOUSE]:
                        score_reward *= 1.3
                    reward += score_reward
                    
            next_state = g.get_state()
            done = 1 if i == 11 else 0
            
            # Stronger margin rewards
            margin = (g.my_state.get_total_score() - g.opp_state.get_total_score())
            round_weight = (i + 1) / 12.0
            reward += 0.2 * (margin / 5000.0) * round_weight  # Doubled weight
            
            # Upper bonus progress with exponential reward
            upper_score = sum(s for s in g.my_state.rule_score[0:6] if s is not None)
            if upper_score > 0:
                bonus_progress = min(1.0, upper_score / 63000.0)
                reward += 0.1 * (bonus_progress ** 0.5)  # Square root for faster early progress
            
            # Bid efficiency reward
            if my_group == group and amount < 2000:  # Reward efficient winning bids
                reward += 0.1
            elif my_group != group and amount > 3000:  # Penalize expensive losses
                reward -= 0.1
            
            if done:
                # Stronger final rewards for faster convergence
                win_reward = 100.0 if g.my_state.get_total_score() > g.opp_state.get_total_score() else -100.0
                final_margin = (g.my_state.get_total_score() - g.opp_state.get_total_score()) / 5000.0
                reward += win_reward + final_margin * 2.0  # Doubled margin importance
            rewards_list.append(reward)
            next_states_list.append(next_state)
            dones_list.append(done)
        # 리플레이 버퍼에 한 번에 적재
        next_states_np = np.array(next_states_list, dtype=np.float32)
        shared_replay.add_batch(states_np, actions_list, rewards_list, next_states_np, dones_list)
        # Adaptive training frequency based on replay buffer size
        main_game = games[0]
        if shared_replay.size > DEFAULT_BATCH_SIZE * 4:  # Start training when we have enough data
            # More updates when we have more data for faster learning
            updates = min(TRAIN_UPDATES_PER_ROLLOUT * 2, shared_replay.size // DEFAULT_BATCH_SIZE)
            for _ in range(updates):
                main_game.train_step()
        
        # Update learning rate every few batches
        if i % 3 == 0:  # More frequent LR updates
            scheduler.step()

    # Ultra-compact save: aggressive compression to stay under 10MB
    def save_ultra_compact_model(model: nn.Module, path: str = "data.bin") -> None:
        state_dict = model.state_dict()
        compact = {}
        
        # Quantize weights more aggressively
        for k, v in state_dict.items():
            if torch.is_floating_point(v):
                # Use int8 quantization for maximum compression
                v_cpu = v.cpu()
                v_min, v_max = v_cpu.min(), v_cpu.max()
                scale = (v_max - v_min) / 255.0
                quantized = ((v_cpu - v_min) / scale).round().clamp(0, 255).to(torch.uint8)
                compact[k] = {'data': quantized, 'scale': scale.half(), 'min': v_min.half()}
            else:
                compact[k] = v.cpu()
        
        torch.save(compact, path, _use_new_zipfile_serialization=True)
        
        try:
            size_kb = os.path.getsize(path) / 1024
            print(f"Model saved: {size_kb:.1f}KB")
            if size_kb > 10000:
                print(f"[Warn] Model size {size_kb:.1f}KB exceeds 10MB limit")
        except Exception:
            pass

    save_ultra_compact_model(games[0].model, "data.bin")


def opponent_calculate_put(state, profile: OpponentProfile | None = None):
    dice = sorted(state.dice, reverse=True)
    counts = Counter(dice)

    def candidate_for_rule(rule: DiceRule):
        s = set(dice)
        if rule == DiceRule.YACHT:
            for num in range(6, 0, -1):
                if counts[num] >= 5:
                    selected = [num] * 5
                    return DicePut(DiceRule.YACHT, selected, 50000)
            return None
        if rule == DiceRule.FOUR_OF_A_KIND:
            for num in range(6, 0, -1):
                if counts[num] >= 4:
                    kicker = max([d for d in dice if d != num], default=num)
                    selected = [num] * 4 + [kicker]
                    return DicePut(DiceRule.FOUR_OF_A_KIND, selected, sum(selected) * 1000)
            return None
        if rule == DiceRule.FULL_HOUSE:
            triples = [n for n, c in counts.items() if c >= 3]
            pairs = [n for n, c in counts.items() if c >= 2 and n not in triples]
            if triples and pairs:
                triple = max(triples)
                pair = max(pairs)
                selected = [triple] * 3 + [pair] * 2
                return DicePut(DiceRule.FULL_HOUSE, selected, sum(selected) * 1000)
            return None
        if rule == DiceRule.LARGE_STRAIGHT:
            if {1, 2, 3, 4, 5}.issubset(s) or {2, 3, 4, 5, 6}.issubset(s):
                seq = [1, 2, 3, 4, 5] if {1, 2, 3, 4, 5}.issubset(s) else [2, 3, 4, 5, 6]
                return DicePut(DiceRule.LARGE_STRAIGHT, seq, 30000)
            return None
        if rule == DiceRule.SMALL_STRAIGHT:
            if {1, 2, 3, 4}.issubset(s) or {2, 3, 4, 5}.issubset(s) or {3, 4, 5, 6}.issubset(s):
                if {1, 2, 3, 4}.issubset(s):
                    seq = [1, 2, 3, 4]
                elif {2, 3, 4, 5}.issubset(s):
                    seq = [2, 3, 4, 5]
                else:
                    seq = [3, 4, 5, 6]
                selected = seq + [max(dice)]
                return DicePut(DiceRule.SMALL_STRAIGHT, selected, 15000)
            return None
        if rule == DiceRule.CHOICE:
            selected = sorted(dice, reverse=True)[:5]
            return DicePut(DiceRule.CHOICE, selected, sum(selected) * 1000)
        if rule.value < 6:
            target = rule.value + 1
            count = counts[target]
            if count == 0:
                return None
            selected = [target] * count + sorted([d for d in dice if d != target], reverse=True)[: 5 - count]
            score = count * target * 1000
            return DicePut(rule, selected, score)
        return None

    def value_of_candidate(cand: DicePut) -> float:
        val = cand.score
        if cand.rule.value < 6:
            upper_basic = sum(s for s in state.rule_score[0:6] if s is not None)
            remaining = sum(1 for i in range(6) if state.rule_score[i] is None)
            need = max(0, 63000 - upper_basic)
            val += 600.0 * (need / max(1, remaining)) / 1000.0
        if cand.rule in (DiceRule.LARGE_STRAIGHT, DiceRule.YACHT):
            val += 6000 * (profile.straight_weight if profile else 1.0)
        elif cand.rule in (DiceRule.FULL_HOUSE, DiceRule.FOUR_OF_A_KIND):
            val += 3000 * (profile.combo_weight if profile else 1.0)
        # 상단 가중
        if cand.rule.value < 6:
            val += 200.0 * (profile.upper_weight if profile else 1.0)
        # 전략적 다양성: 약간 더 큰 노이즈
        noise_scale = 250 if profile is None else profile.noise
        val += random.uniform(-noise_scale, noise_scale)
        return val

    candidates = []
    for rule in DiceRule:
        if not state.is_rule_used(rule):
            cand = candidate_for_rule(rule)
            if cand is not None:
                candidates.append(cand)
    if not candidates:
        return DicePut(DiceRule.CHOICE, [], 0)
    best = max(candidates, key=value_of_candidate)
    return best


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def random_strategy_profile(name_prefix: str = "GA") -> StrategyProfile:
    return StrategyProfile(
        name=f"{name_prefix}-{random.randint(1000,9999)}",
        upper_weight=random.uniform(0.5, 1.8),
        combo_weight=random.uniform(0.5, 1.8),
        straight_weight=random.uniform(0.5, 1.8),
        four_kind_weight=random.uniform(0.5, 1.8),
        yacht_weight=random.uniform(0.3, 1.5),
        tempo_weight=random.uniform(0.6, 1.6),
        risk_weight=random.uniform(0.2, 0.9),
        bid_aggressiveness=random.uniform(0.8, 1.3),
        noise_level=random.uniform(80, 260),
    )


def mutate_strategy(p: StrategyProfile, rate: float = 0.2, scale: float = 0.2) -> StrategyProfile:
    def j(x, lo, hi):
        if random.random() < rate:
            x = x * (1.0 + random.uniform(-scale, scale))
        return _clamp(x, lo, hi)

    return StrategyProfile(
        name=p.name + "m",
        upper_weight=j(p.upper_weight, 0.3, 2.5),
        combo_weight=j(p.combo_weight, 0.3, 2.5),
        straight_weight=j(p.straight_weight, 0.3, 2.5),
        four_kind_weight=j(p.four_kind_weight, 0.3, 2.5),
        yacht_weight=j(p.yacht_weight, 0.2, 2.0),
        tempo_weight=j(p.tempo_weight, 0.3, 2.5),
        risk_weight=j(p.risk_weight, 0.1, 1.0),
        bid_aggressiveness=j(p.bid_aggressiveness, 0.6, 1.6),
        noise_level=j(p.noise_level, 20, 400),
    )


def crossover(a: StrategyProfile, b: StrategyProfile) -> StrategyProfile:
    def mix(x, y, w=None):
        if w is None:
            w = random.uniform(0.3, 0.7)
        return x * w + y * (1 - w)

    return StrategyProfile(
        name=f"CX-{a.name}-{b.name}",
        upper_weight=mix(a.upper_weight, b.upper_weight),
        combo_weight=mix(a.combo_weight, b.combo_weight),
        straight_weight=mix(a.straight_weight, b.straight_weight),
        four_kind_weight=mix(a.four_kind_weight, b.four_kind_weight),
        yacht_weight=mix(a.yacht_weight, b.yacht_weight),
        tempo_weight=mix(a.tempo_weight, b.tempo_weight),
        risk_weight=mix(a.risk_weight, b.risk_weight),
        bid_aggressiveness=mix(a.bid_aggressiveness, b.bid_aggressiveness),
        noise_level=mix(a.noise_level, b.noise_level),
    )


def evaluate_strategy(profile: StrategyProfile, games: int = 20) -> float:
    total_margin = 0.0
    for _ in range(games):
        game = Game()
        # 전략 고정 및 원-핫 안정화
        game.strategies = [profile]
        game.current_strategy = profile
        # 평가 시에는 학습 최소화
        game.epsilon = 0.05
        # 한 게임 진행
        def roll_five():
            return [random.randint(1, 6) for _ in range(5)]
        for i in range(12):
            game.my_state.turn = i
            dice_a, dice_b = roll_five(), roll_five()
            state = game.get_state()
            action = game.act(state)
            group, amount = game.decode_action(action)
            opp_bid = game.opp_calculate_bid(dice_a, dice_b)
            my_group = group if amount > opp_bid.amount else ("B" if group == "A" else "A")
            game.update_get(dice_a, dice_b, Bid(group, amount), opp_bid, my_group)
            if len(game.my_state.dice) >= 5 and i >= 2:
                put = game.calculate_put()
                if put and put.dice:
                    game.update_put(put)
                    opp_put = opponent_calculate_put(game.opp_state, None)
                    game.opp_state.use_dice(opp_put)
        total_margin += (game.my_state.get_total_score() - game.opp_state.get_total_score())
    return total_margin / games


def genetic_optimize(generations: int = 8, population: int = 16, elite: int = 4, games: int = 16) -> StrategyProfile:
    pop = [random_strategy_profile() for _ in range(population)]
    best: StrategyProfile | None = None
    best_score = -1e18
    for g in range(generations):
        scored = []
        for p in pop:
            s = evaluate_strategy(p, games=games)
            scored.append((s, p))
            if s > best_score:
                best_score, best = s, p
        scored.sort(reverse=True, key=lambda x: x[0])
        elites = [p for _, p in scored[:elite]]
        new_pop = elites[:]
        while len(new_pop) < population:
            a, b = random.sample(elites, k=2) if len(elites) >= 2 else (elites[0], elites[0])
            child = mutate_strategy(crossover(a, b))
            new_pop.append(child)
        pop = new_pop
        # 로그 출력
        print(f"[GA] Gen {g+1}/{generations} best={scored[0][0]:.1f} mean={sum(s for s,_ in scored)/len(scored):.1f}")
    # 저장
    if best is not None:
        try:
            with open("LOG/best_strategy.json", "w", encoding="utf-8") as f:
                json.dump(asdict(best), f, ensure_ascii=False, indent=2)
        except Exception:
            pass
    return best if best is not None else pop[0]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    # Memory optimization for CUDA
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.backends.cudnn.benchmark = True
    
    total_episodes = 1000  # Increased for better convergence
    log_interval = 50
    
    # Performance tracking for early stopping
    best_performance = -float('inf')
    patience = 50
    no_improve_count = 0
    
    for episode in range(total_episodes):
        start_time = time.time()
        rollout_batch(vec_envs=VEC_ENVS, device=device)
        episode_time = time.time() - start_time
        
        if (episode + 1) % log_interval == 0:
            # Quick performance evaluation
            test_game = Game(device=device)
            test_game.epsilon = 0.0  # No exploration for testing
            
            total_score = 0
            wins = 0
            for _ in range(10):  # Quick test games
                test_game.my_state = GameState()
                test_game.opp_state = GameState()
                
                for i in range(12):
                    test_game.my_state.turn = i
                    dice_a = [random.randint(1, 6) for _ in range(5)]
                    dice_b = [random.randint(1, 6) for _ in range(5)]
                    test_game.cur_dice_a, test_game.cur_dice_b = dice_a, dice_b
                    
                    state = test_game.get_state()
                    action = test_game.act(state)
                    group, amount = test_game.decode_action(action)
                    opp_bid = test_game.opp_calculate_bid(dice_a, dice_b)
                    my_group = group if amount > opp_bid.amount else ("B" if group == "A" else "A")
                    test_game.update_get(dice_a, dice_b, Bid(group, amount), opp_bid, my_group)
                    
                    if len(test_game.my_state.dice) >= 5 and i >= 2:
                        put = test_game.calculate_put()
                        if put and put.dice:
                            test_game.update_put(put)
                            opp_put = opponent_calculate_put(test_game.opp_state, None)
                            test_game.opp_state.use_dice(opp_put)
                
                my_score = test_game.my_state.get_total_score()
                opp_score = test_game.opp_state.get_total_score()
                total_score += my_score - opp_score
                if my_score > opp_score:
                    wins += 1
            
            avg_margin = total_score / 10
            win_rate = wins / 10
            
            print(f"Episode {episode + 1:3d}/{total_episodes} | "
                  f"Time: {episode_time:.2f}s | "
                  f"Margin: {avg_margin:6.0f} | "
                  f"Win%: {win_rate*100:4.1f} | "
                  f"ε: {test_game.epsilon:.3f}")
            
            if device.type == "cuda":
                memory_used = torch.cuda.memory_allocated() / 1024**3
                print(f"GPU Memory: {memory_used:.2f}GB")
                
                if (episode + 1) % (log_interval * 3) == 0:
                    torch.cuda.empty_cache()
            
            # Early stopping check
            if avg_margin > best_performance:
                best_performance = avg_margin
                no_improve_count = 0
                # Save best model
                torch.save(test_game.model.state_dict(), "best_model.pth")
            else:
                no_improve_count += 1
                
            if no_improve_count >= patience and episode > 100:
                print(f"Early stopping at episode {episode + 1} (no improvement for {patience} checks)")
                break
    
    print("Training complete, model saved to data.bin")


if __name__ == "__main__":
    main()
