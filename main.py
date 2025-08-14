import sys
import random
import math
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional, List, Tuple

import os

try:
    import torch  # type: ignore
    import torch.nn as torch_nn  # type: ignore
    import torch.nn.functional as F  # type: ignore
except Exception:
    torch = None  # type: ignore
    torch_nn = None  # type: ignore
    F = None  # type: ignore

if TYPE_CHECKING:  # pragma: no cover
    import torch as torch_types  # noqa: F401
    import torch.nn as nn_types  # noqa: F401

STATE_DIM = 32
ACTION_DIM = 20
MODEL_HIDDEN_SIZES = [1024, 1024, 1024, 512]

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

if torch_nn is not None:
    class DQN(torch_nn.Module):  # type: ignore[misc]
        def __init__(self, state_size: int, action_size: int, hidden_sizes: list[int] | None = None):
            super().__init__()
            hidden = hidden_sizes if hidden_sizes is not None else [256, 256, 256]
            feature_layers = []
            in_dim = state_size
            for h in hidden:
                feature_layers.append(torch_nn.Linear(in_dim, h))  # type: ignore[attr-defined]
                feature_layers.append(torch_nn.ReLU())  # type: ignore[attr-defined]
                feature_layers.append(torch_nn.Dropout(0.1))  # type: ignore[attr-defined]
                in_dim = h
            self.feature = torch_nn.Sequential(*feature_layers)  # type: ignore[attr-defined]
            mid = max(128, in_dim // 2)
            self.value_head = torch_nn.Sequential(  # type: ignore[attr-defined]
                torch_nn.Linear(in_dim, mid),  # type: ignore[attr-defined]
                torch_nn.ReLU(),  # type: ignore[attr-defined]
                torch_nn.Dropout(0.1),  # type: ignore[attr-defined]
                torch_nn.Linear(mid, 1),  # type: ignore[attr-defined]
            )
            self.adv_head = torch_nn.Sequential(  # type: ignore[attr-defined]
                torch_nn.Linear(in_dim, mid),  # type: ignore[attr-defined]
                torch_nn.ReLU(),  # type: ignore[attr-defined]
                torch_nn.Dropout(0.1),  # type: ignore[attr-defined]
                torch_nn.Linear(mid, action_size),  # type: ignore[attr-defined]
            )

        def forward(self, x: "torch_types.Tensor") -> "torch_types.Tensor":  # type: ignore[name-defined]
            h = self.feature(x)
            v = self.value_head(h)
            a = self.adv_head(h)
            q = v + (a - a.mean(dim=1, keepdim=True))
            return q

class GameState:
    def __init__(self):
        self.dice: List[int] = []
        self.rule_score: List[Optional[int]] = [None] * 12
        self.bid_score = 0
        self.turn = 0
        self.opp_bid_history: List[int] = []
        self.cumulative_potential = 0
        self._dice_counts = Counter()
        self._dice_set = set()
        self._sorted_dice: List[int] = []
        self._potential_cache = {}
        self._score_cache = {}

    def get_total_score(self) -> int:
        basic = sum(score for score in self.rule_score[0:6] if score is not None)
        bonus = 35000 if basic >= 63000 else 0
        combination = sum(score for score in self.rule_score[6:12] if score is not None)
        return basic + bonus + combination + self.bid_score

    def get_basic_score(self) -> int:
        return sum(score for score in self.rule_score[0:6] if score is not None)

    def get_combination_score(self) -> int:
        return sum(score for score in self.rule_score[6:12] if score is not None)

    def is_rule_used(self, rule: DiceRule) -> bool:
        return self.rule_score[rule.value] is not None

    def get_remaining_rules(self) -> List[DiceRule]:
        return [rule for rule in DiceRule if not self.is_rule_used(rule)]

    def get_remaining_basic_rules(self) -> List[DiceRule]:
        return [rule for rule in DiceRule if rule.value < 6 and not self.is_rule_used(rule)]

    def get_remaining_combination_rules(self) -> List[DiceRule]:
        return [rule for rule in DiceRule if rule.value >= 6 and not self.is_rule_used(rule)]

    def bid(self, is_successful: bool, amount: int):
        self.bid_score += -amount if is_successful else amount

    def add_dice(self, new_dice: List[int]):
        self.dice.extend(new_dice)
        self._dice_counts.update(new_dice)
        self._dice_set.update(new_dice)
        self._sorted_dice = sorted(self._dice_set)
        self._score_cache.clear()  # 캐시 무효화

    def use_dice(self, new_put: DicePut):
        for d in new_put.dice:
            if d in self.dice:
                self.dice.remove(d)
                self._dice_counts[d] -= 1
                if self._dice_counts[d] == 0:
                    del self._dice_counts[d]
                    self._dice_set.discard(d)
        self._sorted_dice = sorted(self._dice_set)
        self.rule_score[new_put.rule.value] = new_put.score
        self._score_cache.clear()  # 캐시 무효화

    def calculate_score(self, rule: DiceRule, dice: Optional[List[int]] = None) -> int:
        if dice is None:
            dice = self.dice
        
        # 캐시 키 생성
        cache_key = (rule.value, tuple(sorted(dice)) if dice else tuple())
        if cache_key in self._score_cache:
            return self._score_cache[cache_key]
        
        counts = Counter(dice) if dice else self._dice_counts
        dice_sum = sum(dice) if dice else sum(k * v for k, v in counts.items())
        s = set(dice) if dice else self._dice_set
        sorted_s = sorted(s) if dice else self._sorted_dice
        
        score = 0
        
        if rule.value < 6:
            score = counts[rule.value + 1] * 1000
        elif rule == DiceRule.CHOICE:
            score = dice_sum * 1000
        elif rule == DiceRule.FOUR_OF_A_KIND:
            score = dice_sum * 1000 if any(v >= 4 for v in counts.values()) else 0
        elif rule == DiceRule.FULL_HOUSE:
            for face, cnt in counts.items():
                if cnt >= 3:
                    if any(cnt2 >= 2 for f2, cnt2 in counts.items() if f2 != face):
                        score = dice_sum * 1000
                        break
        elif rule == DiceRule.SMALL_STRAIGHT:
            for i in range(len(sorted_s) - 3):
                if sorted_s[i+3] - sorted_s[i] == 3:
                    score = 15000
                    break
        elif rule == DiceRule.LARGE_STRAIGHT:
            for i in range(len(sorted_s) - 4):
                if sorted_s[i+4] - sorted_s[i] == 4:
                    score = 30000
                    break
        elif rule == DiceRule.YACHT:
            score = 50000 if any(v == 5 for v in counts.values()) else 0
        
        self._score_cache[cache_key] = score
        return score

    def get_dice_potential(self, dice: List[int]) -> float:
        """주사위 조합의 잠재적 가치를 계산"""
        if not dice:
            return 0.0
        
        counts = Counter(dice)
        potential = 0.0
        
        # 기본 점수 잠재력
        for face in range(1, 7):
            if not self.is_rule_used(DiceRule(face - 1)):
                potential += counts[face] * face * 1000
        
        # 조합 점수 잠재력
        dice_sum = sum(dice)
        s = set(dice)
        sorted_s = sorted(s)
        
        # YACHT 잠재력
        if any(v >= 5 for v in counts.values()):
            potential += 50000
        
        # FOUR_OF_A_KIND 잠재력
        if any(v >= 4 for v in counts.values()):
            potential += dice_sum * 1000 + 25000
        elif any(v >= 3 for v in counts.values()):
            potential += dice_sum * 1000 + 15000
        
        # FULL_HOUSE 잠재력
        triples = [n for n, c in counts.items() if c >= 3]
        pairs = [n for n, c in counts.items() if c >= 2 and n not in triples]
        if triples and pairs:
            potential += dice_sum * 1000 + 10000
        
        # STRAIGHT 잠재력
        if len(sorted_s) >= 4:
            for i in range(len(sorted_s) - 3):
                if sorted_s[i+3] - sorted_s[i] == 3:
                    potential += 15000
                    break
        
        if len(sorted_s) >= 5:
            for i in range(len(sorted_s) - 4):
                if sorted_s[i+4] - sorted_s[i] == 4:
                    potential += 30000
                    break
        
        # CHOICE 잠재력
        potential += dice_sum * 1000 * 0.5
        
        return potential

class Game:
    def __init__(self):
        self.my_state = GameState()
        self.opp_state = GameState()
        self.epsilon = 0.02  # 탐험 확률 감소
        self.device = torch.device("cpu") if torch is not None else None  # type: ignore[call-arg]
        self.model: Optional[Any] = None
        self.use_model = False
        self.cur_dice_a: Optional[List[int]] = None
        self.cur_dice_b: Optional[List[int]] = None
        self._load_model()

    def _build_model(self):
        if torch_nn is None:
            return None
        return DQN(STATE_DIM, ACTION_DIM, hidden_sizes=MODEL_HIDDEN_SIZES)  # type: ignore[call-arg]

    def _load_model(self):
        if torch is None:
            return
        try:
            if not os.path.exists("data.bin"):
                return
            model = self._build_model()
            if model is None:
                return
            state = torch.load("data.bin", map_location=self.device)
            model.load_state_dict(state, strict=False)  # type: ignore[assignment]
            model.eval()
            self.model = model
            self.use_model = True
        except Exception:
            self.model = None
            self.use_model = False

    def _extract_state(self) -> List[float]:
        """향상된 상태 벡터 추출"""
        # 주사위 카운트 (6차원)
        counts = [self.my_state.dice.count(i) for i in range(1, 7)]
        
        # 사용된 규칙 (12차원)
        used = [1.0 if self.my_state.is_rule_used(DiceRule(i)) else 0.0 for i in range(12)]
        
        # 점수 정규화 (3차원)
        total_score = self.my_state.get_total_score()
        basic_score = self.my_state.get_basic_score()
        combination_score = self.my_state.get_combination_score()
        
        score_norm = total_score / 200000.0  # 예상 최대 점수로 정규화
        basic_norm = basic_score / 63000.0
        combination_norm = combination_score / 150000.0
        
        # 입찰 관련 (3차원)
        bid_norm = self.my_state.bid_score / 100000.0
        turn_norm = self.my_state.turn / 13.0
        pot_norm = self.my_state.cumulative_potential / 100000.0
        
        # 전략적 정보 (4차원)
        remaining_basic = len(self.my_state.get_remaining_basic_rules())
        remaining_combination = len(self.my_state.get_remaining_combination_rules())
        basic_ratio = remaining_basic / max(1, remaining_basic + remaining_combination)
        combination_ratio = remaining_combination / max(1, remaining_basic + remaining_combination)
        
        # 현재 주사위 비교 (4차원)
        pot_diff = 0.0
        dice_count_diff = 0.0
        high_dice_diff = 0.0
        straight_potential_diff = 0.0
        
        if self.cur_dice_a is not None and self.cur_dice_b is not None:
            pot_a = self.my_state.get_dice_potential(self.cur_dice_a)
            pot_b = self.my_state.get_dice_potential(self.cur_dice_b)
            pot_diff = (pot_a - pot_b) / 100000.0
            
            count_a = len(self.cur_dice_a)
            count_b = len(self.cur_dice_b)
            dice_count_diff = (count_a - count_b) / 5.0
            
            high_a = sum(1 for d in self.cur_dice_a if d >= 4)
            high_b = sum(1 for d in self.cur_dice_b if d >= 4)
            high_dice_diff = (high_a - high_b) / 5.0
            
            # 스트레이트 잠재력
            straight_a = self._calculate_straight_potential(self.cur_dice_a)
            straight_b = self._calculate_straight_potential(self.cur_dice_b)
            straight_potential_diff = (straight_a - straight_b) / 30000.0
        
        return [
            *counts,           # 6차원
            *used,             # 12차원
            score_norm,        # 1차원
            basic_norm,        # 1차원
            combination_norm,  # 1차원
            bid_norm,          # 1차원
            turn_norm,         # 1차원
            pot_norm,          # 1차원
            basic_ratio,       # 1차원
            combination_ratio, # 1차원
            pot_diff,          # 1차원
            dice_count_diff,   # 1차원
            high_dice_diff,    # 1차원
            straight_potential_diff  # 1차원
        ]

    def _calculate_straight_potential(self, dice: List[int]) -> float:
        """스트레이트 잠재력 계산"""
        if not dice:
            return 0.0
        
        s = set(dice)
        sorted_s = sorted(s)
        potential = 0.0
        
        # Small Straight 잠재력
        if len(sorted_s) >= 4:
            for i in range(len(sorted_s) - 3):
                if sorted_s[i+3] - sorted_s[i] == 3:
                    potential += 15000
                    break
        
        # Large Straight 잠재력
        if len(sorted_s) >= 5:
            for i in range(len(sorted_s) - 4):
                if sorted_s[i+4] - sorted_s[i] == 4:
                    potential += 30000
                    break
        
        return potential

    def _decode_action(self, action: int) -> Tuple[str, int]:
        """액션 디코딩"""
        group = "A" if action // 10 == 0 else "B"
        amount = (action % 10) * 500
        if amount <= 0:
            amount = 500
        if amount > 4500:
            amount = 4500
        return group, amount

    def _calculate_heuristic_bid(self, dice_a: List[int], dice_b: List[int]) -> Bid:
        """향상된 휴리스틱 입찰"""
        pot_a = self.my_state.get_dice_potential(dice_a)
        pot_b = self.my_state.get_dice_potential(dice_b)
        
        # 기본 그룹 선택
        group = "A" if pot_a > pot_b else "B"
        
        # 상단 보너스 전략
        if self.my_state.get_basic_score() < 63000:
            basic_a = sum(d for d in dice_a if 1 <= d <= 6)
            basic_b = sum(d for d in dice_b if 1 <= d <= 6)
            if basic_a > basic_b:
                group = "A"
            elif basic_b > basic_a:
                group = "B"
        
        # 후반 전략
        if self.my_state.turn >= 10:
            # 후반에는 높은 점수 조합 우선
            high_a = sum(d for d in dice_a if d >= 4)
            high_b = sum(d for d in dice_b if d >= 4)
            if high_a > high_b:
                group = "A"
            elif high_b > high_a:
                group = "B"
        
        # 금액 계산
        base_amount = min(max(int((pot_a + pot_b) // 200), 500), 4500)
        
        # 상단 보너스 압박
        if self.my_state.get_basic_score() < 63000:
            remaining_basic = len(self.my_state.get_remaining_basic_rules())
            if remaining_basic <= 3:
                base_amount = min(base_amount + 1000, 4500)
        
        # 후반 압박
        if self.my_state.turn >= 11:
            base_amount = min(base_amount + 500, 4500)
        
        return Bid(group, base_amount)

    def calculate_bid(self, dice_a: List[int], dice_b: List[int]) -> Bid:
        """입찰 계산"""
        self.cur_dice_a, self.cur_dice_b = dice_a, dice_b
        
        # 모델 사용 시도
        if self.use_model and torch is not None and self.model is not None:
            try:
                state_vec = self._extract_state()
                with torch.no_grad():  # type: ignore[union-attr]
                    state_t = torch.tensor(state_vec, dtype=torch.float32).unsqueeze(0)  # type: ignore[union-attr]
                    q = self.model(state_t)
                    action = int(q.argmax(dim=1).item())  # type: ignore[attr-defined]
                group, amount = self._decode_action(action)
                
                # 탐험
                if random.random() < self.epsilon:
                    group = "A" if random.random() < 0.5 else "B"
                    amount = random.randrange(1, 10) * 500
                
                return Bid(group, amount)
            except Exception:
                pass
        
        # 휴리스틱 폴백
        bid = self._calculate_heuristic_bid(dice_a, dice_b)
        
        # 탐험
        if random.random() < self.epsilon:
            bid.group = "A" if random.random() < 0.5 else "B"
            bid.amount = random.randrange(1, 10) * 500
        
        return bid

    def update_get(self, dice_a: List[int], dice_b: List[int], my_bid: Bid, opp_bid: Bid, my_group: str):
        """GET 명령 처리"""
        if my_group == "A":
            self.my_state.add_dice(dice_a)
            self.opp_state.add_dice(dice_b)
        else:
            self.my_state.add_dice(dice_b)
            self.opp_state.add_dice(dice_a)
        
        self.my_state.bid(my_bid.group == my_group, my_bid.amount)
        expected_opp_group = "B" if my_group == "A" else "A"
        self.opp_state.bid(opp_bid.group == expected_opp_group, opp_bid.amount)
        self.my_state.opp_bid_history.append(opp_bid.amount)
        
        got_dice = dice_a if my_group == "A" else dice_b
        self.my_state.cumulative_potential += int(self.my_state.get_dice_potential(got_dice))
        self.my_state.turn += 1

    def update_put(self, put: DicePut):
        """PUT 명령 처리"""
        self.my_state.use_dice(put)

    def _evaluate_put_candidate(self, candidate: DicePut, remaining_dice: List[int]) -> float:
        """PUT 후보 평가"""
        if candidate is None:
            return -float('inf')
        
        value = candidate.score
        
        # 상단 보너스 가중치
        if candidate.rule.value < 6:
            upper_basic = self.my_state.get_basic_score()
            remaining = len(self.my_state.get_remaining_basic_rules())
            need = max(0, 63000 - upper_basic)
            if remaining > 0:
                pressure = (need / remaining) / 1000.0
                value += 2000.0 * pressure
        
        # 조합 점수 가중치
        if candidate.rule == DiceRule.YACHT:
            value += 15000
        elif candidate.rule == DiceRule.LARGE_STRAIGHT:
            value += 10000
        elif candidate.rule == DiceRule.FULL_HOUSE:
            value += 6000
        elif candidate.rule == DiceRule.FOUR_OF_A_KIND:
            value += 5000
        elif candidate.rule == DiceRule.SMALL_STRAIGHT:
            value += 3000
        
        # 잔여 주사위 잠재력
        leftover_potential = self.my_state.get_dice_potential(remaining_dice)
        value += 0.2 * leftover_potential
        
        # 기회비용
        opportunity_cost = 0
        for num, count in Counter(candidate.dice).items():
            if count >= 4:
                opportunity_cost += 8000
            elif count >= 3:
                opportunity_cost += 4000
            elif count >= 2:
                opportunity_cost += 2000
        value -= opportunity_cost * 0.6
        
        # 후반 전략
        if self.my_state.turn >= 10:
            value += 1000  # 후반 고점수 선호
        
        # 랜덤 요소
        value += random.uniform(-500, 500)
        
        return value

    def _generate_put_candidates(self) -> List[Tuple[DicePut, List[int]]]:
        """PUT 후보 생성"""
        candidates = []
        dice = sorted(self.my_state.dice, reverse=True)
        counts = Counter(dice)
        
        for rule in self.my_state.get_remaining_rules():
            candidate = None
            remaining_dice = dice.copy()
            
            if rule == DiceRule.YACHT:
                for num in range(6, 0, -1):
                    if counts[num] >= 5:
                        candidate = DicePut(rule, [num] * 5, 50000)
                        for _ in range(5):
                            remaining_dice.remove(num)
                        break
            
            elif rule == DiceRule.FOUR_OF_A_KIND:
                for num in range(6, 0, -1):
                    if counts[num] >= 4:
                        kicker = max([d for d in dice if d != num], default=num)
                        selected = [num] * 4 + [kicker]
                        candidate = DicePut(rule, selected, sum(selected) * 1000)
                        for d in selected:
                            remaining_dice.remove(d)
                        break
            
            elif rule == DiceRule.FULL_HOUSE:
                triples = [n for n, c in counts.items() if c >= 3]
                pairs = [n for n, c in counts.items() if c >= 2 and n not in triples]
                if triples and pairs:
                    triple = max(triples)
                    pair = max(pairs)
                    selected = [triple] * 3 + [pair] * 2
                    candidate = DicePut(rule, selected, sum(selected) * 1000)
                    for d in selected:
                        remaining_dice.remove(d)
            
            elif rule == DiceRule.LARGE_STRAIGHT:
                if {1, 2, 3, 4, 5}.issubset(set(dice)):
                    selected = [1, 2, 3, 4, 5]
                    candidate = DicePut(rule, selected, 30000)
                    for d in selected:
                        remaining_dice.remove(d)
                elif {2, 3, 4, 5, 6}.issubset(set(dice)):
                    selected = [2, 3, 4, 5, 6]
                    candidate = DicePut(rule, selected, 30000)
                    for d in selected:
                        remaining_dice.remove(d)
            
            elif rule == DiceRule.SMALL_STRAIGHT:
                if {1, 2, 3, 4}.issubset(set(dice)):
                    seq = [1, 2, 3, 4]
                elif {2, 3, 4, 5}.issubset(set(dice)):
                    seq = [2, 3, 4, 5]
                elif {3, 4, 5, 6}.issubset(set(dice)):
                    seq = [3, 4, 5, 6]
                else:
                    continue
                
                filler = max([d for d in dice if d not in seq], default=6)
                selected = seq + [filler]
                candidate = DicePut(rule, selected, 15000)
                for d in selected:
                    remaining_dice.remove(d)
            
            elif rule == DiceRule.CHOICE:
                selected = sorted(dice, reverse=True)[:5]
                candidate = DicePut(rule, selected, sum(selected) * 1000)
                for d in selected:
                    remaining_dice.remove(d)
            
            elif rule.value < 6:
                target = rule.value + 1
                count = counts[target]
                if count > 0:
                    selected = [target] * count + sorted([d for d in dice if d != target], reverse=True)[: 5 - count]
                    score = count * target * 1000
                    candidate = DicePut(rule, selected, score)
                    for d in selected:
                        remaining_dice.remove(d)
            
            if candidate is not None:
                candidates.append((candidate, remaining_dice))
        
        return candidates

    def calculate_put(self) -> DicePut:
        """PUT 계산"""
        candidates = self._generate_put_candidates()
        
        if not candidates:
            # 최후의 수단: CHOICE로 빈 점수
            return DicePut(DiceRule.CHOICE, [], 0)
        
        # 각 후보 평가
        best_candidate = None
        best_value = -float('inf')
        
        for candidate, remaining_dice in candidates:
            value = self._evaluate_put_candidate(candidate, remaining_dice)
            if value > best_value:
                best_value = value
                best_candidate = candidate
        
        if best_candidate is None:
            return DicePut(DiceRule.CHOICE, [], 0)
        return best_candidate

def main():
    game = Game()
    dice_a, dice_b = [0] * 5, [0] * 5
    my_bid = Bid("", 0)
    
    while True:
        try:
            line = sys.stdin.readline().strip()
            if not line:
                continue
            
            parts = line.split()
            command = parts[0]
            
            if command == "READY":
                print("OK")
                sys.stdout.flush()
            
            elif command == "ROLL":
                str_a, str_b = parts[1], parts[2]
                dice_a = [int(c) for c in str_a]
                dice_b = [int(c) for c in str_b]
                my_bid = game.calculate_bid(dice_a, dice_b)
                print(f"BID {my_bid.group} {my_bid.amount}")
                sys.stdout.flush()
            
            elif command == "GET":
                get_group, opp_group, opp_score = parts[1], parts[2], int(parts[3])
                game.update_get(dice_a, dice_b, my_bid, Bid(opp_group, opp_score), get_group)
            
            elif command == "SCORE":
                put = game.calculate_put()
                game.update_put(put)
                print(f"PUT {put.rule.name} {''.join(map(str, put.dice))}")
                sys.stdout.flush()
            
            elif command == "SET":
                rule_name, str_dice = parts[1], parts[2]
                dice = [int(c) for c in str_dice]
                rule = DiceRule[rule_name]
                score = game.opp_state.calculate_score(rule, dice)
                game.opp_state.rule_score[rule.value] = score
            
            elif command == "FINISH":
                break
                
        except (EOFError, KeyboardInterrupt):
            break
        except Exception:
            continue

if __name__ == "__main__":
    main()