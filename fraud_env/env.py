from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from fraud_env.models import Action, EnvState, Label, MessageSample, Observation, Reward, StepResult


class AdaptivePhishingFraudEnv:
    """Deterministic OpenEnv-compatible phishing/fraud environment."""

    TASKS = ("easy", "medium", "hard")

    def __init__(self, task_name: str = "easy", rolling_window: int = 5) -> None:
        if task_name not in self.TASKS:
            raise ValueError(f"Unsupported task: {task_name}")
        self.task_name = task_name
        self.rolling_window = rolling_window
        self._tasks = self._load_tasks()
        self._samples: List[MessageSample] = []
        self._index = 0
        self._step_count = 0
        self._action_history: List[int] = []
        self._reward_history: List[float] = []
        self._correct_history: List[int] = []
        self._mistake_memory: Dict[str, int] = {}
        self._correct_streak = 0
        self._suspicious_actions = 0
        self._difficulty_level = 1

    def _load_tasks(self) -> Dict[str, List[MessageSample]]:
        task_dir = Path(__file__).parent / "tasks"
        data: Dict[str, List[MessageSample]] = {}
        for task in self.TASKS:
            with (task_dir / f"{task}.json").open("r", encoding="utf-8") as f:
                raw = json.load(f)
            data[task] = [MessageSample(**item) for item in raw]
        return data

    def reset(self, task_name: str | None = None) -> Observation:
        if task_name is not None:
            if task_name not in self.TASKS:
                raise ValueError(f"Unsupported task: {task_name}")
            self.task_name = task_name
        self._samples = self._tasks[self.task_name]
        self._index = 0
        self._step_count = 0
        self._action_history = []
        self._reward_history = []
        self._correct_history = []
        self._mistake_memory = {}
        self._correct_streak = 0
        self._suspicious_actions = 0
        self._difficulty_level = 1
        return self._to_observation(self._samples[self._index])

    def _to_observation(self, sample: MessageSample) -> Observation:
        return Observation(
            message_text=sample.message_text,
            url=sample.url,
            sender=sample.sender,
            extracted_features=sample.extracted_features,
        )

    def _rolling_accuracy(self) -> float:
        if not self._correct_history:
            return 0.0
        window = self._correct_history[-self.rolling_window :]
        return sum(window) / len(window)

    def _update_difficulty(self) -> None:
        accuracy = self._rolling_accuracy()
        if accuracy >= 0.8:
            self._difficulty_level = min(3, self._difficulty_level + 1)
        elif accuracy <= 0.4:
            self._difficulty_level = max(1, self._difficulty_level - 1)

    def _compute_reward(self, action: Label, sample: MessageSample) -> Reward:
        reason_parts: List[str] = []

        if action == sample.true_label:
            reward = 1.0
            reason_parts.append("correct")
            self._correct_streak += 1
        elif action == Label.SUSPICIOUS and sample.borderline_fraud:
            reward = 0.6 if sample.true_label == Label.FRAUD else 0.3
            reason_parts.append("cautious partial credit")
            self._correct_streak = 0
        else:
            reward = -1.0
            reason_parts.append("incorrect")
            self._correct_streak = 0

        key = f"{sample.id}:{int(action)}"
        if reward < 0:
            if self._mistake_memory.get(key, 0) > 0:
                reward -= 0.2
                reason_parts.append("repeated mistake penalty")
            self._mistake_memory[key] = self._mistake_memory.get(key, 0) + 1

        if self._correct_streak >= 3 and reward > 0:
            reward += 0.2
            reason_parts.append("consistency streak bonus")

        if action == Label.SUSPICIOUS:
            self._suspicious_actions += 1
        suspicious_ratio = self._suspicious_actions / (self._step_count + 1)
        if suspicious_ratio > 0.6:
            reward -= 0.1
            reason_parts.append("suspicious overuse penalty")

        return Reward(value=round(reward, 4), reason=", ".join(reason_parts))

    def step(self, action: int | Action) -> StepResult:
        if not self._samples:
            raise RuntimeError("Call reset() before step().")

        parsed_action = action.label if isinstance(action, Action) else Label(int(action))
        sample = self._samples[self._index]

        reward = self._compute_reward(parsed_action, sample)

        self._action_history.append(int(parsed_action))
        self._reward_history.append(reward.value)
        is_correct = int(parsed_action == sample.true_label)
        self._correct_history.append(is_correct)
        self._step_count += 1
        self._update_difficulty()

        self._index += 1
        done = self._index >= len(self._samples)

        next_sample = sample if done else self._samples[self._index]
        info = {
            "task_name": self.task_name,
            "true_label": int(sample.true_label),
            "predicted_label": int(parsed_action),
            "difficulty_level": self._difficulty_level,
            "rolling_accuracy": round(self._rolling_accuracy(), 4),
            "step_count": self._step_count,
        }

        return StepResult(
            observation=self._to_observation(next_sample),
            reward=reward,
            done=done,
            info=info,
        )

    def state(self) -> EnvState:
        if not self._samples:
            raise RuntimeError("Call reset() before state().")
        sample = self._samples[min(self._index, len(self._samples) - 1)]
        return EnvState(
            task_name=self.task_name,
            current_index=self._index,
            step_count=self._step_count,
            difficulty_level=self._difficulty_level,
            rolling_accuracy=round(self._rolling_accuracy(), 4),
            current_sample=sample,
            action_history=self._action_history,
            reward_history=self._reward_history,
            mistake_memory=self._mistake_memory,
        )
