# LLM RL Stack

1. `classic_rl/`
   - `DQN`: 离散动作值函数方法
   - `PPO`: 稳定的一阶策略梯度方法
   - `TRPO`: 基于 KL 约束的二阶近似策略优化
   - `TD3`: 连续动作空间的确定性 actor-critic
2. `rlhf_ppo/`
   - `reward model` 的偏好数据训练
   - 基于 reward model 的 PPO 式 RLHF
   - 对接 `verl` 的配置与启动脚本

## 安装

```bash
python3 -m pip install -e .
```

## 经典 RL

### DQN

```bash
python3 -m classic_rl.run dqn --env-id CartPole-v1
```

### PPO

```bash
python3 -m classic_rl.run ppo --env-id Pendulum-v1
```

### TRPO

```bash
python3 -m classic_rl.run trpo --env-id Pendulum-v1
```

### TD3

```bash
python3 -m classic_rl.run td3 --env-id Pendulum-v1
```

## RLHF + PPO

### 1. 训练 Reward Model

偏好数据格式示例见 [preference_demo.jsonl](/Users/jiahui.zhu/Desktop/llm_project/rlhf_ppo/preference_demo.jsonl)。

```bash
python3 -m rlhf_ppo.train_reward_model \
  --train-file rlhf_ppo/preference_demo.jsonl \
  --model-name distilbert-base-uncased \
  --output-dir outputs/reward_model
```

### 2. PPO-RLHF

```bash
python3 -m rlhf_ppo.ppo_rlhf \
  --policy-model distilgpt2 \
  --reward-model-path outputs/reward_model
```

### 3. verl 入口

`verl` 官方仓库入口通常使用 `python -m verl.trainer.main_ppo ...`。本项目提供：

- [verl_ppo_example.yaml](/Users/jiahui.zhu/Desktop/llm_project/rlhf_ppo/verl_ppo_example.yaml)
- [verl_train_ppo.py](/Users/jiahui.zhu/Desktop/llm_project/rlhf_ppo/verl_train_ppo.py)

用于解释 actor / ref / critic / reward model 的配置关系，以及如何把 reward model 接到 PPO 训练流程中。
