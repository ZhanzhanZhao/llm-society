import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
from collections import deque

class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(QNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x):
        return self.net(x)

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return (np.array(state), np.array(action), np.array(reward), 
                np.array(next_state), np.array(done))

    def __len__(self):
        return len(self.buffer)

class IndependentDQNAgent:
    def __init__(self, config):
        """
        初始化现在接收一个 config 字典 (config['agent'])
        """
        self.state_dim = config['state_dim']
        self.action_dim = config['action_dim']
        self.gamma = config['gamma']
        self.lr = config['lr']
        self.tau = config.get('tau', 1.0) # 获取 Tau，默认为 1.0
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Networks
        self.q_net = QNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_net = QNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=self.lr)
        self.loss_fn = nn.MSELoss()
        
        self.replay_buffer = ReplayBuffer(config['buffer_size'])
        
        # Epsilon Parameters
        self.epsilon = config['epsilon_start']
        self.epsilon_min = config['epsilon_min']
        self.epsilon_decay = (config['epsilon_start'] - self.epsilon_min) / config['epsilon_anneal_steps']
        
        self.learn_step_counter = 0
        self.target_update_freq = 100

    def act_batch(self, obs_batch, is_training=True, eval_greedy=False):
        """
        eval_greedy=True: 强制使用 Argmax (通常用于评估)
        is_training=True: 使用 Epsilon-Greedy
        """
        n_agents = obs_batch.shape[0]
        obs_tensor = torch.FloatTensor(obs_batch).to(self.device)
        
        with torch.no_grad():
            q_values = self.q_net(obs_tensor)
            
        if is_training:
            # Epsilon-Greedy
            random_mask = np.random.random(n_agents) < self.epsilon
            random_actions = np.random.randint(0, self.action_dim, size=n_agents)
            greedy_actions = q_values.argmax(dim=1).cpu().numpy()
            actions = np.where(random_mask, random_actions, greedy_actions)
            return actions
        else:
            if eval_greedy:
                # 评估模式：纯贪婪策略，展示模型上限
                return q_values.argmax(dim=1).cpu().numpy()
            else:
                # 随机模式：Softmax 采样 (保留原逻辑用于分析分布)
                probs = F.softmax(q_values / self.tau, dim=1)
                actions = torch.multinomial(probs, num_samples=1).squeeze(1).cpu().numpy()
                return actions

    # ... learn, decay_epsilon 等方法保持不变 ...
    def learn(self, batch_size):
        if len(self.replay_buffer) < batch_size:
            return None
            
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        current_q = self.q_net(states).gather(1, actions)
        
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(1)[0].unsqueeze(1)
            target_q = rewards + self.gamma * max_next_q * (1 - dones)
            
        loss = self.loss_fn(current_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.learn_step_counter += 1
        if self.learn_step_counter % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
            
        return loss.item()

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon - self.epsilon_decay)