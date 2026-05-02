# fjsp-drl: Graph Neural Network + Deep Reinforcement Learning for Flexible Job-Shop Scheduling

复现并改进 IEEE TII 论文 [Flexible Job Shop Scheduling via Graph Neural Network and Deep Reinforcement Learning](https://ieeexplore.ieee.org/document/9826438)（Song et al., 2022）。

```
@ARTICLE{9826438,  
   author={Song, Wen and Chen, Xinyang and Li, Qiqiang and Cao, Zhiguang},  
   journal={IEEE Transactions on Industrial Informatics},   
   title={Flexible Job Shop Scheduling via Graph Neural Network and Deep Reinforcement Learning},   
   year={2023}, volume={19}, number={2}, pages={1600-1610},  
   doi={10.1109/TII.2022.3189725}
}
```

---

## 改进概述 (this fork)

在原论文 HGNN+PPO 端到端框架基础上，提出三项递进式改进：

| 改进 | 说明 |
|------|------|
| **DRL-S 采样** | 将推理阶段由贪婪选择（DRL-G）替换为依概率采样（DRL-S），多次采样构建候选解池 |
| **局部搜索后处理** | 基于关键路径设计邻位交换与机器重指派算子，对 DRL-S 候选解进行局部寻优 |
| **动态温度采样** | 在 softmax 层引入多档温度系数（0.3~5.0），调控策略分布的陡峭程度，兼顾探索与利用 |

### 1005 数据集 (10×5) 完整测试结果

| 方法 | Avg Makespan | Std | vs DRL-G | vs DRL-S |
|------|:-----------:|:---:|:--------:|:--------:|
| 论文 DRL-G | 111.67 | — | — | — |
| 论文 DRL-G + LS | 102.05 | — | −9.62 | — |
| DRL-S (T=1.0, 50 samples) | 108.72 | 10.87 | −2.95 | — |
| DRL-S + Temp (5 temps) | 106.24 | 10.61 | −5.43 | −2.48 |
| **DRL-S + Temp + LS** | **96.00** | **12.28** | **−15.67** | **−12.72** |

- 最终方法 **96.00** 对比论文 DRL-G **111.67**：降低 **15.67 (14.0%)**
- 对比论文 DRL-G+LS **102.05**：降低 **6.05 (5.9%)**
- 温度采样贡献 **+2.48**，局部搜索贡献 **+10.24**

### 多温度消融

| 温度 T | 含义 | Avg Makespan |
|:------:|------|:-----------:|
| 0.3 | 偏贪婪（保守利用） | 129.50 |
| 0.7 | 略保守 | 131.40 |
| 1.0 | 标准 DRL-S | 136.40 |
| 2.0 | 略探索 | 140.40 |
| 5.0 | 高探索（多样化） | 144.30 |

> 低温单独表现更优，多温度组合提供多样化解池，联合 LS 后整体最优。

---

## 新增文件

```
local_search.py        # 局部搜索模块（关键路径 + 交换 + 重指派）
test_drls_ls.py        # DRL-S + 局部搜索测试
test_drls_temp_ls.py   # DRL-S + 温度采样 + 局部搜索测试
```

---

## 快速开始

### 环境要求

- Python ≥ 3.6, PyTorch ≥ 1.8, Gym ≥ 0.18
- numpy, pandas

### 目录结构

```
data/           训练实例（自动生成）
data_dev/       验证集
data_test/      测试集
env/            DRL 环境（Gymnasium）
graph/          图神经网络（GATedge + MLPsim）
save/           训练结果与模型保存
config.json     配置文件
PPO_model.py    HGNN + PPO 算法核心
train.py        训练脚本
test.py         测试脚本（DRL-G）
validate.py     验证脚本
local_search.py 局部搜索模块
```

### 训练

修改 `config.json` 配置参数后：
```bash
python train.py
```

### 测试

```bash
# DRL-G 贪婪策略
python test.py

# DRL-S + 局部搜索
python test_drls_ls.py

# DRL-S + 温度采样 + 局部搜索
python test_drls_temp_ls.py
```

### 引用

- https://github.com/zcaicaros/L2D
- https://github.com/yd-kwon/MatNet
