下面是一套可直接运行的最小工程，使用 **PyTorch** 从零实现一个迷你 Transformer 语言模型（中文注释很详细），并提供训练与推理脚本。

---

## 目录结构
```
mini_transformer/
├── README.md
├── requirements.txt
├── data.py
├── model.py
├── train.py
└── generate.py
```

> 运行顺序：先 `pip install -r requirements.txt`，再 `python train.py`，最后 `python generate.py` 做生成测试。

---

## requirements.txt
```txt
# 深度学习与数据处理
torch>=2.2
numpy>=1.24

# 仅用于可选的打印进度、格式等（非必须，可去掉）
tqdm>=4.66
```

---

## README.md
```markdown
# Mini Transformer（中文注释工程版）

一个从零实现的迷你 Transformer 语言模型，用极小的中文玩具语料做语言建模训练，并支持简单的自回归生成。

## 环境
```bash
pip install -r requirements.txt
```

## 训练
```bash
python train.py
```

## 生成测试
```bash
python generate.py
```

你可以在 `data.py` 中替换/扩充中文句子，或调整 `train.py` 里的超参数（层数、维度、学习率等）。
```

---

## data.py
```python
# -*- coding: utf-8 -*-
"""
数据与分词相关工具：
- 提供一个极简的中文玩具语料
- 字符级“分词器”：把文本映射为 token id 序列（即“序列”）
- PyTorch Dataset：产出 (x, y)，用于“下一个token预测”的语言建模
每行尽量给出中文注释，便于理解。
"""

from typing import List, Tuple
import torch
from torch.utils.data import Dataset

# =============================
# 1) 极简中文语料（公司知识库风格）
# =============================
CORPUS = [
    "请假流程是什么",
    "报销需要哪些材料",
    "什么是采购限额",
    "如何申请入职账号",
    "网络异常如何报修",
    "VPN 怎么连接",
    "年度绩效如何评定",
    "加班餐补在哪里申请",
    "忘记工号怎么办",
    "离职流程有哪些步骤",
]

# =============================
# 2) 构建字符级词表（带特殊符号）
# =============================
SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>"]  # PAD=补齐；BOS=序列开始；EOS=序列结束
ALL_CHARS = set("".join(CORPUS))                 # 从所有句子里收集去重后的字符
ITOS = SPECIAL_TOKENS + sorted(list(ALL_CHARS))   # id -> token 的映射表（索引即id）
STOI = {ch: i for i, ch in enumerate(ITOS)}       # token -> id 的映射字典
VOCAB_SIZE = len(ITOS)                            # 词表大小

# =============================
# 3) 编解码函数
# =============================

def encode(text: str) -> List[int]:
    """把一段中文转成 token id 序列：加上 <BOS> 开头与 <EOS> 结尾"""
    ids = [STOI["<BOS>"]] + [STOI[ch] for ch in text] + [STOI["<EOS>"]]
    return ids


def decode(ids: List[int]) -> str:
    """把 token id 序列还原成字符串（忽略特殊符号）"""
    tokens = [ITOS[i] for i in ids if ITOS[i] not in ("<PAD>", "<BOS>", "<EOS>")]
    return "".join(tokens)

# =============================
# 4) 语言模型样本：x是前缀，y是下一个token
# =============================

def build_lm_sample(text: str) -> Tuple[list, list]:
    """给定一句文本，返回 (x,y)：x为去掉最后一个token，y为去掉第一个token"""
    ids = encode(text)           # 例：BOS a b c EOS
    x = ids[:-1]                 # -> BOS a b c
    y = ids[1:]                  # -> a   b c EOS
    return x, y

# =============================
# 5) PyTorch 数据集（定长，PAD补齐）
# =============================

class ToyLMDataset(Dataset):
    """极简语言建模数据集：把若干句子打包为定长序列"""
    def __init__(self, texts: List[str], max_len: int = 24):
        self.max_len = max_len                      # 最大序列长度
        self.pad_id = STOI["<PAD>"]                # PAD 的 id
        self.samples = [build_lm_sample(t) for t in texts]  # 预先编码所有样本

    def __len__(self) -> int:
        return len(self.samples)                    # 样本数量

    def __getitem__(self, idx: int):
        x, y = self.samples[idx]                    # 取出一个样本的x/y列表
        x = x[: self.max_len]                       # 若过长则截断
        y = y[: self.max_len]
        pad_len = self.max_len - len(x)             # 需要补齐的长度
        x = x + [self.pad_id] * pad_len             # x 用 PAD 补齐
        y = y + [self.pad_id] * pad_len             # y 用 PAD 补齐
        return (
            torch.tensor(x, dtype=torch.long),      # 返回 PyTorch 张量（int64）
            torch.tensor(y, dtype=torch.long),
        )
```

---

## model.py
```python
# -*- coding: utf-8 -*-
"""
最小可用 Transformer 语言模型：
- 位置编码（正弦）
- Encoder 层：多头自注意力 + 前馈 + 残差 + LayerNorm
- 语言建模头：把隐藏向量映射回词表，做下一个token预测
参数尽量小，保证CPU也能快速跑通。
"""

import math
import torch
import torch.nn as nn
from typing import List, Tuple

# =============================
# 1) 正弦位置编码
# =============================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)                         # [max_len, d_model]
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # [max_len, 1]
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)               # 偶数维 sin
        pe[:, 1::2] = torch.cos(position * div_term)               # 奇数维 cos
        pe = pe.unsqueeze(0)                                       # [1, max_len, d_model]
        self.register_buffer("pe", pe)                             # 作为buffer保存（不训练）

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]，直接相加前 T 个位置编码
        return x + self.pe[:, : x.size(1), :]

# =============================
# 2) 编码器层：MHA + FFN + 残差 + LayerNorm
# =============================

class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask=None, key_padding_mask=None):
        # 自注意力（Q=K=V=x），返回输出与注意力权重
        attn_out, attn_w = self.self_attn(x, x, x, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=True)
        x = self.norm1(x + self.dropout(attn_out))  # 残差 + LN
        ffn_out = self.ffn(x)                       # 前馈
        x = self.norm2(x + self.dropout(ffn_out))   # 残差 + LN
        return x, attn_w

# =============================
# 3) 迷你 Transformer 语言模型
# =============================

class TinyTransformerLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4, num_layers: int = 1, d_ff: int = 128, max_len: int = 64, dropout: float = 0.1):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)                                         # token嵌入
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len)                               # 位置编码
        self.layers = nn.ModuleList([TransformerEncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(num_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size)                                            # 语言建模头

    def forward(self, x: torch.Tensor, key_padding_mask=None):
        h = self.tok_emb(x)                 # [B, T] -> [B, T, D]
        h = self.pos_enc(h)                 # 加位置编码
        attn_list: List[torch.Tensor] = []  # 存注意力权重，可选
        for layer in self.layers:           # 堆叠若干编码层
            h, attn = layer(h, key_padding_mask=key_padding_mask)
            attn_list.append(attn)
        logits = self.lm_head(h)            # [B, T, D] -> [B, T, V]
        return logits, attn_list
```

---

## train.py
```python
# -*- coding: utf-8 -*-
"""
训练脚本：
- 构造数据集与DataLoader
- 实例化模型/优化器/损失函数
- 进行若干epoch的训练（小模型 + 小数据，CPU也能很快跑完）
- 训练完会保存一个权重文件：mini_transformer.pt
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from data import CORPUS, ToyLMDataset, VOCAB_SIZE, STOI
from model import TinyTransformerLM

# ========== 1) 设备选择 ==========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备:", device)

# ========== 2) 数据与加载器 ==========
max_len = 24                                 # 序列最大长度
batch_size = 4                               # 批大小
train_ds = ToyLMDataset(CORPUS, max_len=max_len)
train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

# ========== 3) 模型与优化器 ==========
model = TinyTransformerLM(vocab_size=VOCAB_SIZE, d_model=64, n_heads=4, num_layers=1, d_ff=128, max_len=64, dropout=0.1).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
criterion = nn.CrossEntropyLoss(ignore_index=STOI["<PAD>"])  # 忽略PAD位置

# ========== 4) 训练循环 ==========
epochs = 6  # 轮数可适当增减
model.train()
for ep in range(1, epochs + 1):
    total_loss = 0.0
    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)
        logits, _ = model(x)                                 # 前向：得到 [B, T, V]
        loss = criterion(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))  # 计算交叉熵
        optimizer.zero_grad()                                 # 梯度清零
        loss.backward()                                       # 反向传播
        optimizer.step()                                      # 参数更新
        total_loss += loss.item()
    print(f"Epoch {ep}: loss = {total_loss / len(train_loader):.4f}")

# ========== 5) 保存权重 ==========
save_path = "mini_transformer.pt"
torch.save({"model": model.state_dict(), "config": {"vocab_size": VOCAB_SIZE}}, save_path)
print("已保存模型到:", save_path)
```

---

## generate.py
```python
# -*- coding: utf-8 -*-
"""
推理/生成脚本：
- 加载与训练时相同的模型结构
- 从保存的权重中恢复参数
- 提供一个简易的自回归生成函数：给定起始文本，续写若干字符
"""

import torch
import torch.nn.functional as F
from data import encode, decode, ITOS, STOI, VOCAB_SIZE
from model import TinyTransformerLM

# ========== 1) 设备 ==========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ========== 2) 加载模型权重 ==========
ckpt = torch.load("mini_transformer.pt", map_location=device)
model = TinyTransformerLM(vocab_size=VOCAB_SIZE, d_model=64, n_heads=4, num_layers=1, d_ff=128, max_len=64, dropout=0.1).to(device)
model.load_state_dict(ckpt["model"])  # 恢复参数
model.eval()

# ========== 3) 生成函数 ==========

def generate(prefix: str, max_new_tokens: int = 12) -> str:
    # 把前缀编码为id序列，并去掉最后的<EOS>（避免立刻结束）
    x_ids = encode(prefix)[:-1]
    for _ in range(max_new_tokens):
        x = torch.tensor([x_ids], dtype=torch.long, device=device)   # [1, T]
        with torch.no_grad():
            logits, _ = model(x)                                     # 前向：得到 [1, T, V]
        next_logits = logits[:, -1, :]                               # 仅取最后一个位置的分布
        probs = F.softmax(next_logits, dim=-1)                       # 归一化为概率
        next_id = torch.multinomial(probs, num_samples=1).item()     # 采样一个token id（带随机性）
        if next_id == STOI["<EOS>"]:
            break                                                    # 遇到<EOS>则停止
        if next_id == STOI["<PAD>"]:
            next_id = int(torch.argmax(probs, dim=-1).item())        # 若采到PAD则用最大概率替代
            if next_id == STOI["<EOS>"]:
                break
        x_ids.append(next_id)                                        # 把新token接到序列末尾
        if len(x_ids) > 60:
            break                                                    # 安全终止，防止死循环
    # 解码为字符串（去掉特殊符号）
    out = "".join(tok for tok in [ITOS[i] for i in x_ids] if tok not in ("<PAD>", "<BOS>", "<EOS>"))
    return out

# ========== 4) 试运行 ==========
if __name__ == "__main__":
    prompts = ["请假流程", "如何申请", "VPN", "离职流程"]
    for p in prompts:
        print("输入:", p, "| 续写:", generate(p, max_new_tokens=12))
```

