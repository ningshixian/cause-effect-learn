# ==================================
# 基础模型
# https://github.com/UniqueMR/Event-Causality-Identification/blob/main/model.py
# ==================================
import torch
import torch.nn.functional as F
import torch.nn as nn
from transformers import BertModel, RobertaModel

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
embedding_size = 768


class Bert(nn.Module):
    def __init__(self, args):
        super().__init__()
        # 加载预训练模型
        if "roberta" in args.model_name:
            self.model = RobertaModel.from_pretrained(args.model_name).to(device)
        elif "bert" in args.model_name:
            self.model = BertModel.from_pretrained(args.model_name).to(device)
        
        # 默认情况下，模型的所有参数都是可训练的
        for param in self.model.parameters():
            param.requires_grad = True
        
        self.dropout_rate = 0.4  # 初始Dropout比例
        self.drop = nn.Dropout(self.dropout_rate)  # 防止过拟合
        self.mlp = nn.Linear(2 * args.embedding_size, args.mlp_size).to(device)
        
        self.embed_size = args.embedding_size
    
    def freeze_all(self):
        """冻结所有参数"""
        for name, param in self.model.named_parameters():
            param.requires_grad = False
    
    def unfreeze_layers(self, layers):
        """解冻指定层的参数"""
        for layer in layers:
            for name, param in self.model.named_parameters():
                if f"{layer}" in name:
                    param.requires_grad = True
    
    def adjust_dropout(self, epoch, max_epoch):
        # 根据训练阶段动态调整Dropout比例
        self.dropout_rate = max(0.1, 0.4 - 0.3 * (epoch / max_epoch))
        self.drop.p = self.dropout_rate

    def forward(self, batch_inputs, arg_mask, batch_e, batch_size):
        # 获取句子嵌入
        sent_emb = self.model(batch_inputs, arg_mask)[0].to(device)
        # print(f"Sentence embedding shape: {sent_emb.shape}")  # ([16, 196, 768])
        
        # 提取事件对嵌入
        event_pair_embed = self.extract_event(sent_emb, batch_e)
        # print(f"Event pair embedding shape: {event_pair_embed.shape}")  # ([16, 2304])
        
        # 分类
        prediction = self.mlp(event_pair_embed)  # 2分类 
        return prediction

    def extract_event(self, embed, event_idx):
        # 批处理抽取事件嵌入
        # event_idx: [batch_size, 4] 表示每个样本的 e1_start, e1_end, e2_start, e2_end
        e1_start = event_idx[:, 0]
        e1_end = event_idx[:, 1]
        e2_start = event_idx[:, 2]
        e2_end = event_idx[:, 3]
        
        # 计算事件1和事件2的嵌入(多个平均)
        e1_embed = torch.stack([embed[i, s:e].mean(dim=0) for i, (s, e) in enumerate(zip(e1_start, e1_end))])  # .to(device)
        e2_embed = torch.stack([embed[i, s:e].mean(dim=0) for i, (s, e) in enumerate(zip(e2_start, e2_end))])  # .to(device)
        
        # 拼接事件1和事件2的嵌入
        event_embed = torch.cat((e1_embed, e2_embed), dim=1).to(device)  # 拼接 e1&e2
        return event_embed


# [CLS] + [E1] + [E2]
class BertCLS(nn.Module):
    def __init__(self, args):
        super().__init__()
        # 加载预训练模型
        if "roberta" in args.model_name:
            self.model = RobertaModel.from_pretrained(args.model_name).to(device)
        elif "bert" in args.model_name:
            self.model = BertModel.from_pretrained(args.model_name).to(device)
        
        # 默认情况下，模型的所有参数都是可训练的
        for param in self.model.parameters():
            param.requires_grad = True
        
        self.dropout_rate = 0.4  # 初始Dropout比例
        self.drop = nn.Dropout(self.dropout_rate)  # 防止过拟合
        self.mlp = nn.Linear(3 * args.embedding_size, args.mlp_size).to(device)
        
        self.embed_size = args.embedding_size

    def forward(self, batch_inputs, arg_mask, batch_e, batch_size):
        # 获取句子嵌入
        sent_emb = self.model(batch_inputs, arg_mask)[0].to(device)
        # print(f"Sentence embedding shape: {sent_emb.shape}")  # ([16, 196, 768])
        
        # 提取事件对嵌入
        event_pair_embed = self.extract_event(sent_emb, batch_e)
        # print(f"Event pair embedding shape: {event_pair_embed.shape}")  # ([16, 2304])
        
        # 分类
        prediction = self.mlp(event_pair_embed)  # 2分类 
        return prediction

    def extract_event(self, embed, event_idx):
        """
        提取事件对嵌入，并加入 [CLS] 向量。
        :param embed: 句子嵌入向量，形状为 [batch_size, sequence_length, embedding_size]
        :param event_idx: 事件索引，形状为 [batch_size, 4]，表示每个样本的 e1_start, e1_end, e2_start, e2_end
        :return: 事件对嵌入，形状为 [batch_size, 3 * embedding_size]
        """
        # 提取 [CLS] 向量（每个句子的第一个向量）
        cls_embed = embed[:, 0, :]  # 形状为 [batch_size, embedding_size]

        e1_start = event_idx[:, 0]
        e1_end = event_idx[:, 1]
        e2_start = event_idx[:, 2]
        e2_end = event_idx[:, 3]
        
        # 计算事件1和事件2的嵌入(多个平均)
        e1_embed = torch.stack([embed[i, s:e].mean(dim=0) for i, (s, e) in enumerate(zip(e1_start, e1_end))])  # .to(device)
        e2_embed = torch.stack([embed[i, s:e].mean(dim=0) for i, (s, e) in enumerate(zip(e2_start, e2_end))])  # .to(device)
        
        # 拼接 [CLS] 向量、事件1和事件2的嵌入
        event_embed = torch.cat((cls_embed, e1_embed, e2_embed), dim=1).to(device)  # 形状为 [batch_size, 3 * embedding_size]
        return event_embed
