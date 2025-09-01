# https://github.com/UniqueMR/Event-Causality-Identification/blob/main/model.py
import torch
import torch.nn.functional as F
import torch.nn as nn
from transformers import BertModel, RobertaModel

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
embedding_size = 768


class Base(nn.Module):
    def __init__(self, args):
        super().__init__()

        self.roberta_model = BertModel.from_pretrained(args.model_name).to(device)
        # self.roberta_model = RobertaModel.from_pretrained(args.model_name).to(device)
        for param in self.roberta_model.parameters():
            param.requires_grad = True
        
        self.drop = nn.Dropout(0.8)
        self.mlp = nn.Linear(2 * args.embedding_size, args.mlp_size).to(device)
        
        self.embed_size = args.embedding_size

    def forward(self, batch_arg, arg_mask, batch_e, batch_size):
        sent_emb = self.roberta_model(batch_arg, arg_mask)[0].to(device)
        # print(sent_emb.shape)  # torch.Size([16, 196, 768])
        event_pair_embed = torch.tensor([]).to(device)
    
        for i in range(batch_size):
            e_emb = self.extract_event(sent_emb[i], batch_e[i])
            if i == 0:
                event_pair_embed = e_emb
            else:
                event_pair_embed = torch.cat((event_pair_embed, e_emb))
        prediction = self.mlp(event_pair_embed)
        return prediction

    def extract_event(self, embed, event_idx):
        e1_start = event_idx[0]
        e1_end = event_idx[1]
        e2_start = event_idx[2]
        e2_end = event_idx[3]
        e1_embed = torch.zeros(1, self.embed_size).to(device)
        e2_embed = torch.zeros(1, self.embed_size).to(device)
        e1_num = e1_end - e1_start
        e2_num = e2_end - e2_start
        for i in range(e1_start, e1_end):
            e1_embed += embed[i]
        for j in range(e2_start, e2_end):
            e2_embed += embed[j]
        e1_embed = e1_embed / e1_num
        e2_embed = e2_embed / e2_num
        event_embed = torch.cat((e1_embed, e2_embed), dim=1).to(device)
        return event_embed


