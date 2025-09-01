#==================================================================
# Graph Attention Network
# 源码地址: https://github.com/Diego999/pyGAT/blob/master/models.py
# https://github.com/UniqueMR/Event-Causality-Identification/blob/main/model.py
#==================================================================
import torch
import torch.nn.functional as F
import torch.nn as nn
from transformers import BertModel, RobertaModel

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
embedding_size = 768


class GAT(nn.Module):
    def __init__(self, args):
        super().__init__()
        '''
        initialize parameters
        '''
        self.embed_size = args.embedding_size
        self.out_features = 256
        self.alpha = 0.2

        '''
        initialize layers
        '''
        self.model = RobertaModel.from_pretrained(args.model_name).to(device)
        self.W = nn.Linear(self.embed_size, self.out_features)
        self.a_T = nn.Linear(2 * self.out_features, 1, bias = False)
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_T.weight)
        for param in self.model.parameters():
            param.requires_grad = True
        self.mlp = nn.Linear(self.out_features, args.mlp_size).to(device)

    def forward(self, batch_arg, arg_mask, batch_e, batch_size):
        sent_emb = self.model(batch_arg, arg_mask)[0].to(device)
        attention_emb = self.attention_cal(sent_emb, batch_e, batch_size)
        prediction = self.mlp(attention_emb)
        return prediction

    def generate_event_mask(self, embed, event_idx):
        node_length = len(embed)
        event_mask = torch.empty(node_length,node_length).fill_(0.1)
        e1_start = event_idx[0]
        e1_end = event_idx[1]
        e2_start = event_idx[2]
        e2_end = event_idx[3]
        for i in range(e1_start, e1_end):
            for j in range(e2_start, e2_end):
                event_mask[i][j] = 0.9
        return event_mask

    def attention_cal(self, sent_emb, batch_e, batch_size):
        event_pair_embed = torch.tensor([]).to(device)
        for i in range(batch_size):
            event_mask = self.generate_event_mask(sent_emb[i], batch_e[i]).to(device)
            N = sent_emb[i].size(0)
            Wh = self.W(sent_emb[i])
            H1 = Wh.unsqueeze(1).repeat(1,N,1)
            H2 = Wh.unsqueeze(0).repeat(N,1,1)
            attn_input = torch.cat([H1, H2], dim = -1)

            e = F.leaky_relu(self.a_T(attn_input).squeeze(-1), negative_slope = self.alpha) # [N, N]
            
            attn_mask = -1e18*torch.ones_like(e)
            masked_e = torch.where(event_mask > 0, e, attn_mask)
            attn_scores = F.softmax(masked_e, dim = -1) # [N, N]

            h_prime = torch.mm(attn_scores, Wh) # [N, F']
            h_prime = F.elu(h_prime) # [N, F']
            if i == 0:
                event_pair_embed = self.avg_pooling(h_prime).unsqueeze(0)
            else:
                event_pair_embed = torch.cat((event_pair_embed, self.avg_pooling(h_prime).unsqueeze(0)))
        return event_pair_embed