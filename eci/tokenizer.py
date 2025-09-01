# https://github.com/UniqueMR/Event-Causality-Identification/blob/main/tokenizer.py
import torch
from transformers import RobertaTokenizer
from transformers import BertTokenizer
from parameter import parse_args
args = parse_args()  # load parameters

# 选择并加载相应的Tokenizer（RoBERTa或BERT）
if "roberta" in args.model_name:
    tokenizer = RobertaTokenizer.from_pretrained(args.model_name)
elif "bert" in args.model_name:
    tokenizer = BertTokenizer.from_pretrained(args.model_name)

# 定义了一个特殊标记<event>，并将其添加到Tokenizer的词汇表中
special_token = '<event>'   # '<s>'
tokenizer.add_tokens([special_token])
# # 检查新词汇是否在词表中添加成功
# print(special_token in tokenizer.get_vocab())
# print(tokenizer.encode(special_token, add_special_tokens=False))
special_token_id = tokenizer.convert_tokens_to_ids(special_token)   # 获取该特殊标记的ID
print(f"The token ID for '{special_token}' is: {special_token_id}")


def delete_tokens(arg_idx, arg_mask, index, idx):
    """该函数用于删除输入序列中的特定标记（<event>）。
    arg_idx是输入的token ID序列，arg_mask是注意力掩码。
    index参数用于指定要删除的标记的位置，idx是要删除的标记的ID。
    函数返回删除标记后的序列、掩码以及删除的标记的位置。
    """
    arg_idx = torch.LongTensor(arg_idx)
    temp = torch.nonzero(arg_idx == idx, as_tuple=False)  # idx=0 表示<event>标签的 token_id，即找出 event 的start和end位置！
    # print(temp)  # tensor([[ 0,  0],[ 0,  5],[ 0,  7],[ 0, 34], [ 所在行, 所在列]])
    indices = temp[index][1]
    arg_i = torch.cat((arg_idx[0][:indices], arg_idx[0][indices + 1:]))
    arg_m = torch.cat((arg_mask[0][:indices], arg_mask[0][indices + 1:]))
    return arg_i.unsqueeze(0), arg_m.unsqueeze(0), indices.item()


# tokenize sentence and get event idx
def get_batch(arg, indices):
    batch_idx = []
    batch_mask = []
    batch_event = []
    label_b = []
    clabel_b = []  # # all_clabel_t=1 表示跨句(cross)，all_clabel_t=0 表示同一句(intra)

    for idx in indices:
        label_1 = 1
        clabel_1 = 1
        front = 1
        e1_id = arg[idx][14]
        e2_id = arg[idx][15]
        sentence1_id = arg[idx][11]
        sentence2_id = arg[idx][13]
        s_1 = arg[idx][10]
        s_2 = arg[idx][12]
        s_1 = s_1.split()[0:int(args.plm_len/2)]
        s_2 = s_2.split()[0:int(args.plm_len/2)]
        e1_id = e1_id.split("_")
        e2_id = e2_id.split("_")
        if sentence1_id == sentence2_id:
            clabel_1 = 0
            if int(e1_id[1]) > int(e2_id[1]):
                s_1.insert(int(e1_id[1]), '<event>')
                s_1.insert(int(e1_id[1]) + len(e1_id), '<event>')
                s_1.insert(int(e2_id[1]), '<event>')
                s_1.insert(int(e2_id[1]) + len(e2_id), '<event>')
                front = 2
            else:
                s_1.insert(int(e2_id[1]) , '<event>')
                s_1.insert(int(e2_id[1]) + len(e2_id), '<event>')
                s_1.insert(int(e1_id[1]), '<event>')
                s_1.insert(int(e1_id[1]) + len(e1_id), '<event>')
                front = 1
            s_1 = " ".join(s_1)
            s_1 = s_1.replace(' <event>', '<event>')  # 有点不对？
            if int(e1_id[1]) == 0 or int(e2_id[1]) == 0:
                s_1 = s_1.replace('<event> ', '<event>', 1)
            encode_dict = tokenizer.encode_plus(
                s_1,
                add_special_tokens=True,  # 添加 [CLS] 和 [SEP]
                padding='max_length',     # 填充到最大长度
                max_length=args.plm_len,
                truncation=True,          # 截断超出部分
                pad_to_max_length=True,
                return_attention_mask=True,
                return_tensors='pt'       # 返回 PyTorch tensor
            )   # 可选返回input_ids && attention_mask && token_type_ids
        else:
            s_1.insert(int(e1_id[1]), '<event>')
            s_1.insert(int(e1_id[1]) + len(e1_id), '<event>')
            s_2.insert(int(e2_id[1]), '<event>')
            s_2.insert(int(e2_id[1]) + len(e2_id), '<event>')
            s_1 = " ".join(s_1)
            s_2 = " ".join(s_2)
            s_1 = s_1.replace(' <event>', '<event>')
            s_2 = s_2.replace(' <event>', '<event>')
            if int(e1_id[1]) == 0:
                s_1 = s_1.replace('<event> ', '<event>', 1)
            if int(e2_id[1]) == 0:
                s_2 = s_2.replace('<event> ', '<event>', 1)
            if sentence1_id < sentence2_id:
                front = 1
                encode_dict = tokenizer.encode_plus(
                    s_1,
                    text_pair=s_2,
                    add_special_tokens=True,  # 添加 [CLS] 和 [SEP]
                    padding='max_length',     # 填充到最大长度
                    max_length=args.plm_len,
                    truncation=True,          # 截断超出部分
                    pad_to_max_length=True,
                    return_attention_mask=True,
                    return_tensors='pt'       # 返回 PyTorch tensor
                )   # 可选返回input_ids && attention_mask && token_type_ids
            else:
                front = 2
                encode_dict = tokenizer.encode_plus(
                    s_2,
                    text_pair=s_1,
                    add_special_tokens=True,  # 添加 [CLS] 和 [SEP]
                    padding='max_length',     # 填充到最大长度
                    max_length=args.plm_len,
                    truncation=True,          # 截断超出部分
                    pad_to_max_length=True,
                    return_attention_mask=True,
                    return_tensors='pt'       # 返回 PyTorch tensor
                )   # 可选返回input_ids && attention_mask && token_type_ids
        
        arg_1_idx = encode_dict['input_ids']
        arg_1_mask = encode_dict['attention_mask']

        # 删除<event>标记并记录位置
        if clabel_1 == 0:
            if front == 1:
                arg_1_idx, arg_1_mask, v1 = delete_tokens(arg_1_idx, arg_1_mask, 0, special_token_id)
                arg_1_idx, arg_1_mask, v2 = delete_tokens(arg_1_idx, arg_1_mask, 0, special_token_id)
                arg_1_idx, arg_1_mask, v3 = delete_tokens(arg_1_idx, arg_1_mask, 0, special_token_id)
                arg_1_idx, arg_1_mask, v4 = delete_tokens(arg_1_idx, arg_1_mask, 0, special_token_id)
            else:
                arg_1_idx, arg_1_mask, v3 = delete_tokens(arg_1_idx, arg_1_mask, 0, special_token_id)
                arg_1_idx, arg_1_mask, v4 = delete_tokens(arg_1_idx, arg_1_mask, 0, special_token_id)
                arg_1_idx, arg_1_mask, v1 = delete_tokens(arg_1_idx, arg_1_mask, 0, special_token_id)
                arg_1_idx, arg_1_mask, v2 = delete_tokens(arg_1_idx, arg_1_mask, 0, special_token_id)
        else:
            if front == 1:
                arg_1_idx, arg_1_mask, v1 = delete_tokens(arg_1_idx, arg_1_mask, 0, special_token_id)
                arg_1_idx, arg_1_mask, v2 = delete_tokens(arg_1_idx, arg_1_mask, 0, special_token_id)
                arg_1_idx, arg_1_mask, v3 = delete_tokens(arg_1_idx, arg_1_mask, 0, special_token_id)
                arg_1_idx, arg_1_mask, v4 = delete_tokens(arg_1_idx, arg_1_mask, 0, special_token_id)
            else:
                arg_1_idx, arg_1_mask, v3 = delete_tokens(arg_1_idx, arg_1_mask, 0, special_token_id)
                arg_1_idx, arg_1_mask, v4 = delete_tokens(arg_1_idx, arg_1_mask, 0, special_token_id)
                arg_1_idx, arg_1_mask, v1 = delete_tokens(arg_1_idx, arg_1_mask, 0, special_token_id)
                arg_1_idx, arg_1_mask, v2 = delete_tokens(arg_1_idx, arg_1_mask, 0, special_token_id)
        arg_e_idx1 = torch.tensor([[v1, v2, v3, v4]])

        # 生成标签
        if arg[idx][9] == 'NONE':
            label_1 = 0
        label_b.append(label_1)
        clabel_b.append(clabel_1)

        if len(batch_idx) == 0:
            batch_idx = arg_1_idx
            batch_mask = arg_1_mask
            batch_event = arg_e_idx1
        else:
            batch_idx = torch.cat((batch_idx, arg_1_idx), dim=0)
            batch_mask = torch.cat((batch_mask, arg_1_mask), dim=0)
            batch_event = torch.cat((batch_event, arg_e_idx1), dim=0)
    
    return batch_idx, batch_mask, batch_event, label_b, clabel_b