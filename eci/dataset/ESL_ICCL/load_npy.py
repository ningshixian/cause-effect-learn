import numpy as np
from collections import Counter

"""每行数据的列含义:
0 l_number         # 自增id 
1 topic_Id
2 document_Id
3 mention1_Id
4 mention2_Id
5 nodeName1
6 nodeName2
7 token_1           # e1
8 token_2           # e2
9 relation          # label
10 sentence_of_1    # s1
11 sentence_Id_1    # s1_id
12 sentence_of_2    # s2
13 sentence_Id_2    # s2_id
14 token_1_id       # e1_id
15 token_2_id       # e2_id
"""

data = np.load('data.npy', allow_pickle=True).item()
print("数据类型:", type(data), type(data['1']))  # <class 'dict'> <class 'list'>

print("topic 一共多少个？", len(data.keys()))  # 22
print("分别是:", data.keys())
print("  将后2个topic(37/41) 作验证集，在前20个topic里进行交叉验证\n")

print(f"rel 统计 ", Counter([x[9] for t in data for x in data[t]]))
# rel 统计  Counter({'NONE': 48477, 'FALLING_ACTION': 2870, 'PRECONDITION': 2689, 'null': 20})

nb_event_pair_intra, nb_event_pair_inter = 0,0
nb_causal_event_pair_intra, nb_causal_event_pair_inter = 0,0
for topic in data:
    for x in data[topic]:
        if x[13]==x[11]:
            nb_event_pair_intra += 1
            if x[9].lower().strip() != 'none':
                nb_causal_event_pair_intra += 1
        else:
            nb_event_pair_inter += 1
            if x[9].lower().strip() != 'none':
                nb_causal_event_pair_inter += 1 
                
print(f"一共 {nb_event_pair_intra} intra event pairs，其中 {nb_causal_event_pair_intra} 因果事件对")  
print(f"一共 {nb_event_pair_inter} inter event pairs，其中 {nb_causal_event_pair_inter} 因果事件对")  
# 一共 7805 intra event pairs，其中 1746 因果事件对
# 一共 46251 inter event pairs，其中 3833 因果事件对
print('\n')

# =========================================== #

topic = '3'
print(f"以 topic {topic} 为例===============================")
print(f"每行(event pair)有 {len(data[topic][0])} 列")  # 16
print(f"topic={topic},输出第一行\n", data[topic][0])
# (3405, '3', '3_1', 0, 1, 'ACTION_OCCURRENCE', 'ACTION_OCCURRENCE', 'attack ', 'injured ', 'NONE', 'She survived the attack . ', 8, 'Comeaux also injured a man who was visiting another inmate at the time and tried to stop the attack . ', 9, '_3', '_2')
