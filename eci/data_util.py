# https://github.com/UniqueMR/Event-Causality-Identification/blob/main/load_data.py

import numpy as np
import pickle as pkl
import json
import pandas as pd
import csv
from collections import Counter

# 人工划分训练/验证/测试集

ALL_TOPIC = [
    '1', '3', '4', '5', '7', 
    '8', '12', '13', '14', '16',
    '18', '19', '20', '22', '23', 
    '24', '30', '32', '33', '35',
    '37', '41'
]


def load_data(args):

    # data = np.load('dataset/ESL_UniqueMR/data_test.npy', allow_pickle=True).item()
    data = np.load('dataset/ESL_ICCL/data.npy', allow_pickle=True).item()

    train_data = data['1'] + data['3'] + data['4'] + data['5'] + data['7'] + data['8'] + data['12'] + data['13'] + data['20'] + \
                 data['22'] + data['23'] + data['24'] + data['30'] + data['32'] + data['33'] + data['35']
    
    # 划分验证集（最后2个topic）
    dev_data = data['37'] + data['41']

    # 划分测试集（5-fold，随机 4个topic？）
    test_data = data['14'] + data['16'] + data['18'] + data['19']
    # print(f"test_data rel 统计 ", Counter([x[9] for x in test_data]))
    # # test_data rel 统计  Counter({'NONE': 5842})  # 全为非因果？？？

    return train_data, dev_data, test_data


if __name__ == "__main__":

    data = np.load('dataset/ESL_ICCL/data.npy', allow_pickle=True).item()
    # print("数据类型:", type(data), type(data['1']))  # <class 'dict'> <class 'list'>
    
    print("topic 一共多少个？", len(data.keys()))  # 22
    # print("分别是:", data.keys())
    print("  将后2个topic(37/41) 作验证集，在前20个topic里进行交叉验证")

    print(f"rel 统计 ", Counter([x[9] for t in data for x in data[t]]))

    nb_event_pair_intra, nb_event_pair_inter = 0,0
    nb_causal_event_pair_intra, nb_causal_event_pair_inter = 0,0
    for topic in data:
        for x in data[topic]:
            if x[13]==x[11]:
                nb_event_pair_intra += 1
                if x[9].lower() != 'none':
                    nb_causal_event_pair_intra += 1
            else:
                nb_event_pair_inter += 1
                if x[9].lower() != 'none':
                    nb_causal_event_pair_inter += 1 
                    
    print(f"一共 {nb_event_pair_intra} intra event pairs，其中 {nb_causal_event_pair_intra} 因果事件对")  # 5099
    print(f"一共 {nb_event_pair_inter} inter event pairs，其中 {nb_causal_event_pair_inter} 因果事件对")  # 5099
    print('\n')

    test_data = data['14'] + data['16'] + data['18'] + data['19']
    print(f"test data rel 统计 ", Counter([x[9] for x in test_data]))
    # test data rel 统计  Counter({'NONE': 4712, 'FALLING_ACTION': 613, 'PRECONDITION': 517})

    """
    topic 一共多少个？ 22
        将后2个topic(37/41) 作验证集，在前20个topic里进行交叉验证
    rel 统计  Counter({'NONE': 48477, 'FALLING_ACTION': 2870, 'PRECONDITION': 2689, 'null': 20})
    
    # 一共 7805 intra event pairs，其中 1400 因果事件对
    # 一共 46251 inter event pairs，其中 3049 因果事件对
    一共 7805 intra event pairs，其中 1746 因果事件对（1770）
    一共 46251 inter event pairs，其中 3833 因果事件对（3855）
    """

    topic = '3'
    print(f"以 topic {topic} 为例===============================")
    print(f"每行(event pair)有 {len(data[topic][0])} 列")  # 16
    print(f"topic={topic},输出第一行\n", data[topic][0])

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
