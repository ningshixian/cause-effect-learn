# -*- coding: utf-8 -*-arg

import numpy as np
import pickle as pkl
import json
import pandas as pd
import csv
from collections import Counter


ALL_TOPIC = [
    '1', '3', '4', '5', '7', 
    '8', '12', '13', '14', '16',
    '18', '19', '20', '22', '23', 
    '24', '30', '32', '33', '35',
    '37', '41'
]


def load_data(args):

    data = np.load('dataset/data_test.npy', allow_pickle=True).item()

    train_data = data['1'] + data['3'] + data['4'] + data['5'] + data['7'] + data['8'] + data['12'] + data['13'] + data['20'] + \
                 data['22'] + data['23'] + data['24'] + data['30'] + data['32'] + data['33'] + data['35']
    
    # 划分验证集（最后2个topic）
    dev_data = data['37'] + data['41']

    # 划分测试集（5-fold，随机 4个topic？）
    test_data = data['14'] + data['16'] + data['18'] + data['19']

    # # https://github.com/jcsun-00/KeAGN/blob/master/train_ESC.py
    # # 划分验证集（最后2个topic）
    # cv_set, dev_set = topic_split(data, ['37', '41'])
    # # 划分测试集使用的topic
    # cv_test_topic = np.split(np.array(ALL_TOPIC[:20]), 5)
    # # 将后2个topic作验证集，在前20个topic里进行交叉验证
    # for fold, test_topic in enumerate(cv_test_topic):
    #     print('{:=^75}'.format(f' Fold:{fold+1} (train) '))
    #     train_data, test_data = topic_split(cv_set, test_topic)
    #     train_data = neg_sampling(train_set, conf['neg_sam_rate'])  # 对训练集的负样本进行降采样

    return train_data, dev_data, test_data


if __name__ == "__main__":

    data = np.load('dataset/data_test.npy', allow_pickle=True).item()
    # print("数据类型:", type(data), type(data['1']))  # <class 'dict'> <class 'list'>
    
    print("topic 一共多少个？", len(data.keys()))  # 22
    print("分别是:", data.keys())
    print("将后2个topic(37/41) 作验证集，在前20个topic里进行交叉验证")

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

    topic = '3'
    print(f"以 topic {topic} 为例===============================")
    print(f"topic {topic} rel 统计 ", Counter([x[9] for x in data[topic]]))
    # Counter({'NONE': 4506, 'FALLING_ACTION': 346, 'PRECONDITION': 247})  
    # 由于原始 ESL 数据只提供了有因果关系的事件对（label=1），需要自行构造负例（label=0），topic 3 正负事件对的比例约 1:12
    # 猜测：针对每个PLOT_LINK，分别随机负采样 20 个event-pair，筛掉出现过的，保留剩下的作为 None！！！s
    
    print(f"一共 {len(data[topic])} event pairs")  # 5099
    print(f"  其中，intra {len([_ for _ in data[topic] if _[11]==_[13]])} 个")  # 661
    print(f"  其中，inter {len([_ for _ in data[topic] if _[11]!=_[13]])} 个")  # 4438
    print(f"每行(event pair)有 {len(data[topic][0])} 列")  # 16
    print(f"topic {topic} 输出前两行:", data[topic][:3])

    """
    # 每行数据的列含义:
    # 0 自增id           1 topic          2  topic_document
    # 3 e1_id           4 e2_id          5  xxx
    # 3 doc1_id         4 doc2_id        5  xxx
    # 6 xxxxxx          7 'treatment'    8  'treatment '
    # 9 rel            10 s_1           11 s_1_id
    # 12 s_2           13 s_2_id        14 e1_span        15 e2_span
    """
    
    # e1_id = data[topic][0][14]
    # e2_id = data[topic][0][15]
    # sentence1_id = data[topic][0][11]
    # sentence2_id = data[topic][0][13]
    # s_1 = data[topic][0][10]
    # s_2 = data[topic][0][12]
    # label = data[topic][0][9]

    test_data = data['14'] + data['16'] + data['18'] + data['19']
    print(f"test data rel 统计 ", Counter([x[9] for x in test_data]))

