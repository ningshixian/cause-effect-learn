# https://github.com/ChaoLiang-HUST/ICCL/blob/a7e3b3479040b17baf87f96c5de6df5291ae91c7/load_data.py
import numpy as np
import random

# # 20个topic数据随机划分为5 fold 用于交叉验证（主题 '37' 和 '41' 固定用作验证集）
#   order(0) topic(1) document(2) event1_mid(3) event2_mid(4) event_type1(5)
#   event_type2(6) event_mention1(7) event_mention2(8) label(9)
#   sentence1(10) sentence1_id(11) sentence2(12) sentence2_id(13) event_id1(14) event_id2(15)

def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
setup_seed(2022)
# 设置随机种子，保证多次运行随机函数的结果是一样的

def load_data(args):
    # data = np.load('dataset/ESL_UniqueMR/data_test.npy', allow_pickle=True).item()
    data = np.load('dataset/ESL_ICCL/data.npy', allow_pickle=True).item()

    data_sample={}
    data_document={}
    for data_topic in data:
        data_document[data_topic] = transform_data(data[data_topic])

    # 数据集的划分
    trainAndtest_doc_dict = {}
    for topic in data_document:
        if topic != '37' and topic != '41':  # 最后2个topic作为验证集
            for doc in data_document[topic]:
                trainAndtest_doc_dict[doc] = data_document[topic][doc]
    
    # 将文档随机打乱，并将其分为 5 个 fold（折），用于交叉验证。
    doc_name = list(trainAndtest_doc_dict.keys())
    random.shuffle(doc_name)
    doc_num = len(doc_name)
    fold1_doc = doc_name[0 : int(doc_num / 5)]
    fold2_doc = doc_name[int(doc_num / 5) : int(doc_num / 5)*2]
    fold3_doc = doc_name[int(doc_num / 5)*2 : int(doc_num / 5)*3]
    fold4_doc = doc_name[int(doc_num / 5)*3 : int(doc_num / 5)*4]
    fold5_doc = doc_name[int(doc_num / 5)*4 :]
    fold1 = get_fold_data(trainAndtest_doc_dict, fold1_doc)
    fold2 = get_fold_data(trainAndtest_doc_dict, fold2_doc)
    fold3 = get_fold_data(trainAndtest_doc_dict, fold3_doc)
    fold4 = get_fold_data(trainAndtest_doc_dict, fold4_doc)
    fold5 = get_fold_data(trainAndtest_doc_dict, fold5_doc)

    sample_fold1 = negative_sampling_fold(fold1, args)
    sample_fold2 = negative_sampling_fold(fold2, args)
    sample_fold3 = negative_sampling_fold(fold3, args)
    sample_fold4 = negative_sampling_fold(fold4, args)
    sample_fold5 = negative_sampling_fold(fold5, args)

    # 训练集和测试集的划分
    if args.fold == 1:
        train_data = sample_fold2 + sample_fold3 + sample_fold4 + sample_fold5
        test_data = fold1

    elif args.fold == 2:
        train_data = sample_fold1 + sample_fold3 + sample_fold4 + sample_fold5
        test_data = fold2

    elif args.fold == 3:
        train_data = sample_fold1 + sample_fold2 + sample_fold4 + sample_fold5
        test_data = fold3

    elif args.fold == 4:
        train_data = sample_fold1 + sample_fold2 + sample_fold3 + sample_fold5
        test_data = fold4

    elif args.fold == 5:
        train_data = sample_fold1 + sample_fold2 + sample_fold3 + sample_fold4
        test_data = fold5

    # 主题 '37' 和 '41' 的数据作为验证集
    dev_data = data['37'] + data['41']

    return train_data, dev_data, test_data


def transform_data(data):
    """{文档ID: 该文档中的所有句子}"""
    data_transformed={}
    for sentence in data:
        if sentence[2] not in data_transformed:
            data_transformed[sentence[2]]=[]
        data_transformed[sentence[2]].append(sentence)
    return data_transformed


def negative_sampling(data, args):
    # 从数据集中筛选出负样本（NONE 标签的样本），并根据指定的采样率进行下采样
    # data_negative_num = 0
    # negative_sample = []
    # data_sample = []

    # 排除某些特定的文档（这些文档不包含正样本，因此不需要负采样）。
    exclude = ['1_6', '1_17', '4_6', '14_10', '32_7']

    # 筛选出负样本（NONE 标签的样本）
    negative_sample = [instance for instance in data if instance[2] not in exclude and instance[9] == 'NONE']
    # 负采样
    data_negative = np.random.choice([0, 1], size=len(negative_sample), p=[args.sample_rate, 1 - args.sample_rate])
    # 根据 data_negative 的值1决定是否将其加入 data_sample
    data_sample = [instance for instance in data if instance[9] != 'NONE' or instance[2] in exclude]
    data_sample.extend([negative_sample[i] for i in range(len(negative_sample)) if data_negative[i] == 1])
    return data_sample


def negative_sampling_fold(data, args):
    # 对每个 fold 的数据进行负采样，并将结果合并
    sampled_trasformed_data={}
    return_data=[]
    trasformed_data=transform_data(data)
    for document in trasformed_data:
        sampled_trasformed_data[document]=negative_sampling(trasformed_data[document],args)
    for sampled_document in sampled_trasformed_data:
        return_data+=sampled_trasformed_data[sampled_document]
    return return_data


def get_fold_data(trainAndtest_doc_dict,fold_doc):
    fold_doc.sort()
    fold = []
    for doc in fold_doc:
        fold += trainAndtest_doc_dict[doc]
    return fold


if __name__ == '__main__':

    # python ./data_util_iccl.py --sample_rate 0
    from parameter import parse_args
    args = parse_args()

    # 将数据分为5 fold 用于交叉验证
    for fold in range(1,2,3,4,5):
        args.fold = fold
        train_data, dev_data, test_data = load_data(args)
        np.save(f"dataset/ESL_ICCL/{fold}/train.npy", train_data)
        np.save(f"dataset/ESL_ICCL/{fold}/dev.npy", dev_data)
        np.save(f"dataset/ESL_ICCL/{fold}/test.npy", test_data)
