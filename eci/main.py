# https://github.com/UniqueMR/Event-Causality-Identification/blob/main/model.py
import time
import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import random
import numpy as np
import torch
import torch.nn as nn
import logging
import tqdm
from datetime import datetime
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.metrics import classification_report
# from torch.utils.tensorboard import SummaryWriter

from evaluation import calculate, compute_f1
# from data_util import load_data
# from model import Base,modified_with_lstm, modified_with_attention_mask
from data_util_iccl import load_data
from model.base_bert import Bert, BertCLS
from model.base_gat import GAT
import tokenizer
from tokenizer import get_batch
from parameter import parse_args
args = parse_args()  # load parameters

# ---------- GPU set ---------- 
# os.environ['CUDA_VISIBLE_DEVICES'] = '1'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.cuda.empty_cache()

# ---------- create results file ---------- 
if not os.path.exists(args.log):
    os.mkdir(args.log) 
t = time.strftime('%Y-%m-%d %H_%M_%S', time.localtime())
args.log = args.log + t + '.txt'

# ---------- Run logging Set ---------- 
for name in logging.root.manager.loggerDict:
    if 'transformers' in name:
        logging.getLogger(name).setLevel(logging.CRITICAL)
logging.basicConfig(format='%(message)s', level=logging.INFO,
                    filename=args.log,
                    filemode='w')
logger = logging.getLogger(__name__)
def printlog(message: object, printout: object = True) -> object:
    if printout:
        print(message)
    logger.info(message)

# ---------- set seed for random number ---------- 
def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
setup_seed(args.seed)

# ---------- load data tsv file ---------- 
printlog('Loading data')
train_data, dev_data, test_data = load_data(args)
train_size = len(train_data)  # 42093
dev_size = len(dev_data)      # 6121
test_size = len(test_data)    # 5842
print("train_size, dev_size, test_size: ", train_size, dev_size, test_size)
print('Data loaded')

# ---------- network ----------
if args.model == 'base':
    net = BertCLS(args).to(device)
elif args.model == 'gat':
    net = GAT(args).to(device)
else:
    print('model name error!')
    breakpoint()

optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr)
cross_entropy = nn.CrossEntropyLoss().to(device)  # 自带 softmax

# save model and result
best_intra = {'epoch': 0, 'p': 0, 'r': 0, 'f1': 0}
best_cross = {'epoch': 0, 'p': 0, 'r': 0, 'f1': 0}
best_intra_cross = {'epoch': 0, 'p': 0, 'r': 0, 'f1': 0}
dev_best_intra_cross = {'epoch': 0, 'p': 0, 'r': 0, 'f1': 0}

best_epoch = 0
printlog('batch_size:{}'.format(args.batch_size))
printlog('num_epoch: {}'.format(args.num_epoch))
printlog('initial_lr: {}'.format(args.lr))
printlog('seed: {}'.format(args.seed))
printlog('mlp_size: {}'.format(args.mlp_size))
printlog('\n')

printlog('Start training ...')
breakout = 0


# intra- inter- all 三个维度打分
def scoring(all_label, all_predt, all_clabel, epoch, printlog):
    for target_label_id in [0,1]:
        printlog(f"Label-{target_label_id}:")
        d_1, d_2, d_3, dev_intra, dev_cross = calculate(all_label, all_predt, all_clabel, epoch, printlog, target_label_id)
        # # all
        # p, r, f, d_1, d_2, d_3 = compute_f1(all_label, all_predt, target_label_id)
        dev_intra_cross = {
            'epoch': epoch,
            # average=None 表示返回每个类的分数
            'p': precision_score(all_label, all_predt, average=None)[target_label_id],
            'r': recall_score(all_label, all_predt, average=None)[target_label_id],
            'f1': f1_score(all_label, all_predt, average=None)[target_label_id]
        }
        dev_intra_cross = {k: round(v, 4) for k, v in dev_intra_cross.items()}
        printlog('\tINTRA + CROSS:')
        printlog("\t\tTP: {}, TP+FP: {}, TP+FN: {}".format(d_1, d_2, d_3))
        printlog("\t\tprecision score: {}".format(dev_intra_cross['p']))
        printlog("\t\trecall score: {}".format(dev_intra_cross['r']))
        printlog("\t\tf1 score: {}".format(dev_intra_cross['f1']))

    report = classification_report(all_label, all_predt)
    printlog(f'分类报告：\n{report}')

    return dev_intra, dev_cross, dev_intra_cross


# --------------------  epoch  --------------------
for epoch in range(args.num_epoch):
    print('=' * 20)
    printlog('Epoch: {}'.format(epoch))
    torch.cuda.empty_cache()

    all_indices = torch.randperm(train_size).split(args.batch_size)
    loss_epoch = 0.0
    acc = 0.0

    start = time.time()

# --------------------  train  --------------------
    net.train()
    progress = tqdm.tqdm(total=len(train_data) // args.batch_size + 1, ncols=75,
                         desc='Train {}'.format(epoch))
    total_step = len(train_data) // args.batch_size + 1
    step = 0
    for i, batch_indices in enumerate(all_indices, 1):
        progress.update(1)
        # get a batch of wordvecs
        # e_idx --> batch_event
        batch_arg, mask_arg, e_idx, label, clabel = get_batch(train_data, batch_indices)

        batch_arg = batch_arg.to(device)
        mask_arg = mask_arg.to(device)
        e_idx = e_idx.to(device)
        length = len(batch_indices)
        
        # fed data into network
        prediction = net(batch_arg, mask_arg, e_idx, length)

        predt = torch.argmax(prediction, dim=1).detach()
        label = torch.LongTensor(label).to(device)
        num_correct = (predt == label).sum()
        acc += num_correct.item()

        # loss
        loss = cross_entropy(prediction, label)

        # optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        step += 1

        # report loss & acc
        loss_epoch += loss.item()
        if i % (3000 // args.batch_size) == 0:
            printlog('loss={:.4f}, acc={:.4f}'.format(
                loss_epoch / (3000 // args.batch_size), acc / 3000,))
            loss_epoch = 0.0
            acc = 0.0  # micro precision
    
    progress.close()
    printlog("Training TIME: {:.2f}s".format(time.time() - start))
    printlog('Training EPOCH : {}'.format(epoch))

# --------------------  dev  --------------------
    all_indices = torch.randperm(dev_size).split(args.batch_size)
    all_label = []
    all_predt = []
    all_clabel = []

    progress = tqdm.tqdm(total=len(dev_data) // args.batch_size + 1, ncols=75,
                          desc='Eval {}'.format(epoch))

    net.eval()
    for batch_indices in all_indices:
        progress.update(1)

        # get a batch of dev_data
        batch_arg, mask_arg, e_idx, label, clabel = get_batch(dev_data, batch_indices)

        batch_arg = batch_arg.to(device)
        mask_arg = mask_arg.to(device)
        e_idx = e_idx.to(device)
        length = len(batch_indices)

        # fed data into network
        prediction = net(batch_arg, mask_arg, e_idx, length)
        predt = torch.argmax(prediction, dim=1).detach().cpu().tolist()
        all_label += label
        all_predt += predt
        all_clabel += clabel

    progress.close()

# --------------------  test  --------------------    
    all_indices = torch.arange(test_size).split(args.batch_size)
    all_label_t = []
    all_predt_t = []
    all_clabel_t = []
    acc = 0.0

    progress = tqdm.tqdm(total=len(test_data) // args.batch_size + 1, ncols=75,
                         desc='Eval {}'.format(epoch))

    net.eval()
    for batch_indices in all_indices:
        progress.update(1)

        # get a batch of dev_data
        batch_arg, mask_arg, e_idx, label, clabel = get_batch(test_data, batch_indices)

        batch_arg = batch_arg.to(device)
        mask_arg = mask_arg.to(device)
        e_idx = e_idx.to(device)
        length = len(batch_indices)
        
        # fed data into network
        prediction = net(batch_arg, mask_arg, e_idx, length)
        predt = torch.argmax(prediction, dim=1).detach().cpu().tolist()
        # label = torch.LongTensor(label).to(device)

        all_label_t += label
        all_predt_t += predt
        all_clabel_t += clabel    

    progress.close()

# --------------------  Dev Results Print  --------------------
    printlog('=' * 20)
    printlog("DEV:")
    dev_intra, dev_cross, dev_intra_cross = scoring(all_label, all_predt, all_clabel, epoch, printlog)

    breakout += 1

# --------------------  Best Results Print --------------------
    if dev_intra_cross['f1'] > dev_best_intra_cross['f1']:
        # Record the best result
        printlog('New best epoch...')
        dev_best_intra_cross = dev_intra_cross
        best_intra_cross = dev_intra_cross
        best_intra = dev_intra
        best_cross = dev_cross
        best_epoch = epoch
        breakout = 0

        # --------------------  Test Results Print  --------------------
        printlog('=' * 20)
        printlog("TEST:")
        test_intra, test_cross, test_intra_cross = scoring(all_label_t, all_predt_t, all_clabel_t, epoch, printlog)

        # 保存微调后的模型和分词器
        save_path = "./saved/" + "eci-" + args.model_name.split('/')[-1].split('-')[0] + "." + t
        net.model.save_pretrained(save_path)
        tokenizer.tokenizer.save_pretrained(save_path)
        # # 从保存的文件中加载微调后的模型和分词器
        # model = RobertaModel.from_pretrained(save_path)
        # tokenizer = RobertaTokenizer.from_pretrained(save_path)

        # 保存最佳预测结果
        np.save(save_path + '/predt.npy', all_predt_t)  

    printlog('=' * 20)
    printlog('Best result at epoch: {}'.format(best_epoch))
    printlog('Eval intra: {}'.format(best_intra))
    printlog('Eval cross: {}'.format(best_cross))
    printlog('Eval intra cross: {}'.format(best_intra_cross))
    printlog('Breakout: {}'.format(breakout))
    printlog('\n')

    # Early stop
    if breakout == 3:
        break


# # 查看最佳预测结果
# func = lambda x: 0 if x=="NONE" else 1
# g_test = [func(x[9]) for x in test_data][:30]
# p_test = np.load('predt.npy', allow_pickle=True)[:30]
# print(g_test)
# print(p_test)
# import difflib
# diff_part = difflib.ndiff(g_test, p_test)
# print('\n'.join(diff_part))

