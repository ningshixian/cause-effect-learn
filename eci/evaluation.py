# -*- coding: utf-8 -*-

import json
from argparse import ArgumentParser


# ---------- calculate p, r, f1 ---------- 
def calculate(all_label_t, all_predt_t, all_clabel_t, epoch, printlog, target_label_id=1):
    # all_clabel_t=1 表示跨句(cross)，all_clabel_t=0 表示同一句(intra)
    exact_t = [0 for j in range(len(all_label_t))]
    for k in range(len(all_label_t)):
        if all_label_t[k] == target_label_id and all_label_t[k] == all_predt_t[k]:
            exact_t[k] = 1
    tpi = 0  
    li  = 0  
    pi  = 0  
    tpc = 0 
    lc  = 0  
    pc  = 0  
    for i in range(len(exact_t)):
        if exact_t[i] == 1:
            if all_clabel_t[i] == 0:
                tpi += 1
            else:
                tpc += 1
        if all_label_t[i] == target_label_id:
            if all_clabel_t[i] == 0:
                li += 1
            else:
                lc += 1
        if all_predt_t[i] == target_label_id:
            if all_clabel_t[i] == 0:
                pi += 1
            else:
                pc += 1
    
    printlog('\tINTRA-SENTENCE:')
    recli = tpi / (li + 1e-9)  # 
    preci = tpi / (pi + 1e-9)  # 负例0越多，preci会越低
    f1cri = 2 * preci * recli / (preci + recli + 1e-9)
    intra = {
        'epoch': epoch,
        'p': round(preci, 4),
        'r': round(recli, 4),
        'f1': round(f1cri, 4),
    }
    printlog("\t\tTP: {}, TP+FP: {}, TP+FN: {}".format(tpi, pi, li))
    printlog("\t\tprecision score: {}".format(intra['p']))
    printlog("\t\trecall score: {}".format(intra['r']))
    printlog("\t\tf1 score: {}".format(intra['f1']))

    printlog('\tCROSS-SENTENCE:')
    reclc = tpc / (lc + 1e-9)  # 
    precc = tpc / (pc + 1e-9)
    f1crc = 2 * precc * reclc / (precc + reclc + 1e-9)
    cross = {
        'epoch': epoch,
        'p': round(precc, 4),
        'r': round(reclc, 4),
        'f1': round(f1crc, 4)
    }
    printlog("\t\tTP: {}, TP+FP: {}, TP+FN: {}".format(tpc, pc, lc))
    printlog("\t\tprecision score: {}".format(cross['p']))
    printlog("\t\trecall score: {}".format(cross['r']))
    printlog("\t\tf1 score: {}".format(cross['f1']))
    return tpi + tpc, pi + pc, li + lc, intra, cross


# ---------- INTRA + CROSS p, r, f1 ---------- 
def compute_f1(gold, predicted, target_label_id=1, details=False):
    c_predict = 0
    c_correct = 0
    c_gold = 0
    false_neg = 0
    false_pos = 0
    all_pos = 0
    all_neg = 0
    for g, p in zip(gold, predicted):
        if g == target_label_id:
            c_gold += 1
            all_pos += 1
            if p != target_label_id:
                false_neg += 1
        else:
            all_neg += 1
        if p == target_label_id:
            c_predict += 1
            if g != target_label_id:
                false_pos += 1
        if g == target_label_id and p == target_label_id:
            c_correct += 1

    p = c_correct / c_predict if c_predict != 0 else 0
    r = c_correct / c_gold if c_gold != 0 else 0
    f = 2 * p * r / (p + r) if p + r != 0 else 0
    printlog('\tINTRA + CROSS:')
    print("\t\tTP: {}, TP+FP: {}, TP+FN: {}".format(c_correct, c_predict, c_gold))
    print("\t\tprecision score: {}".format(p))
    print("\t\trecall score: {}".format(r))  # pos_acc / neg_acc
    print("\t\tf1 score: {}".format(f))
    
    if details == "full":
        return p, r, f, c_correct, c_predict, c_gold, false_pos, false_neg, all_pos, all_neg

    if details:
        return p, r, f, c_correct, c_predict, c_gold
    return p, r, f
