import math
import torch
from torch import nn
import pandas as pd
import numpy as np

# from tsnan import LSTMADDEngine
from model_timestamp_rating_attention import NSVDEngine3
from lstm_attention import LSTMEngine
from mlp import MLPEngine
from model import LSTMADDEngine3

from data_rate_timestamp_attention import SampleLSTMGenerator
# from data_onlylstm import SampleLSTMGenerator

import datetime
from parsers import parse_args
import time
args = parse_args()


starttime = datetime.datetime.now()

# 数据读取
# df = pd.read_csv('./ratings.dat', sep='::', names=['uid', 'mid', 'rating', 'timestamp'])
# df = pd.read_csv('./yelp.csv', names=['uid', 'mid', 'rating', 'timestamp'])
df = pd.read_csv('./ciao.csv', names=['uid', 'mid', 'genreID', 'rating', 'helpfulness', 'timestamp'])
# df = pd.read_csv('./Amazon/user_item.dat', sep='\t', names=['uid', 'mid', 'rating', 'timestamp'])


user_mappings = {k: v+1 for v, k in enumerate(df['uid'].unique())}
item_mappings = {k: v+1 for v, k in enumerate(df['mid'].unique())}

# 用户和物品总数 嵌入维度
n_user = df['uid'].nunique()
n_item = df['mid'].nunique()


# s = pd.read_csv('./seq_timestamp.csv')
# s = pd.read_csv('./yelp_timestamp.csv')
s = pd.read_csv('./ciao_timestamp.csv')
# s = pd.read_csv('./Amazon/amazon_timestamp.csv')


# s['userId'] = s['userId'].astype(int)
# for kk in range(len(s)):
#
#     s['tseq'][kk] = s['tseq'][kk].strip('[]')
#     s['tseq'][kk] = s['tseq'][kk].split(', ')
#     s['tseq'][kk] = [int(float(x)) for x in s['tseq'][kk]]
#
# s.to_csv('./seq.csv', index=False)


sample_generator = SampleLSTMGenerator(ratings=s)
# train_loader = sample_generator.instance_a_train_loader1(args.num_neg, args.batch_size)  # num_neg & batch_size
train_loader = sample_generator.instance_a_train_loader(args.num_neg, args.batch_size)  # num_neg & batch_size
#sample_generator.negatives包含userId、去掉99后的负采样item和抽取的99个负采样item，.train_ratings, .test_ratings包含用于训练的交互，用于测试的交互
# yj, tj = sample_generator.get_yj()
evaluate_data = sample_generator.evaluate_data  #test_users, test_items, negative_users, negative_items的LongTensor
# 获得了test_users, test_items, negative_users, negative_items的列表
# valid_data = sample_generator.valid_data

# engine = NSVDEngine3(n_user, n_item, args.layers)
# engine = LSTMEngine(n_user, n_item)
engine = LSTMADDEngine3(n_user, n_item)


HR = []

for epoch in range(args.pre_epoch + 1, args.num_epoch):
    print("Epoch {} starts !".format(epoch))
    print("-" * 80)



    # train_loader =sample_generator.instance_a_train_loader(args.num_neg, args.batch_size)# num_neg & batch_size
    #DataLoader(user_tensor, item_tensor, target_tensor数据集——每个user的所有1项各代4个0项评分一个1共五个,不包括用于测试的那一个user) 每个item对应抽样了4个neg项
    ####DataLoader怎么用要再研究一下
    #感觉这里DataLoader去掉.0了部分训练集
    if epoch == 0 or epoch == args.pre_epoch + 1:
        # engine.valid(valid_data, epoch_id=epoch) # 验证
        hit_ratio, ndcg, mrr = engine.evaluate(evaluate_data, epoch_id=epoch)  # 测试


    engine.train_an_epoch(train_loader, epoch_id=epoch)  # 训练

    # hit_ratio, ndcg = engine.valid(valid_data, epoch_id=epoch) # 验证
    # HR.append(hit_ratio)

    # assert HR[epoch-1] - HR[epoch] > 0 and HR[epoch-2] - HR[epoch-1] > 0, "验证集性能连续下降"

    hit_ratio, ndcg, mrr = engine.evaluate(evaluate_data, epoch_id=epoch)  # 测试
    engine.save(epoch, hit_ratio, ndcg, mrr, engine.loss)

    # assert HR[epoch-1] - HR[epoch] < args.threshold, "验证集性能下降"




endtime = datetime.datetime.now()
print(endtime - starttime)
