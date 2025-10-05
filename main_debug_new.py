import math
import torch
from torch import nn
import pandas as pd
import numpy as np

from model_add_attention import NSVDEngine
# from tsnan import LSTMADDEngine
from model_add_attention2 import NSVDEngine3
from lstm_mlp import LSTMEngine
from model4_lstm import LSTMADDEngine4

# from data_lstm import SampleLSTMGenerator
from data_onlylstm import SampleLSTMGenerator

import datetime
from parsers import parse_args
import time
args = parse_args()
#之前的main_debug是序列里面包含目标商品，这次把目标商品给去掉

starttime = datetime.datetime.now()

# 数据读取
# df = pd.read_csv('./ratings.dat', sep='::', names=['uid', 'mid', 'rating', 'timestamp'])
# df = pd.read_csv('./yelp.csv', names=['uid', 'mid', 'rating', 'timestamp'])
df = pd.read_csv('./Amazon/user_item.dat', sep='\t', names=['uid', 'mid', 'rating', 'timestamp'])
user_mappings = {k: v+1 for v, k in enumerate(df['uid'].unique())}
item_mappings = {k: v+1 for v, k in enumerate(df['mid'].unique())}

# 用户和物品总数 嵌入维度
n_user = df['uid'].nunique()
n_item = df['mid'].nunique()

# # 连续数字替换userID和itemID   即重新编号 这里往下到to_csv全注释，用于生成s和y文件
# df['uid'] = df['uid'].map(user_mappings)
# df['mid'] = df['mid'].map(item_mappings)
# df = df[['uid', 'mid', 'rating', 'timestamp']].astype(np.int32)
# new_cols = ['userId', 'itemId', 'rating', 'timestamp']
# df.columns = new_cols
# # get purchase sequence for every user
# df['rank_latest'] = df.groupby(['userId'])['timestamp'].rank(method='first',
#                                                              ascending=False)  # 按timestamp降序排序
# df['rate'] = df['rating']
# df['rating'] = float(1)

# data_lstm = df


# s = pd.DataFrame(columns=['userId', 'itemId', 'rating', 'timestamp', 'pseq', 'rseq', 'tseq'])
# sub1 = pd.DataFrame(columns=['userId', 'itemId', 'rating', 'timestamp', 'pseq', 'rseq', 'tseq'])
# data_lstm['rank_latest'] = data_lstm.groupby(['userId'])['timestamp'].rank(method='first',
#                                                                            ascending=True)  # 按timestamp升序排序
# for i in range(int(n_user)):
#     sub = data_lstm[data_lstm['userId'] == i+1]
#     # sub['day'] = sub['timestamp'].apply(lambda x: time.localtime(x).tm_yday)
#     n_reviews = len(sub)
#     # if n_reviews >= 1 & n_reviews <= args.max_len:
#     sub = sub.sort_values(by="rank_latest", ascending=False)
#     for j in range(n_reviews):
#         sub.index = range(len(sub))
#         sub1['userId'] = i + 1
#         # a = sub['itemId'].loc[0:args.yj_num - 1].values
#         # b = np.append(a, 0)
#         # c = [sub['itemId'].loc[0:args.yj_num - 1].values]
#         # d = np.append(c, 0)

#         if sub['rank_latest'][0] > 10:
#             sub1['pseq'] = [sub['itemId'].loc[10:1:-1].values]
#             sub1['rseq'] = [sub['rate'].loc[10:1:-1].values]
#             # 下边这两个分别是生成day和timestamp的时间序列
#             # sub1['tseq'] = [sub['day'].loc[args.yj_num - 1:0:-1].values]
#             sub1['tseq'] = [sub['timestamp'].loc[10:1:-1].values]

#         elif sub['rank_latest'][0] > 1:
#             # a = np.zeros([int(args.yj_num - sub['rank_latest'][0] + 1)], dtype=int)
#             # b = sub['itemId'].loc[0:int(sub['rank_latest'][0] - 2)].values
#             # c = np.concatenate((a, b), axis=0)
#             # sub1['itemId'] = [c]
#             # 这里的排序rank_latest越大项目越新
#             sub1['pseq'] = [np.concatenate((np.zeros([int(10 - sub['rank_latest'][0]) + 1], dtype=int),
#                                             sub['itemId'].loc[int(sub['rank_latest'][0] - 1):1:-1].values), axis=0)]
#             sub1['rseq'] = [np.concatenate((np.zeros([int(10 - sub['rank_latest'][0]) + 1], dtype=int),
#                                             sub['rate'].loc[int(sub['rank_latest'][0] - 1):1:-1].values), axis=0)]
#             #下边这两个分别是生成day和timestamp的时间序列
#             # sub1['tseq'] = [np.concatenate((np.zeros([int(args.yj_num - sub['rank_latest'][0])], dtype=int),
#             #                                 sub['day'].loc[int(sub['rank_latest'][0] - 1):0:-1].values), axis=0)]
#             sub1['tseq'] = [np.concatenate((np.zeros([int(10 - sub['rank_latest'][0]) + 1], dtype=int),
#                                            sub['timestamp'].loc[int(sub['rank_latest'][0] - 1):1:-1].values), axis=0)]
#         else:
#             sub1['pseq'] = [np.concatenate((np.zeros([int(10 - sub['rank_latest'][0])], dtype=int),
#                              np.zeros([1], dtype=int)), axis=0)]
#             sub1['rseq'] = [np.concatenate((np.zeros([int(10 - sub['rank_latest'][0])], dtype=int),
#                                             np.zeros([1], dtype=int)), axis=0)]
#             sub1['tseq'] = [np.concatenate((np.zeros([int(10 - sub['rank_latest'][0])], dtype=int),
#                                             np.zeros([1], dtype=int)), axis=0)]


#         sub1['timestamp'] = sub['timestamp'][0]
#         sub1['itemId'] = sub['itemId'][0]
#         sub1['rating'] = sub['rating'][0]
#         s = s.append(sub1)
#         sub = sub.drop([0], axis=0)






#     # sub1['userId'] = i + 1
#     # sub1['rating'] = [sub['rating'].values]
#     # sub1['itemId'] = [sub['itemId'].values]


# # s['day'] = s['timestamp'].apply(lambda x: time.localtime(x).tm_yday)
# s.to_csv('./Amazon/amazon_timestamp.csv', index=False)
# s = pd.read_csv('./999918.csv')
# 处理完第一次以后再运行下边的处理第二次
s = pd.read_csv('./Amazon/amazon_timestamp.csv')
# counts = s['userId'].value_counts()
# dd = s.drop_duplicates()
# col = ['userId', 'itemId', 'rating', 'timestamp', 'pseq', 'rseq', 'tseq']
# # col = ['userId', 'itemId', 'rating', 'timestamp', 'pseq', 'rseq', 'tseq', 'day']
# s.columns = col
# # s['day'] = s['timestamp'].apply(lambda x: time.localtime(x).tm_yday-1)
# s = s.where(s.notnull(), 1)
# s['userId'] = s['userId'].astype(int)

# for kk in range(len(s)):
#     s['pseq'][kk] = s['pseq'][kk].strip('[]')
#     s['pseq'][kk] = s['pseq'][kk].split()
#     s['pseq'][kk] = [int(x) for x in s['pseq'][kk]]
#     s['rseq'][kk] = s['rseq'][kk].strip('[]')
#     s['rseq'][kk] = s['rseq'][kk].split()
#     s['rseq'][kk] = [float(x) for x in s['rseq'][kk]]
#     s['tseq'][kk] = s['tseq'][kk].strip('[]')
#     s['tseq'][kk] = s['tseq'][kk].split()
#     s['tseq'][kk] = [int(x) for x in s['tseq'][kk]]


# s.to_csv('./Amazon/amazon_timestamp.csv', index=False)
# s = pd.read_csv('./999918.csv')
# 最后运行train_loader1处理第三次
sample_generator = SampleLSTMGenerator(ratings=s)
train_loader = sample_generator.instance_a_train_loader1(args.num_neg, args.batch_size)  # num_neg & batch_size
# train_loader = sample_generator.instance_a_train_loader(args.num_neg, args.batch_size)  # num_neg & batch_size
#sample_generator.negatives包含userId、去掉99后的负采样item和抽取的99个负采样item，.train_ratings, .test_ratings包含用于训练的交互，用于测试的交互
# yj, tj = sample_generator.get_yj()
evaluate_data = sample_generator.evaluate_data  #test_users, test_items, negative_users, negative_items的LongTensor
# 获得了test_users, test_items, negative_users, negative_items的列表
# valid_data = sample_generator.valid_data

# engine = NSVDEngine(n_user, n_item, args.layers, yj, tj)
# engine = NSVDEngine3(n_user, n_item, args.layers, yj, tj)
engine = LSTMEngine(n_user, n_item)
# engine = LSTMADDEngine4(n_user, n_item, yj, tj)


HR = []

for epoch in range(args.num_epoch):
    print("Epoch {} starts !".format(epoch))
    print("-" * 80)

    if epoch == 0:
        # engine.valid(valid_data, epoch_id=epoch) # 验证
        hit_ratio, ndcg = engine.evaluate(evaluate_data, epoch_id=epoch)  # 测试

    train_loader =sample_generator.instance_a_train_loader(args.num_neg, args.batch_size)# num_neg & batch_size
    #DataLoader(user_tensor, item_tensor, target_tensor数据集——每个user的所有1项各代4个0项评分一个1共五个,不包括用于测试的那一个user) 每个item对应抽样了4个neg项
    ####DataLoader怎么用要再研究一下
    #感觉这里DataLoader去掉了部分训练集


    engine.train_an_epoch(train_loader, epoch_id=epoch)  # 训练

    # hit_ratio, ndcg = engine.valid(valid_data, epoch_id=epoch) # 验证
    HR.append(hit_ratio)

    # assert HR[epoch-1] - HR[epoch] > 0 and HR[epoch-2] - HR[epoch-1] > 0, "验证集性能连续下降"

    hit_ratio, ndcg = engine.evaluate(evaluate_data, epoch_id=epoch)  # 测试
    engine.save(epoch, hit_ratio, ndcg, engine.loss)

    # assert HR[epoch-1] - HR[epoch] < args.threshold, "验证集性能下降"



endtime = datetime.datetime.now()
print(endtime - starttime)
