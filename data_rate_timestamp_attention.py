import torch
import random
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from parsers import parse_args
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

import torch.nn as nn

import copy

args = parse_args()

random.seed(0)


class SampleLSTMGenerator(object):
    """Construct dataset for NCF"""

    def __init__(self, ratings):
        """
        args:
            ratings: pd.DataFrame, which contains 4 columns = ['userId', 'itemId', 'rating', 'timestamp']
        """
        assert 'userId' in ratings.columns#断言判断是否在里面
        assert 'itemId' in ratings.columns
        assert 'rating' in ratings.columns

        self.ratings = ratings
        self.user_pool = set(self.ratings['userId'].unique())  # 6040
        self.item_pool = set(self.ratings['itemId'].unique())  # 3706
        # self.embedding_lstm = nn.Embedding(n_item+1, args.emb_lstm)
        # create negative item samples for NCF learning
        self.negatives = self._sample_negative(ratings)  # 返回去掉99后的负项和99个抽样的负项
        self.train_ratings, self.test_ratings, self.valid_ratings = self._leave_one_out(self.ratings)  # 留1法训练数据others和测试数据latest


    def _sample_negative(self, ratings):
        """return all negative items & 100 sampled negative items"""
        interact_status = ratings.groupby('userId')['itemId'].apply(set).reset_index().rename(
            columns={'itemId': 'interacted_items'})#按userId进行分组，每组内容为itemId并改名为interacted_items
        # ####为什么要.apply(set).reset_index()
        interact_status['negative_items'] = interact_status['interacted_items'].apply(lambda x: self.item_pool - x)#获得所有负item
        interact_status['negative_samples'] = interact_status['negative_items'].apply(lambda x: random.sample(x, 99)).apply(set)#随机抽取neg项99项
        interact_status['negative_items'] = interact_status['negative_items'] - interact_status['negative_samples']
        interact_status['negative_samples'] = interact_status['negative_samples'].apply(list)
        return interact_status[['userId', 'negative_items', 'negative_samples']]

    def _leave_one_out(self, ratings):
        """leave one out train/test split """
        ratings['rank_latest'] = ratings.groupby(['userId'])['timestamp'].rank(method='first',
                                                                               ascending=False)  # 按timestamp降序排序
        test = ratings[ratings['rank_latest'] == 1]
        test['ID'] = test['userId']
        test = test.set_index('ID', drop=True, append=False, inplace=False, verify_integrity=False)

        valid = ratings[ratings['rank_latest'] == 2]
        valid['ID'] = valid['userId']
        valid = valid.set_index('ID', drop=True, append=False, inplace=False, verify_integrity=False)
        # test2 = ratings[ratings['rank_latest'] == 10]
        # test2['ID'] = test2['userId']
        # test2 = test2.set_index('ID', drop=True, append=False, inplace=False, verify_integrity=False)
        # test['day'] = test2['day']

        train = ratings[ratings['rank_latest'] > 1]
        # yj = train.groupby('userId').apply(lambda x: x.sample(n=args.yj_num, random_state=0)).reset_index(drop=True)
        # yj = train[train['rank_latest'] <= (args.yj_num + 1)]
        assert train['userId'].nunique() == test['userId'].nunique()
        return train[['userId', 'itemId', 'rating', 'timestamp', 'pseq']], test[['userId', 'itemId', 'rating', 'timestamp']], \
               valid[['userId', 'itemId', 'rating', 'timestamp']]

    @property#修饰方法，使方法可以像属性一样访问
    def evaluate_data(self):
        """create evaluate data"""
        test_ratings = pd.merge(self.test_ratings, self.negatives[['userId', 'negative_samples']], on='userId')
        test_users, test_items, test_pseq, test_item_time, test_tseq, test_rseq, \
        negative_users, negative_items, negative_pseq, negative_item_time, negative_tseq , negative_rseq = [], [], [], [], [], [], [], [], [], [], [], []
        for row in test_ratings.itertuples():
            test_users.append(int(row.userId))
            test_items.append(int(row.itemId))
            test_item_time.append(int(row.timestamp))
            # if row.userId == 36:
            #     print(36)
            pseq_df = self.ratings[(self.ratings['userId'] == row.userId) & (self.ratings['itemId'] == row.itemId) & (self.ratings['rank_latest'] == 1.0)]
            prouct_seq = list(pseq_df['pseq'])
            prouct_seq[0] = eval(prouct_seq[0])
            prouct_seq[0] = prouct_seq[0][-args.yj_num:]
            test_pseq += copy.deepcopy(prouct_seq)
            time_seq = list(pseq_df['tseq'])
            time_seq[0] = eval(time_seq[0])
            time_seq[0] = time_seq[0][-args.yj_num:]
            test_tseq += copy.deepcopy(time_seq)
            rate_seq = list(pseq_df['rseq'])
            rate_seq[0] = eval(rate_seq[0])
            rate_seq[0] = rate_seq[0][-args.yj_num:]
            test_rseq += copy.deepcopy(rate_seq)
            for i in range(len(row.negative_samples)):
                negative_users.append(int(row.userId))
                negative_items.append(int(row.negative_samples[i]))
                negative_item_time.append(int(row.timestamp))
                prouct_seq[0][-1] = int(row.negative_samples[i])
                negative_pseq += copy.deepcopy(prouct_seq)
                negative_tseq += copy.deepcopy(time_seq)
                negative_rseq += copy.deepcopy(rate_seq)
                # negative_pseq[-1][-1] = int(row.negative_samples[i])

                # 获得了test_users, test_items, negative_users, negative_items的列表
        return [torch.LongTensor(test_users), torch.LongTensor(test_items), torch.LongTensor(test_pseq),
                torch.LongTensor(test_item_time), torch.LongTensor(test_tseq), torch.LongTensor(test_rseq),
                torch.LongTensor(negative_users), torch.LongTensor(negative_items), torch.LongTensor(negative_pseq),
                torch.LongTensor(negative_item_time), torch.LongTensor(negative_tseq), torch.LongTensor(negative_rseq)]

    @property  # 修饰方法，使方法可以像属性一样访问
    def valid_data(self):
        """create valid data"""
        valid_ratings = pd.merge(self.valid_ratings, self.negatives[['userId', 'negative_samples']], on='userId')
        valid_users, valid_items, valid_pseq, valid_item_time, valid_tseq, valid_rseq, \
        negative_users, negative_items, negative_pseq, negative_item_time, negative_tseq, negative_rseq = [], [], [], [], [], [], [], [], [], [], [], []
        for row in valid_ratings.itertuples():
            valid_users.append(int(row.userId))
            valid_items.append(int(row.itemId))
            valid_item_time.append(int(row.timestamp))
            pseq_df = self.ratings[(self.ratings['userId'] == row.userId) & (self.ratings['itemId'] == row.itemId)]
            prouct_seq = list(pseq_df['pseq'])
            prouct_seq[0] = eval(prouct_seq[0])
            prouct_seq[0] = prouct_seq[0][-args.yj_num:]
            valid_pseq += copy.deepcopy(prouct_seq)
            time_seq = list(pseq_df['tseq'])
            time_seq[0] = eval(time_seq[0])
            time_seq[0] = time_seq[0][-args.yj_num:]
            valid_tseq += copy.deepcopy(time_seq)
            rate_seq = list(pseq_df['rseq'])
            rate_seq[0] = eval(rate_seq[0])
            rate_seq[0] = rate_seq[0][-args.yj_num:]
            valid_rseq += copy.deepcopy(rate_seq)
            for i in range(len(row.negative_samples)):
                negative_users.append(int(row.userId))
                negative_items.append(int(row.negative_samples[i]))
                negative_item_time.append(int(row.timestamp))
                prouct_seq[0][-1] = int(row.negative_samples[i])
                negative_pseq += copy.deepcopy(prouct_seq)
                negative_tseq += copy.deepcopy(time_seq)
                negative_rseq += copy.deepcopy(rate_seq)

        return [torch.LongTensor(valid_users), torch.LongTensor(valid_items), torch.LongTensor(valid_pseq),
                torch.LongTensor(valid_item_time), torch.LongTensor(valid_tseq), torch.LongTensor(valid_rseq),
                torch.LongTensor(negative_users), torch.LongTensor(negative_items), torch.LongTensor(negative_pseq),
                torch.LongTensor(negative_item_time), torch.LongTensor(negative_tseq), torch.LongTensor(negative_rseq)]


    def instance_a_train_loader(self, num_negatives, batch_size):
        """instance train loader for one training epoch"""
        users, items, ratings, pseqs, item_time, tseqs, rseqs = [], [], [], [], [], [], []
        train_ratings = pd.merge(self.train_ratings, self.negatives[['userId', 'negative_items']], on='userId')
        train_ratings = train_ratings.drop_duplicates(subset=['userId', 'itemId', 'pseq'])
        # train_ratings['negatives'] = train_ratings['negative_items'].apply(lambda x: random.sample(x, num_negatives))  # 从'negative_items'抽样4个负采样
        # df = pd.read_csv('./sss_timestamp.csv')   # sss.csv没有录入day，需要重新录入
        # df = pd.read_csv('./yyy_timestamp.csv')
        df = pd.read_csv('./ccc_timestamp.csv')
        # df = pd.read_csv('./Amazon/aaa_timestamp.csv')

        # # col = ['name', 'users', 'items', 'ratings', 'pseqs', 'day']
        # col = ['users', 'items', 'ratings', 'pseqs', 'tseqs', 'rseqs'] # users,items,ratings,pseqs,tseqs,resqs
        # df.columns = col
        # # df = df.drop(['name'], axis=1)
        # df.to_csv('./yyy_timestamp.csv', index=False)
        # df = pd.read_csv('./999918.csv')   # sss.csv没有录入day，需要重新录入


        for row in train_ratings.itertuples():
            users.append(int(row.userId))
            # items.append(int(row.itemId))
            ratings.append(float(row.rating))
            item_time.append(int(row.timestamp))
            for i in range(num_negatives):
                users.append(int(row.userId))
                # items.append(int(row.negatives[i]))
                ratings.append(float(0))  # negative samples get 0 rating
                item_time.append(int(row.timestamp))
        for row2 in range(len(df['pseqs'])):
            if row2 % 11 <= num_negatives:
                items.append(df['items'][row2])
                pseqs_df = eval(df['pseqs'][row2])
                pseqs.append(pseqs_df[-args.yj_num:])
                tseqs_df = eval(df['tseqs'][row2])
                tseqs.append(tseqs_df[-args.yj_num:])
                rseqs_df = eval(df['rseqs'][row2])
                rseqs.append(rseqs_df[-args.yj_num:])

        # dic = {'users': users, 'items': items, 'ratings': ratings, 'pseqs': pseqs, 'tseqs': tseqs}
        # df = pd.DataFrame(dic)
        # df.to_csv('./seq0.csv', index=False)

        dataset = MyDataset(user_tensor=torch.LongTensor(users),
                            item_tensor=torch.LongTensor(items),
                            target_tensor=torch.FloatTensor(ratings),
                            pseq_tensor=torch.tensor(pseqs),
                            item_time_tensor=torch.LongTensor(item_time),
                            tseq_tensor=torch.tensor(tseqs),
                            rseq_tensor=torch.FloatTensor(rseqs))

        return DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # def get_yj(self):
    #     yj = []
    #     tj = []
    #     interaction = self.yj.groupby('userId')['itemId'].apply(list).reset_index().rename(
    #         columns={'itemId': 'interacted_items'})
    #     for user in interaction['userId']:
    #         yj.append(interaction['interacted_items'][user-1])
    #
    #     interaction2 = self.yj.groupby('userId')['day'].apply(list).reset_index().rename(
    #         columns={'day': 'interacted_times'})
    #     for user in interaction2['userId']:
    #         tj.append(interaction2['interacted_times'][user-1])
    #     return yj, tj


class MyDataset(Dataset):
    def __init__(self, user_tensor, item_tensor, target_tensor, pseq_tensor, item_time_tensor, tseq_tensor, rseq_tensor):
        """
        args:

            target_tensor: torch.Tensor, the corresponding rating for <user, item> pair
        """
        self.user_tensor = user_tensor
        self.item_tensor = item_tensor
        self.target_tensor = target_tensor
        self.pseq_tensor = pseq_tensor
        self.item_time_tensor = item_time_tensor
        self.tseq_tensor = tseq_tensor
        self.rseq_tensor = rseq_tensor
        # self.rseq_tensor = rseq_tensor

    def __getitem__(self, index):
        return self.user_tensor[index], self.item_tensor[index], self.target_tensor[index],\
               self.pseq_tensor[index], self.item_time_tensor[index], self.tseq_tensor[index], self.rseq_tensor[index]

    def __len__(self):
        return self.user_tensor.size(0)



# def collate_fn(batch):
#     batch.sort(key=lambda x: len(x[1]), reverse=True)
#     seq_len = [seq[1].size(0) for seq in batch]
#     users, items, ratings = map(list, zip(*batch))
#     items = pad_sequence(items, batch_first=True)
#     # items = items.unsqueeze(-1)
#     # items = embedding_lstm(items)
#     items = pack_padded_sequence(items, seq_len, batch_first=True)
#     ratings = pad_sequence(ratings, batch_first=True).float()
#     # ratings = ratings.unsqueeze(-1)
#     # ratings = pack_padded_sequence(ratings, seq_len, batch_first=True)
#     # real_batch = list(zip(users, items, ratings))
#     return users, items, ratings
