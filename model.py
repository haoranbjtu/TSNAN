import torch
from torch import nn
from metrics import MetronAtK
from parsers import parse_args
from lstm_attention import LSTM_MLP_with_Attention
from lstm_attention import Attention
from model_timestamp_rating_attention import NSVD

args = parse_args()


class NSVDADD(torch.nn.Module):
    def __init__(self, n_user,  # 用户数
                 n_item
                 ):

        super(NSVDADD, self).__init__()

        # self.alpha = alpha
        self.layers = args.layers
        self.n_layers = len(args.layers)
        self.lstm_layers = args.lstm_layers
        self.n_lstm_layers = len(args.lstm_layers)
        # self.dropouts = dropouts
        self.num_users = n_user
        self.num_items = n_item
        self.dropout = args.dropout  # dropout赋值

        # self.latent_dim = int(args.lstm_layers[0] / 3)
        self.batch_size = args.batch_size
        self.embedding_user = nn.Embedding(self.num_users + 1, args.emb_user)  # 用户的embedding
        # self.embedding_item = nn.Embedding(self.num_items + 1, args.emb_item)  # 物品的embedding
        self.embedding_pseq = nn.Embedding(self.num_items + 1, args.emb_item)  # 序列的embedding
        self.LSTM = nn.LSTM(input_size=args.emb_item, hidden_size=args.hidden_size, num_layers=args.num_lstm_layers,
                            batch_first=True)  # , self.dropouts)
        self.dropout_layer = nn.Dropout(self.dropout)  # 添加Dropout层
        self.attention_layer = Attention(args.hidden_size)


        self.embedding_user2 = nn.Embedding(self.num_users + 1, args.emb_user)  # 用户的embedding
        self.embedding_item2 = nn.Embedding(self.num_items + 1, args.emb_item)  # 物品的embedding，也是qi，属于商品商品的交互，区分于用户商品交互
        # self.embedding_item_time = nn.Embedding(367, args.emb_item)  # 物品q的时间embedding
        self.embedding_yj = nn.Embedding(num_embeddings=self.num_items + 1, embedding_dim=args.emb_yj)
        self.embedding_rj = nn.Embedding(num_embeddings=args.rate_num + 1, embedding_dim=args.emb_rj)
        # self.embedding_tj = nn.Embedding(367, args.emb_tj)  # 和yj的操作一致，最后再连接起来
        # self.vector_user = nn.Embedding(self.num_users, 1)  # FloatTensor 6040[]
        # self.vector_item = nn.Embedding(self.num_items, 1)  # FloatTensor 3070[]
        self.out_dim = args.emb_tj


        # 顺序叠加MLP
        # self.fc_layers = torch.nn.ModuleList()
        # self.mlp = nn.Sequential()
        self.fc_lstm_layers = nn.ModuleList()
        for i in range(1, self.n_lstm_layers):
            self.fc_lstm_layers.append(nn.Linear(args.lstm_layers[i - 1], args.lstm_layers[i]))
            # self.mlp.add_module("linear%d" % i, self.fc_layers[i - 1])#为什么是这样构建线性每一层的W
            # self.mlp.add_module("relu%d" % i, torch.nn.ReLU())
            # self.mlp.add_module("dropout%d" % i, torch.nn.Dropout(p=self.dropouts[i - 1]))#dropout是要做什么

        self.time_layers = nn.ModuleList()
        for i2 in range(1, self.n_layers):
            self.time_layers.append(nn.Linear(args.layers[i2 - 1], args.layers[i2]))

        self.fc_layers = nn.ModuleList()
        for i3 in range(1, self.n_layers):
            self.fc_layers.append(nn.Linear(args.layers[i3 - 1], args.layers[i3]))

        self.rate_layers = nn.ModuleList()
        for i4 in range(1, self.n_layers):
            self.rate_layers.append(nn.Linear(args.layers[i4 - 1], args.layers[i4]))

        self.out1 = nn.Linear(in_features=self.lstm_layers[-1] + self.layers[-1], out_features=1)  # layers[-1] --> 1最后的h
        self.out2 = nn.Linear(in_features=args.layers[-1], out_features=1)  # 2对应的是t的
        self.out3 = nn.Linear(in_features=args.layers[-1], out_features=1)  # 3对应的是r的
        self.out = nn.Linear(in_features=args.yj_num, out_features=1)
        # self.out1 = nn.Linear(in_features=args.layers[-1] * args.yj_num, out_features=1)  # 1对应的是商品商品的mlp输出
        # self.out2 = nn.Linear(in_features=args.layers[-1] * args.yj_num, out_features=1)  # 2对应的是t的
        self.logistic = torch.nn.Sigmoid()

        # for m in self.modules():
        #     if isinstance(m, nn.Embedding):
        #         nn.init.normal_(m.weight)
        #     elif isinstance(m, nn.Linear):  # 自己添加，需要实验时候检验
        #         nn.init.uniform_(m.weight)

    def forward(self,
                user_indices,  # 用户ID   1024 LongTensor
                item_indices,  # 物品ID   1024 LongTensor
                pseq_indices,
                item_time,
                tseq_indices,
                rseq_indices
                ):
        user_embedding = self.embedding_user(user_indices)
        pseq_embedding = self.embedding_pseq(pseq_indices)

        lstm_output, (hn, cn) = self.LSTM(pseq_embedding)
        # lstm_hidden.H = lstm_hidden.T
        lstm_hidden = hn[-1]
        lstm_hidden = self.dropout_layer(lstm_hidden)  # 在这里使用Dropout

        svd_vector = torch.cat([user_embedding, lstm_hidden], dim=-1)
        # dim=-1,1 都可以使一个batch中的2*1024个一一对应的cat成1024个而不是前1024个为u后1024个为i共4028个

        for idx, _ in enumerate(range(len(self.fc_lstm_layers))):
            svd_vector = self.fc_lstm_layers[idx](svd_vector)
            svd_vector = torch.nn.ReLU()(svd_vector)

        svd_vectors = svd_vector.repeat(1, args.yj_num)
        svd_vectors = svd_vectors.reshape([-1, args.yj_num, args.lstm_layers[-1]]) # (batch_size, yj_num 8, 8)
        # for i in range(args.yj_num - 1):  # 有几个yj就建立几个对应的mlp
        #     svd_vectors = torch.cat(
        #         [svd_vectors, svd_vector])  # 会变成batch_size*yj_num维的tensor，其中的每个小tensor大小为self.layers[-1]


#######################################################################################################
        user_embedding2 = self.embedding_user2(user_indices)
        item_embedding = self.embedding_item2(item_indices)
        time_embedding = torch.zeros(*item_time.size(), args.emb_tj, device=item_embedding.device)
        for i in range(self.out_dim):
            if i % 2 == 0:
                time_embedding[:, i] = torch.sin(item_time / 10000 ** (2 * i / self.out_dim))
            else:
                time_embedding[:, i] = torch.cos(item_time / 10000 ** (2 * (i - 1) / self.out_dim))
        yj_embedding = self.embedding_yj(pseq_indices)
        rj_embedding = self.embedding_rj(rseq_indices)

        tj_embedding = torch.zeros(*tseq_indices.size(), args.emb_tj, device=yj_embedding.device)
        for j in range(self.out_dim):
            if j % 2 == 0:
                tj_embedding[:, :, j] = torch.sin(tseq_indices / 10000 ** (2 * j / self.out_dim))
            else:
                tj_embedding[:, :, j] = torch.cos(tseq_indices / 10000 ** (2 * (j - 1) / self.out_dim))

        item_embeddings = item_embedding.repeat(1, args.yj_num)  # (batch_size, yj_num*emb)
        item_embeddings = item_embeddings.reshape([-1, args.yj_num, args.emb_yj])
        time_embeddings = time_embedding.repeat(1, args.yj_num)
        time_embeddings = time_embeddings.reshape([-1, args.yj_num, args.emb_tj])
        user_embeddings = user_embedding2.repeat(1, args.yj_num)
        user_embeddings = user_embeddings.reshape([-1, args.yj_num, args.emb_rj])
        imp_vector = torch.cat([item_embeddings, yj_embedding], dim=-1)
        time_vector = torch.cat([time_embeddings, tj_embedding], dim=-1)
        rate_vector = torch.cat([user_embeddings, rj_embedding], dim=-1)

        for idx, _ in enumerate(range(len(self.fc_layers))):
            imp_vector = self.fc_layers[idx](imp_vector)
            imp_vector = torch.nn.ReLU()(imp_vector)
        # imp_vector = imp_vector.reshape(-1, args.layers[-1] * args.yj_num)
        for idx2, _2 in enumerate(range(len(self.time_layers))):
            time_vector = self.time_layers[idx2](time_vector)
            time_vector = torch.nn.ReLU()(time_vector)
        # time_vector = time_vector.reshape(-1, args.layers[-1] * args.yj_num)
        for idx3, _3 in enumerate(range(len(self.time_layers))):
            rate_vector = self.rate_layers[idx3](rate_vector)
            rate_vector = torch.nn.ReLU()(rate_vector)
        # time_vector = time_vector.reshape(-1, args.layers[-1] * args.yj_num)

        # out1 = self.out1(imp_vector)
        # out2 = self.out2(time_vector)

        vector = torch.cat([svd_vectors, imp_vector], dim=-1)  ################Q这里是cat还是add哪个会好一些
        # 现在在写的是权重加给双塔的两侧
        out1 = self.out1(vector)
        out2 = self.out2(time_vector)
        out3 = self.out3(rate_vector)
        out1 = self.logistic(out1.reshape([-1, args.yj_num]))  # (batch_size, 8)
        out2 = self.logistic(out2.reshape([-1, args.yj_num]))  # (batch_size, 8)
        out3 = self.logistic(out3.reshape([-1, args.yj_num]))  # (batch_size, 8)
        denominator = torch.sum(torch.exp(out2), dim=-1)  # (batch_size)
        denominators = denominator.reshape([-1, 1]).repeat(1, args.yj_num)  # (batch_size, 8)
        weigh = torch.exp(out2) / denominators
        denominator2 = torch.sum(torch.exp(out3), dim=-1)  # (batch_size)
        denominators2 = denominator2.reshape([-1, 1]).repeat(1, args.yj_num)  # (batch_size, 8)
        weigh2 = torch.exp(out3) / denominators2
        out = weigh * weigh2 * out1
        # out = out1
        logits = self.out(out)

        # vector = vector.reshape(-1, (args.layers[-1] + args.lstm_layers[-1]) * args.yj_num)
        #
        #
        # logits = self.out(vector)
        rating = self.logistic(logits)

        # rating = bi + bu + u + rating
        # rating = self.logistic(rating)

        return rating

    # def weights_init(self, m):
    #     if isinstance(m, nn.Embedding):
    #         nn.init.normal_(m.weight)
    #     elif isinstance(m, nn.Linear):  # 自己添加，需要实验时候检验
    #         nn.init.uniform_(m.weight)

    def load_pretrain_weights(self):
        """Loading weights from trained MLP model & GMF model"""
        n_user = self.num_users
        n_item = self.num_items

        lstm_model = LSTM_MLP_with_Attention(n_user, n_item)
        lstm_model.cuda()
        lstm_checkpoint = torch.load(
            './lstm_ckpts/{}_Epoch49.pth'.format('lstm_attention_Amazon_seq10_yj8_factor8_layer3neg4'))
        lstm_model.load_state_dict(lstm_checkpoint['net'])

        self.embedding_user.weight.data = lstm_model.embedding_user.weight.data
        # self.embedding_item.weight.data = lstm_model.embedding_item.weight.data
        self.embedding_pseq.weight.data = lstm_model.embedding_pseq.weight.data
        self.LSTM = lstm_model.LSTM
        self.attention_layer = lstm_model.attention_layer
        # self.embedding_user_mlp.bias.data = lstm_model.embedding_user.bias.data
        # self.embedding_item_mlp.bias.data = lstm_model.embedding_item.bias.data

        for idx in range(1, self.n_lstm_layers):
            self.fc_lstm_layers[idx - 1].weight.data = lstm_model.fc_layers[idx - 1].weight.data
            self.fc_lstm_layers[idx - 1].bias.data = lstm_model.fc_layers[idx - 1].bias.data

        knn_model = NSVD(n_user, n_item, self.layers)
        knn_model.cuda()
        knn_checkpoint = torch.load(
            './nsvd_ckpts/{}_Epoch49.pth'.format('time_attention_Amazon_seq10_yj8_factor8_layer3neg4'))
        knn_model.load_state_dict(knn_checkpoint['net'])
        # resume_checkpoint(gmf_model, model_dir='checkpoints/gmf_factor8neg4_Epoch100.model', device_id=0)

        self.embedding_user2.weight.data = knn_model.embedding_user.weight.data
        self.embedding_item2.weight.data = knn_model.embedding_item.weight.data
        self.embedding_yj.weight.data = knn_model.embedding_yj.weight.data
        self.embedding_rj.weight.data = knn_model.embedding_rj.weight.data
        # self.embedding_item2.bias.data = knn_model.embedding_item.bias.data
        # self.embedding_yj.bias.data = knn_model.embedding_yj.bias.data

        # self.embedding_item_time.weight.data = knn_model.embedding_item_time.weight.data
        # self.embedding_tj.weight.data = knn_model.embedding_tj.weight.data
        # self.embedding_item_time.bias.data = knn_model.embedding_item_time.bias.data
        # self.embedding_tj.bias.data = knn_model.embedding_tj.bias.data

        for idx in range(1, self.n_layers):
            self.fc_layers[idx - 1].weight.data = knn_model.fc_layers[idx - 1].weight.data
            self.fc_layers[idx - 1].bias.data = knn_model.fc_layers[idx - 1].bias.data

        for idx in range(1, self.n_layers):
            self.time_layers[idx - 1].weight.data = knn_model.time_layers[idx - 1].weight.data
            self.time_layers[idx - 1].bias.data = knn_model.time_layers[idx - 1].bias.data

        for idx in range(1, self.n_layers):
            self.rate_layers[idx - 1].weight.data = knn_model.rate_layers[idx - 1].weight.data
            self.rate_layers[idx - 1].bias.data = knn_model.rate_layers[idx - 1].bias.data

        lstm_weight_data = lstm_model.out.weight.data

        # for i in range(args.yj_num - 1):  # 有几个yj就建立几个对应的qi
        #     mlp_weight_data = torch.cat([mlp_weight_data, mlp_model.out.weight.data], dim=-1)
        # mlp_weight_data = mlp_weight_data.reshape(-1, args.n_emb)

        knn_weight_data = knn_model.out1.weight.data
        # knn_weight_data = (knn_model.out.weight.data * knn_model.out2.weight.data).reshape(-1, args.n_emb)
        # self.out1.weight.data = knn_model.out.weight.data
        # self.out2.weight.data = knn_model.out2.weight.data
        self.out1.weight.data = 0.5 * torch.cat([lstm_weight_data, knn_weight_data], dim=1)
        # self.out1.weight.data = self.out1.weight.data.reshape(-1, self.lstm_layers[-1] + self.layers[-1])
        self.out2.weight.data = knn_model.out2.weight.data
        self.out3.weight.data = knn_model.out3.weight.data
        self.out.weight.data = knn_model.out.weight.data


class LSTMADDEngine3():
    def __init__(self, n_user, n_item):  # , dropouts):
        self.n_user = n_user
        self.n_item = n_item
        # self.layers = layers
        self.loss = 0
        # self.u = me
        # self.alpha = args.alpha

        # self.u = self.u.cuda()

        # self.dropouts = dropouts
        self.model = NSVDADD(self.n_user, self.n_item)  # , self.dropouts)
        # self.model.apply(self.model.weights_init)
        if torch.cuda.is_available():
            torch.cuda.set_device(args.gpuid)
        self.model.cuda()  # Moves all model parameters and buffers to the GPU

        self._metron = MetronAtK(top_k=args.top_k)
        self.opt = torch.optim.Adam(self.model.parameters(),
                                    lr=args.lr,
                                    weight_decay=0.01)  # 0.0001似乎是经验值
        # self.opt = torch.optim.SGD(self.model.parameters(),
        #                            lr=args.lr,  # params['sgd_lr']
        #                            momentum=0.9,  # params['sgd_momentum'],
        #                            weight_decay=0.01)  # params['l2_regularization'])
        self.crit = torch.nn.BCELoss()  # 选择损失评估方式
        # self.crit = torch.nn.MSELoss()
        if args.load:
            model_checkpoint = torch.load('./lstmadd_ckpts/{}_Epoch{}.pth'.format('lstm_time_Ciao_seq10_sample_yj8_nsvdadd', args.pre_epoch))
            self.model.load_state_dict(model_checkpoint['net'])
        else:
            self.model.load_pretrain_weights()

    def train_an_epoch(self, train_loader, epoch_id):
        self.model.train()
        total_loss = 0
        for batch_id, batch in enumerate(train_loader):
            # assert isinstance(batch[0], torch.LongTensor)
            user, item, rating, pseq, item_time, tseq, rseq = batch[0], batch[1], batch[2], batch[3], batch[4], batch[5], batch[6]
            rating = rating.float()
            rseq = rseq.int()
            self.loss = self.train_single_batch(user, item, rating, pseq, item_time, tseq, rseq)
            if batch_id % 1000 == 0:
                print('[Training Epoch {}] Batch {}, Loss {}'.format(epoch_id, batch_id, self.loss))
            total_loss += self.loss
        # self._writer.add_scalar('model/loss', total_loss, epoch_id)
        self.loss = total_loss / (batch_id + 1)

    def train_single_batch(self, users, items, ratings, pseqs, item_time, tseqs, rseqs):
        users, items, ratings, item_time, pseqs, tseqs, rseqs = users.cuda(), items.cuda(), ratings.cuda(), item_time.cuda(), pseqs.cuda(), tseqs.cuda(), rseqs.cuda()
        self.opt.zero_grad()
        # yj = self.yj
        # yj.cuda()
        ratings_pred = self.model(users, items, pseqs, item_time, tseqs, rseqs)  # out=model(input) 输入是用户ID和物品ID
        loss = self.crit(ratings_pred.view(-1), ratings)  # crit(out,target)
        loss.backward()
        self.opt.step()
        loss = loss.item()  # .item()是得到一个元素张量里面的元素值，具体就是 用于将一个零维张量转换成浮点数
        return loss

    def evaluate(self, evaluate_data, epoch_id):
        # assert hasattr(self, 'model'), 'Please specify the exact model !'
        self.model.eval()  # 测试时都有
        with torch.no_grad():
            test_users, test_items, test_pseqs, test_item_time, test_tseqs, test_rseqs = \
            evaluate_data[0], evaluate_data[1], evaluate_data[2], evaluate_data[3], evaluate_data[4], evaluate_data[5]  # 获得测试用户及其项目
            negative_users, negative_items, negative_pseqs, negative_item_time, negative_tseqs, negative_rseqs = \
            evaluate_data[6], evaluate_data[7], evaluate_data[8], evaluate_data[9], evaluate_data[10], evaluate_data[11]  # 获得对应的99个neg项目和其对应的用户tensor
            # if self.config['use_cuda'] is True:
            test_rseqs = test_rseqs.int()
            test_users = test_users.cuda()
            test_items = test_items.cuda()
            test_pseqs = test_pseqs.cuda()
            test_item_time = test_item_time.cuda()
            test_tseqs = test_tseqs.cuda()
            test_rseqs = test_rseqs.cuda()


            negative_rseqs = negative_rseqs.int()
            negative_users = negative_users.cuda()
            negative_items = negative_items.cuda()
            negative_pseqs = negative_pseqs.cuda()
            negative_item_time = negative_item_time.cuda()
            negative_tseqs = negative_tseqs.cuda()
            negative_rseqs = negative_rseqs.cuda()


            test_scores = self.model(test_users, test_items, test_pseqs, test_item_time, test_tseqs, test_rseqs)  # out=model(input) 输入是用户ID和物品ID 获得预测的test_user_item评分

            # negative_scores = self.model(negative_users, negative_items, negative_pseqs,
            #                              negative_item_time, negative_tseqs)  # 获得预测的neg评分
            for num_neg in range(99):
                negative_user = negative_users[num_neg::99]
                negative_item = negative_items[num_neg::99]
                negative_time = negative_item_time[num_neg::99]
                negative_pseq = negative_pseqs[num_neg::99]
                negative_tseq = negative_tseqs[num_neg::99]
                negative_rseq = negative_rseqs[num_neg::99]

                negative_score = self.model(negative_user, negative_item, negative_pseq, negative_time, negative_tseq, negative_rseq)
                if num_neg == 0:
                    negative_scores = negative_score
                else:
                    negative_scores = torch.cat([negative_scores, negative_score], dim=-1)
            negative_scores = negative_scores.reshape([-1, 1])  # 获得预测的neg评分

            self._metron = MetronAtK(top_k=10)
            self._metron.subjects = [test_users.data.view(-1).tolist(),
                                     test_items.data.view(-1).tolist(),
                                     test_scores.data.view(-1).tolist(),
                                     negative_users.data.view(-1).tolist(),
                                     negative_items.data.view(-1).tolist(),
                                     negative_scores.data.view(-1).tolist()]
        hit_ratio10, ndcg10, mrr10 = self._metron.cal_hit_ratio(), self._metron.cal_ndcg(), self._metron.cal_mrr()
        # self._writer.add_scalar('performance/HR', hit_ratio, epoch_id)
        # self._writer.add_scalar('performance/NDCG', ndcg, epoch_id)
        print(
            '[Evluating Epoch {}] HR10 = {:.4f}, NDCG10 = {:.4f}, MRR10 = {:.4f}'.format(epoch_id, hit_ratio10, ndcg10,
                                                                                         mrr10))

        self._metron = MetronAtK(top_k=5)
        self._metron.subjects = [test_users.data.view(-1).tolist(),
                                 test_items.data.view(-1).tolist(),
                                 test_scores.data.view(-1).tolist(),
                                 negative_users.data.view(-1).tolist(),
                                 negative_items.data.view(-1).tolist(),
                                 negative_scores.data.view(-1).tolist()]
        hit_ratio5, ndcg5, mrr5 = self._metron.cal_hit_ratio(), self._metron.cal_ndcg(), self._metron.cal_mrr()
        # self._writer.add_scalar('performance/HR', hit_ratio, epoch_id)
        # self._writer.add_scalar('performance/NDCG', ndcg, epoch_id)
        print('[Evluating Epoch {}] HR5 = {:.4f}, NDCG5 = {:.4f}, MRR5 = {:.4f}'.format(epoch_id, hit_ratio5, ndcg5,
                                                                                        mrr5))

        self._metron = MetronAtK(top_k=20)
        self._metron.subjects = [test_users.data.view(-1).tolist(),
                                 test_items.data.view(-1).tolist(),
                                 test_scores.data.view(-1).tolist(),
                                 negative_users.data.view(-1).tolist(),
                                 negative_items.data.view(-1).tolist(),
                                 negative_scores.data.view(-1).tolist()]
        hit_ratio20, ndcg20, mrr20 = self._metron.cal_hit_ratio(), self._metron.cal_ndcg(), self._metron.cal_mrr()
        # self._writer.add_scalar('performance/HR', hit_ratio, epoch_id)
        # self._writer.add_scalar('performance/NDCG', ndcg, epoch_id)
        print(
            '[Evluating Epoch {}] HR20 = {:.4f}, NDCG20 = {:.4f}, MRR20 = {:.4f}'.format(epoch_id, hit_ratio20, ndcg20,
                                                                                         mrr20))
        
        self._metron = MetronAtK(top_k=100)
        self._metron.subjects = [test_users.data.view(-1).tolist(),
                                 test_items.data.view(-1).tolist(),
                                 test_scores.data.view(-1).tolist(),
                                 negative_users.data.view(-1).tolist(),
                                 negative_items.data.view(-1).tolist(),
                                 negative_scores.data.view(-1).tolist()]
        hit_ratio100, ndcg100, mrr100 = self._metron.cal_hit_ratio(), self._metron.cal_ndcg(), self._metron.cal_mrr()
        # self._writer.add_scalar('performance/HR', hit_ratio, epoch_id)
        # self._writer.add_scalar('performance/NDCG', ndcg, epoch_id)
        print(
            '[Evluating Epoch {}] HR100 = {:.4f}, NDCG100 = {:.4f}, MRR100 = {:.4f}'.format(epoch_id, hit_ratio100, ndcg100,
                                                                                         mrr100))
        
        return hit_ratio10, ndcg10, mrr10

    def valid(self, valid_data, epoch_id):
        # assert hasattr(self, 'model'), 'Please specify the exact model !'
        self.model.eval()  # 测试时都有
        with torch.no_grad():
            valid_users, valid_items, valid_pseqs, valid_item_time = valid_data[0], valid_data[1], valid_data[2], \
                                                                 valid_data[3]  # 获得测试用户及其项目
            negative_users, negative_items, negative_pseqs, negative_item_time = valid_data[4], valid_data[5], \
                                                                                 valid_data[6], valid_data[7]  # 获得对应的99个neg项目和其对应的用户tensor
            # if self.config['use_cuda'] is True:
            valid_users = valid_users.cuda()
            valid_items = valid_items.cuda()
            valid_pseqs = valid_pseqs.cuda()
            valid_item_time = valid_item_time.cuda()

            negative_users = negative_users.cuda()
            negative_items = negative_items.cuda()
            negative_pseqs = negative_pseqs.cuda()
            negative_item_time = negative_item_time.cuda()
            valid_scores = self.model(valid_users, valid_items, valid_pseqs,
                                     valid_item_time)  # out=model(input) 输入是用户ID和物品ID 获得预测的test_user_item评分
            negative_scores = self.model(negative_users, negative_items, negative_pseqs,
                                         negative_item_time)  # 获得预测的neg评分

            self._metron = MetronAtK(top_k=10)
            self._metron.subjects = [valid_users.data.view(-1).tolist(),
                                     valid_items.data.view(-1).tolist(),
                                     valid_scores.data.view(-1).tolist(),
                                     negative_users.data.view(-1).tolist(),
                                     negative_items.data.view(-1).tolist(),
                                     negative_scores.data.view(-1).tolist()]
        hit_ratio10, ndcg10 = self._metron.cal_hit_ratio(), self._metron.cal_ndcg()

        print('[Valid Epoch {}] HR10 = {:.4f}, NDCG10 = {:.4f}'.format(epoch_id, hit_ratio10, ndcg10))

        self._metron = MetronAtK(top_k=5)
        self._metron.subjects = [valid_users.data.view(-1).tolist(),
                                 valid_items.data.view(-1).tolist(),
                                 valid_scores.data.view(-1).tolist(),
                                 negative_users.data.view(-1).tolist(),
                                 negative_items.data.view(-1).tolist(),
                                 negative_scores.data.view(-1).tolist()]
        hit_ratio5, ndcg5 = self._metron.cal_hit_ratio(), self._metron.cal_ndcg()
        # self._writer.add_scalar('performance/HR', hit_ratio, epoch_id)
        # self._writer.add_scalar('performance/NDCG', ndcg, epoch_id)
        print('[Valid Epoch {}] HR5 = {:.4f}, NDCG5 = {:.4f}'.format(epoch_id, hit_ratio5, ndcg5))

        self._metron = MetronAtK(top_k=20)
        self._metron.subjects = [valid_users.data.view(-1).tolist(),
                                 valid_items.data.view(-1).tolist(),
                                 valid_scores.data.view(-1).tolist(),
                                 negative_users.data.view(-1).tolist(),
                                 negative_items.data.view(-1).tolist(),
                                 negative_scores.data.view(-1).tolist()]
        hit_ratio20, ndcg20 = self._metron.cal_hit_ratio(), self._metron.cal_ndcg()
        # self._writer.add_scalar('performance/HR', hit_ratio, epoch_id)
        # self._writer.add_scalar('performance/NDCG', ndcg, epoch_id)
        print('[Valid Epoch {}] HR20 = {:.4f}, NDCG20 = {:.4f}'.format(epoch_id, hit_ratio20, ndcg20))
        
        return hit_ratio10, ndcg10

    def save(self, epoch_id, hit_ratio, ndcg, mrr, loss):
        model_dir = './lstmadd_ckpts/{}_Epoch{}.pth'.format('lstm_time_attention_Ciao_seq10_sample_yj8_layer3neg10', epoch_id)
        # model_dir = 'E:/python_code/NCF/mlp_cpu/{}_Epoch{}.pth'.format('mlp_factor8neg4', epoch_id )
        state = {'net': self.model.state_dict(), 'epoch_id': epoch_id, 'HR': hit_ratio, 'ndcg': ndcg, 'mrr': mrr, 'loss': loss}
        torch.save(state, model_dir)


