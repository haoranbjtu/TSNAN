import torch
from torch import nn
from metrics import MetronAtK
from parsers import parse_args
args = parse_args()

class NSVD(torch.nn.Module):
    def __init__(self, n_user, # 用户数
                 n_item, # 物品数
                 layers, # MLP每一层的神经元数，list
                 #dropouts # dropouts，层数-1，list
                 # alpha,
                 yj,
                 tj
                 ):

        super(NSVD, self).__init__()

        # self.alpha = alpha
        self.layers = layers
        self.n_layers = len(layers)
        #self.dropouts = dropouts
        self.num_users = n_user
        self.num_items = n_item
        self.latent_dim = int(layers[0] / 2)
        self.batch_size = args.batch_size
        self.embedding_user = nn.Embedding(self.num_users + 1, args.emb_user)  # 用户的embedding，维度为MLP第一层/2
        # self.embedding_item = nn.Embedding(self.num_items, self.latent_dim)  # 物品的embedding，维度为MLP第一层/2
        self.embedding_item = nn.Embedding(self.num_items + 1, args.emb_item)  # 物品的embedding
        self.embedding_item2 = nn.Embedding(self.num_items + 1, args.emb_item)  # 物品的embedding
        self.embedding_item_time = nn.Embedding(366, args.emb_item)     # 物品q的时间embedding
        self.embedding_yj = nn.Embedding(num_embeddings=self.num_items + 1, embedding_dim=args.emb_yj)
        self.embedding_tj = nn.Embedding(366, args.emb_tj)  #和yj的操作一致，最后再连接起来
        # self.vector_user = nn.Embedding(self.num_users, 1)  # FloatTensor 6040[]
        # self.vector_item = nn.Embedding(self.num_items, 1)  # FloatTensor 3070[]
        self.yj = yj
        self.tj = tj

        # 顺序叠加MLP
        #self.fc_layers = torch.nn.ModuleList()
        # self.mlp = nn.Sequential()
        self.fc_layers = nn.ModuleList()
        for i in range(1, self.n_layers):
            self.fc_layers.append(nn.Linear(layers[i - 1], layers[i]))
            # self.mlp.add_module("linear%d" % i, self.fc_layers[i - 1])#为什么是这样构建线性每一层的W
            # self.mlp.add_module("relu%d" % i, torch.nn.ReLU())
            #self.mlp.add_module("dropout%d" % i, torch.nn.Dropout(p=self.dropouts[i - 1]))#dropout是要做什么
        self.time_layers = nn.ModuleList()
        for i2 in range(1, self.n_layers):
            self.time_layers.append(nn.Linear(layers[i2 - 1], layers[i2]))

        # self.out = nn.Linear(in_features=args.layers[-1] * args.yj_num, out_features=1)  # layers[-1] --> 1最后的h
        # self.out2 = nn.Linear(in_features=args.layers[-1] * args.yj_num, out_features=1)  # 2对应的是t的
        self.out1 = nn.Linear(in_features=args.layers[-1], out_features=1)  # layers[-1] --> 1最后的h
        self.out2 = nn.Linear(in_features=args.layers[-1], out_features=1)  # 2对应的是t的
        self.out = nn.Linear(in_features=args.yj_num, out_features=1)
        self.logistic = torch.nn.Sigmoid()


        # for m in self.modules():
        #     if isinstance(m, nn.Embedding):
        #         nn.init.normal_(m.weight)
        #     elif isinstance(m, nn.Linear):  # 自己添加，需要实验时候检验
        #         nn.init.uniform_(m.weight)

    def forward(self,
                user_indices,  # 用户ID   1024 LongTensor
                item_indices,  # 物品ID   1024 LongTensor
                item_time
                # u,  #均值
                # yj,  # 所有用户评价过物品集合list
                ):
        # user_embedding = self.embedding_user(user_indices)
        item_embedding = self.embedding_item(item_indices)
        time_embedding = self.embedding_item_time(item_time)
        # item_embedding2 = self.embedding_item2(item_indices)


        # u = u.cuda()
        # bu = self.vector_user(user_indices)
        # bi = self.vector_item(item_indices)


        # svd_vector = torch.cat([user_embedding, item_embedding], dim=-1)
        # #dim=-1,1 都可以使一个batch中的2*1024个一一对应的cat成1024个而不是前1024个为u后1024个为i共4028个
        #
        # for idx, _ in enumerate(range(len(self.fc_layers))):
        #     svd_vector = self.fc_layers[idx](svd_vector)
        #     svd_vector = torch.nn.ReLU()(svd_vector)


        # flag = 0
        # I = 0
        # imp = torch.zeros(self.batch_size)
        # for item in implicit_embedding[user_indices]:###########implicit_embedding是所有用户对其自身yj的embedding vector，item_embedding是qi
        #     imp_vector = torch.cat([item_embedding, item], dim=-1)
        #     for idx, _ in enumerate(range(len(self.fc_layers))):
        #         imp_vector = self.fc_layers[idx](imp_vector)
        #         imp_vector = torch.nn.ReLU()(imp_vector)
        #
        #     implicit = self.out(imp_vector)
        #     # implicit = self.logistic(imp_vector)
        #
        #     imp += implicit#  这里的+表示公式里的Σ
            # if flag == 0:
            #     flag = 1
            #     imp = implicit
            # else:
            #     imp += implicit  # 这里的+表示公式里的Σ

            # I += 1
        # yj_yingshe = yj_yingshe.cuda()


        # yj_yingshe = self.get_yingshe(yj)
        yj_tensor = torch.LongTensor(self.yj)
        yj_tensor = yj_tensor.cuda()
        yj_yingshe = self.embedding_yj(yj_tensor)

        tj_tensor = torch.LongTensor(self.tj)
        tj_tensor = tj_tensor.cuda()
        tj_yingshe = self.embedding_tj(tj_tensor)

        yj_vector = yj_yingshe[user_indices - 1]
        yj_vector = yj_vector.reshape(-1, args.emb_yj)
        items_embedding = item_embedding
        times_embedding = time_embedding

        for i in range(args.yj_num - 1):# 有几个yj就建立几个对应的qi
            items_embedding = torch.cat([items_embedding, item_embedding], dim=-1)
            times_embedding = torch.cat([times_embedding, time_embedding], dim=-1)

        items_embedding = items_embedding.reshape(-1, args.emb_item)# 这里有问题，
        times_embedding = times_embedding.reshape(-1, args.emb_item)

        tj_vector = tj_yingshe[user_indices - 1]
        tj_vector = tj_vector.reshape(-1, args.emb_tj)



        imp_vector = torch.cat([items_embedding, yj_vector], dim=-1)
        time_vector = torch.cat([times_embedding, tj_vector], dim=-1)
        # imp_vector = torch.cat([items_embedding, yj_vector / args.yj_num**args.alpha], dim=-1)
        # imp_vector = torch.cat([items_embedding, yj_vector ** args.alpha], dim=-1)


        for idx, _ in enumerate(range(len(self.fc_layers))):
            imp_vector = self.fc_layers[idx](imp_vector)
            imp_vector = torch.nn.ReLU()(imp_vector)
        # imp_vector = imp_vector.reshape(-1, args.layers[-1] * args.yj_num)
        for idx2, _2 in enumerate(range(len(self.time_layers))):
            time_vector = self.time_layers[idx2](time_vector)
            time_vector = torch.nn.ReLU()(time_vector)
        # time_vector = time_vector.reshape(-1, args.layers[-1] * args.yj_num)



        # logits = self.out(imp_vector * time_vector)
        # vector = imp_vector * time_vector
        out1 = self.out1(imp_vector)
        out2 = self.out2(time_vector)
        out1 = self.logistic(out1.reshape([-1, args.yj_num]))  # (batch_size, 8)
        out2 = self.logistic(out2.reshape([-1, args.yj_num]))  # (batch_size, 8)
        denominator = torch.sum(torch.exp(out2), dim=-1)    # (batch_size)
        denominators = denominator.reshape([-1, 1]).repeat(1, args.yj_num)  # (batch_size, 8)
        weigh = torch.exp(out2) / denominators
        out = weigh * out1
        # out = out1
        logits = self.out(out)

        rating = self.logistic(logits)



        # rating = bi + bu + u + rating
        # rating = self.logistic(rating)

        return rating

    def weights_init(self, m):
        if isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight)
        elif isinstance(m, nn.Linear):  # 自己添加，需要实验时候检验
            nn.init.uniform_(m.weight)

    # def one_hot(self, id, batch_size, num):#试过没问题，返回的是[[],[],[]……,[]]1024个id的独热编码
    #     id = id.resize_(batch_size, 1)
    #     m_zeros = torch.zeros(batch_size, num)
    #     one_hot = m_zeros.scatter_(1, id, 1)
    #     return one_hot


#让get vetor = 映射
    # def get_yingshe(self, yj_list):
    #     flag = 0
    #     for item in yj_list:
    #         yj = torch.LongTensor(item)
    #         yj = yj.cuda()
    #         yj = self.embedding_yj(yj)
    #         # yj = yj / len(item) ** self.alpha
    #         yj = yj.sum(dim=0)
    #         if flag == 0:
    #             vector = yj.unsqueeze(0)
    #             flag += 1
    #         else:
    #             vector = torch.cat([vector, yj.unsqueeze(0)])   #这里的cat表示公式里的Σ
    #     return yj



class NSVDEngine3():
    def __init__(self, n_user, n_item, layers, yj, tj):#, dropouts):
        self.n_user = n_user
        self.n_item = n_item
        self.layers = layers
        self.loss = 0
        # self.u = me
        # self.alpha = args.alpha
        self.yj = yj
        self.tj = tj
        # self.u = self.u.cuda()

        #self.dropouts = dropouts
        self.model = NSVD(self.n_user, self.n_item, self.layers, self.yj, self.tj)#, self.dropouts)
        self.model.apply(self.model.weights_init)
        if torch.cuda.is_available():
            torch.cuda.set_device(args.gpuid)
        self.model.cuda()  # Moves all model parameters and buffers to the GPU
        self._metron = MetronAtK(top_k=args.top_k)
        self.opt = torch.optim.Adam(self.model.parameters(),
                                    lr=args.lr,
                                    weight_decay=0.0000001)  # 0.0001似乎是经验值
        # self.opt = torch.optim.SGD(self.model.parameters(),
        #                             lr=args.lr,
        #                             weight_decay=0)
        self.crit = torch.nn.BCELoss()  # 选择损失评估方式
        # self.crit = torch.nn.MSELoss()

    def train_an_epoch(self, train_loader, epoch_id):
        self.model.train()
        total_loss = 0
        for batch_id, batch in enumerate(train_loader):
            # assert isinstance(batch[0], torch.LongTensor)
            user, item, rating, item_time = batch[0], batch[1], batch[2], batch[4]
            rating = rating.float()
            self.loss = self.train_single_batch(user, item, rating, item_time)
            if batch_id % 1000 == 0:
                print('[Training Epoch {}] Batch {}, Loss {}'.format(epoch_id, batch_id, self.loss))
            total_loss += self.loss
        # self._writer.add_scalar('model/loss', total_loss, epoch_id)
        self.loss = total_loss/(batch_id+1)

    def train_single_batch(self, users, items, ratings, item_time):
        users, items, ratings, item_time = users.cuda(), items.cuda(), ratings.cuda(), item_time.cuda()
        self.opt.zero_grad()
        # yj = self.yj
        # yj.cuda()
        ratings_pred = self.model(users, items, item_time)  # out=model(input) 输入是用户ID和物品ID
        loss = self.crit(ratings_pred.view(-1), ratings)  # crit(out,target)
        loss.backward()
        self.opt.step()
        loss = loss.item()  # .item()是得到一个元素张量里面的元素值，具体就是 用于将一个零维张量转换成浮点数
        return loss

    def evaluate(self, evaluate_data, epoch_id):
        # assert hasattr(self, 'model'), 'Please specify the exact model !'
        self.model.eval()  # 测试时都有
        with torch.no_grad():
            test_users, test_items, test_item_time = evaluate_data[0], evaluate_data[1], evaluate_data[3]  # 获得测试用户及其项目
            negative_users, negative_items, negative_item_time = evaluate_data[4], evaluate_data[5], evaluate_data[7]  # 获得对应的99个neg项目和其对应的用户tensor
            # if self.config['use_cuda'] is True:
            test_users = test_users.cuda()
            test_items = test_items.cuda()
            test_item_time = test_item_time.cuda()

            negative_users = negative_users.cuda()
            negative_items = negative_items.cuda()
            negative_item_time = negative_item_time.cuda()

            test_scores = self.model(test_users, test_items, test_item_time)  # out=model(input) 输入是用户ID和物品ID 获得预测的test_user_item评分
            for num_neg in range(99):
                negative_user = negative_users[num_neg::99]
                negative_item = negative_items[num_neg::99]
                negative_time = negative_item_time[num_neg::99]
                negative_score = self.model(negative_user, negative_item, negative_time)
                if num_neg == 0:
                    negative_scores = negative_score
                else:
                    negative_scores = torch.cat([negative_scores, negative_score], dim=-1)
            negative_scores = negative_scores.reshape([-1, 1])  # 获得预测的neg评分

                # negative_scores = self.model(negative_users, negative_items, negative_item_time)  # 获得预测的neg评分
            # if self.config['use_cuda'] is True:
            # test_users = test_users.cpu()
            # test_items = test_items.cpu()
            # test_scores = test_scores.cpu()
            # y = y.cpu()
            self._metron = MetronAtK(top_k=10)
            self._metron.subjects = [test_users.data.view(-1).tolist(),
                                     test_items.data.view(-1).tolist(),
                                     test_scores.data.view(-1).tolist(),
                                     negative_users.data.view(-1).tolist(),
                                     negative_items.data.view(-1).tolist(),
                                     negative_scores.data.view(-1).tolist()]
        hit_ratio10, ndcg10 = self._metron.cal_hit_ratio(), self._metron.cal_ndcg()
        # self._writer.add_scalar('performance/HR', hit_ratio, epoch_id)
        # self._writer.add_scalar('performance/NDCG', ndcg, epoch_id)
        print('[Evluating Epoch {}] HR10 = {:.4f}, NDCG10 = {:.4f}'.format(epoch_id, hit_ratio10, ndcg10))

        self._metron = MetronAtK(top_k=5)
        self._metron.subjects = [test_users.data.view(-1).tolist(),
                                 test_items.data.view(-1).tolist(),
                                 test_scores.data.view(-1).tolist(),
                                 negative_users.data.view(-1).tolist(),
                                 negative_items.data.view(-1).tolist(),
                                 negative_scores.data.view(-1).tolist()]
        hit_ratio5, ndcg5 = self._metron.cal_hit_ratio(), self._metron.cal_ndcg()
        # self._writer.add_scalar('performance/HR', hit_ratio, epoch_id)
        # self._writer.add_scalar('performance/NDCG', ndcg, epoch_id)
        print('[Evluating Epoch {}] HR5 = {:.4f}, NDCG5 = {:.4f}'.format(epoch_id, hit_ratio5, ndcg5))

        self._metron = MetronAtK(top_k=20)
        self._metron.subjects = [test_users.data.view(-1).tolist(),
                                 test_items.data.view(-1).tolist(),
                                 test_scores.data.view(-1).tolist(),
                                 negative_users.data.view(-1).tolist(),
                                 negative_items.data.view(-1).tolist(),
                                 negative_scores.data.view(-1).tolist()]
        hit_ratio20, ndcg20 = self._metron.cal_hit_ratio(), self._metron.cal_ndcg()
        # self._writer.add_scalar('performance/HR', hit_ratio, epoch_id)
        # self._writer.add_scalar('performance/NDCG', ndcg, epoch_id)
        print('[Evluating Epoch {}] HR20 = {:.4f}, NDCG20 = {:.4f}'.format(epoch_id, hit_ratio20, ndcg20))
        return hit_ratio10, ndcg10

    def save(self, epoch_id, hit_ratio, ndcg, loss):
        model_dir = './nsvd_ckpts/{}_Epoch{}.pth'.format('time_attention_Yelp_seq10_yj10_factor8_layer3neg4', epoch_id)
        # model_dir = 'E:/python_code/NCF/mlp_cpu/{}_Epoch{}.pth'.format('mlp_factor8neg4', epoch_id )
        state = {'net': self.model.state_dict(), 'epoch_id': epoch_id, 'HR': hit_ratio, 'ndcg': ndcg, 'loss': loss}
        torch.save(state, model_dir)
