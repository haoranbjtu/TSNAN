import torch
from torch import nn
from metrics import MetronAtK
from parsers import parse_args
from torch.nn.utils.rnn import pad_sequence, pad_packed_sequence
import torch.nn.functional as F


args = parse_args()

class Attention(nn.Module):
    def __init__(self, hidden_size):
        super(Attention, self).__init__()
        self.hidden_size = hidden_size
        self.attention = nn.Linear(self.hidden_size, 1)

    def forward(self, lstm_output):
        attention_weights = F.softmax(self.attention(lstm_output), dim=1)
        return torch.sum(lstm_output * attention_weights, dim=1)



class LSTM_MLP(torch.nn.Module):
    def __init__(self, n_user,
                 n_item,
                 #dropouts # dropouts，层数-1，list
                 ):

        super(LSTM_MLP, self).__init__()

        self.layers = args.lstm_layers
        self.n_layers = len(args.lstm_layers)
        #self.dropouts = dropouts
        self.num_users = n_user
        self.num_items = n_item
        self.dropout = args.dropout  # dropout赋值

        self.embedding_user = nn.Embedding(self.num_users + 1, args.emb_user)  # 用户的embedding
        # self.embedding_item = nn.Embedding(self.num_items + 1, args.emb_item)  # 物品的embedding
        self.embedding_pseq = nn.Embedding(self.num_items + 1, args.emb_item)  # 序列的embedding
        self.LSTM = nn.LSTM(input_size=args.emb_item, hidden_size=args.hidden_size, num_layers=args.num_lstm_layers,
                            batch_first=True)  # , self.dropouts)
        self.dropout_layer = nn.Dropout(self.dropout)  # 添加Dropout层

        # 顺序叠加MLP
        #self.fc_layers = torch.nn.ModuleList()
        # self.mlp = nn.Sequential()
        self.fc_layers = nn.ModuleList()
        for i in range(1, self.n_layers):
            self.fc_layers.append(nn.Linear(args.lstm_layers[i - 1], args.lstm_layers[i]))
            # self.mlp.add_module("linear%d" % i, self.fc_layers[i - 1])#为什么是这样构建线性每一层的W
            # self.mlp.add_module("relu%d" % i, torch.nn.ReLU())
            #self.mlp.add_module("dropout%d" % i, torch.nn.Dropout(p=self.dropouts[i - 1]))#dropout是要做什么
        self.out = nn.Linear(in_features=args.lstm_layers[-1], out_features=1)  # layers[-1] --> 1最后的h
        self.logistic = torch.nn.Sigmoid()

        # for m in self.modules():
        #     if isinstance(m, nn.Embedding):
        #         nn.init.normal_(m.weight)
        #     elif isinstance(m, nn.Linear):  # 自己添加，需要实验时候检验
        #         nn.init.uniform_(m.weight)

    def forward(self,
                user_indices,  # 用户ID
                item_indices,  # 物品ID
                pseq_indices
                ):
        user_embedding = self.embedding_user(user_indices)
        # item_embedding = self.embedding_item(item_indices)
        pseq_embedding = self.embedding_pseq(pseq_indices)
        lstm_output, (hn, cn) = self.LSTM(pseq_embedding)
        # lstm_hidden.H = lstm_hidden.T
        lstm_hidden = hn[-1]
        lstm_hidden = self.dropout_layer(lstm_hidden)  # 在这里使用Dropout

        # vector = torch.cat([user_embedding, item_embedding, lstm_hidden], dim=-1)
        vector = torch.cat([user_embedding, lstm_hidden], dim=-1)
        for idx, _ in enumerate(range(len(self.fc_layers))):
            vector = self.fc_layers[idx](vector)
            vector = torch.nn.ReLU()(vector)
        logits = self.out(vector)
        rating = self.logistic(logits)

        return rating

    def weights_init(self, m):
        if isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight)
        elif isinstance(m, nn.Linear):  # 自己添加，需要实验时候检验
            nn.init.uniform_(m.weight)

class LSTM_MLP_with_Attention(LSTM_MLP):
    def __init__(self, n_user, n_item):
        super(LSTM_MLP_with_Attention, self).__init__(n_user, n_item)
        self.attention_layer = Attention(args.hidden_size)

    def forward(self, user_indices, item_indices, pseq_indices):
        user_embedding = self.embedding_user(user_indices)
        # item_embedding = self.embedding_item(item_indices)
        pseq_embedding = self.embedding_pseq(pseq_indices)
        lstm_output, (hn, cn) = self.LSTM(pseq_embedding)
        lstm_hidden = self.attention_layer(lstm_output)
        lstm_hidden = self.dropout_layer(lstm_hidden)

        vector = torch.cat([user_embedding, lstm_hidden], dim=-1)
        for idx, _ in enumerate(range(len(self.fc_layers))):
            vector = self.fc_layers[idx](vector)
            vector = torch.nn.ReLU()(vector)

        logits = self.out(vector)
        rating = self.logistic(logits)
        return rating

class LSTMEngine():
    def __init__(self, n_user, n_item):#, dropouts):
        self.n_user = n_user
        self.n_item = n_item
        self.loss = 0
        #self.dropouts = dropouts
        self.model = LSTM_MLP_with_Attention(self.n_user, self.n_item)
        if args.load:
            model_checkpoint = torch.load(
                './lstm_ckpts/{}_Epoch{}.pth'.format('lstm_without_item_ML_seq10_yj8_factor8_layer3neg4', args.pre_epoch))
            self.model.load_state_dict(model_checkpoint['net'])
            # else:
            #     self.model.apply(self.model.weights_init)
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        self.model.cuda()# Moves all model parameters and buffers to the GPU
        self._metron = MetronAtK(top_k=10)
        #self._writer = SummaryWriter(log_dir='runs/{}'.format(config['alias']))  # tensorboard writer
        #self._writer.add_text('config', str(config), 0)
        self.opt = torch.optim.Adam(self.model.parameters(),
                                    lr=args.lr,
                                    weight_decay=0.0000001)  #0.0000001 MLP model is sensitive to hyper params 0.0001似乎是经验值
        self.crit = torch.nn.BCELoss()  # 选择损失评估方式
        # self.crit = torch.nn.MSELoss()


    def train_an_epoch(self, train_loader, epoch_id):
        self.model.train()
        total_loss = 0
        for batch_id, batch in enumerate(train_loader):
            # assert isinstance(batch[0], torch.LongTensor)
            user, item, rating, pseq = batch[0], batch[1], batch[2], batch[3]
            rating = rating.float()
            self.loss = self.train_single_batch(user, item, rating, pseq)
            if batch_id % 1000 == 0:

                print('[Training Epoch {}] Batch {}, Loss {}'.format(epoch_id, batch_id, self.loss))
            total_loss += self.loss
        # self._writer.add_scalar('model/loss', total_loss, epoch_id)
        self.loss = total_loss/(batch_id+1)

    def train_single_batch(self, users, items, ratings, pseqs):
        users, items, ratings, pseqs = users.cuda(), items.cuda(), ratings.cuda(), pseqs.cuda()
        # items.data = self.embedding_lstm(items.data)
        self.opt.zero_grad()
        ratings_pred = self.model(users, items, pseqs)  # out=model(input) 输入是用户ID和物品ID       输入没做嵌入
        # out_pad, out_len = pad_packed_sequence(ratings_pred, batch_first=True)
        loss = self.crit(ratings_pred.view(-1), ratings)  # crit(out,target)
        loss.backward()
        self.opt.step()
        loss = loss.item()  # .item()是得到一个元素张量里面的元素值，具体就是 用于将一个零维张量转换成浮点数
        return loss

    def evaluate(self, evaluate_data, epoch_id):
        # assert hasattr(self, 'model'), 'Please specify the exact model !'
        self.model.eval()  # 测试时都有
        with torch.no_grad():
            test_users, test_items, test_pseqs = evaluate_data[0], evaluate_data[1], evaluate_data[2]  # 获得测试用户及其项目
            negative_users, negative_items, negative_pseqs = evaluate_data[6], evaluate_data[7], evaluate_data[8]  # 获得对应的99个neg项目和其对应的用户tensor
            # if self.config['use_cuda'] is True:
            test_users = test_users.cuda()
            test_items = test_items.cuda()
            test_pseqs = test_pseqs.cuda()
            negative_users = negative_users.cuda()
            negative_items = negative_items.cuda()
            negative_pseqs = negative_pseqs.cuda()
            test_scores = self.model(test_users, test_items, test_pseqs)  # out=model(input) 输入是用户ID和物品ID 获得预测的test_user_item评分
            # negative_scores = self.model(negative_users, negative_items, negative_pseqs)  # 获得预测的neg评分
            for num_neg in range(99):
                negative_user = negative_users[num_neg::99]
                negative_item = negative_items[num_neg::99]
                negative_pseq = negative_pseqs[num_neg::99]
                negative_score = self.model(negative_user, negative_item, negative_pseq)
                if num_neg == 0:
                    negative_scores = negative_score
                else:
                    negative_scores = torch.cat([negative_scores, negative_score], dim=-1)
            negative_scores = negative_scores.reshape([-1, 1])  # 获得预测的neg评分
            # if self.config['use_cuda'] is True:
            # test_users = test_users.cpu()
            # test_items = test_items.cpu()
            # test_scores = test_scores.cpu()
            # negative_users = negative_users.cpu()
            # negative_items = negative_items.cpu()
            # negative_scores = negative_scores.cpu()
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
        print('[Evluating Epoch {}] HR10 = {:.4f}, NDCG10 = {:.4f}, MRR10 = {:.4f}'.format(epoch_id, hit_ratio10, ndcg10, mrr10))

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
        print('[Evluating Epoch {}] HR5 = {:.4f}, NDCG5 = {:.4f}, MRR5 = {:.4f}'.format(epoch_id, hit_ratio5, ndcg5, mrr5))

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
        print('[Evluating Epoch {}] HR20 = {:.4f}, NDCG20 = {:.4f}, MRR20 = {:.4f}'.format(epoch_id, hit_ratio20, ndcg20, mrr20))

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
        return hit_ratio10, ndcg10, mrr100

    def save(self, epoch_id, hit_ratio, ndcg, mrr, loss):
        model_dir = './lstm_ckpts/{}_Epoch{}.pth'.format('lstm_attention_Ciao_seq10_yj8_factor8_layer3neg4', epoch_id)
        state = {'net': self.model.state_dict(), 'epoch_id': epoch_id, 'HR': hit_ratio, 'ndcg': ndcg, 'mrr': mrr, 'loss': loss}
        torch.save(state, model_dir)
