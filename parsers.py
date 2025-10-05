
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Run model.")
    parser.add_argument('--num_epoch', type=int, default=100,
                        help='epoch.')
    parser.add_argument('--data_dir', nargs='?', default=r'./ratings.dat',
                        help='Input data path.')
    parser.add_argument('--data_dir2', nargs='?', default=r'./yelp.csv',
                        help='Input data path.')
    parser.add_argument('--n_emb', type=int, default=16,
                        help='latent_dim_mf')
    parser.add_argument('--hidden_size', type=int, default=64,
                        help='latent_dim_lstm_hidden')
    parser.add_argument('--emb_lstm', type=int, default=64,
                        help='latent_dim_lstm_hidden')
    parser.add_argument('--num_lstm_layers', type=int, default=1,
                        help='lstm层数')
    parser.add_argument('--max_len', type=int, default=50,
                        help='sequence长度')
    parser.add_argument('--layers', default=[128, 64, 32, 16],
                        help='商品商品MLP层.')
    parser.add_argument('--mlp_layers', default=[128, 64, 32, 16],
                        help='用户商品MLP层.')
    parser.add_argument('--lstm_layers', default=[128, 64, 32, 16],
                        help='用户商品MLP层.')
    parser.add_argument('--alpha', type=float, default=0.8,
                        help='alpha的值.')
    parser.add_argument('--yj_num', type=int, default=10,
                        help='yj的数量.')
    parser.add_argument('--rate_num', type=int, default=8,
                        help='rate的种类.')
    parser.add_argument('--emb_user', type=int, default=64,
                        help='user的嵌入维度.')
    parser.add_argument('--emb_item', type=int, default=64,
                        help='item的嵌入维度.')
    parser.add_argument('--emb_yj', type=int, default=64,
                        help='yj的维度')
    parser.add_argument('--emb_tj', type=int, default=64,
                        help='tj的维度')
    parser.add_argument('--emb_rj', type=int, default=64,
                        help='rj的维度')
    parser.add_argument('--dropout', type=float, default=0.0,
                        help='丢弃率')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_neg', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-5,
                        help='Learning rate.')
    parser.add_argument('--top_k', type=int, default=10,
                        help='k.')
    parser.add_argument('--gpuid', type=int, default=0,
                        help='gpu_id')
    parser.add_argument('--threshold', type=float, default=0.2,
                        help='threshold of valid')
    parser.add_argument('--load', type=int, default=0,
                        help='是否加载之前数据继续训练')
    parser.add_argument('--pre_epoch', type=int, default=-1,
                        help='之前已经进行到的轮次')
    return parser.parse_args()
