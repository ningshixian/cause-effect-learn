import argparse

def parse_args():
    parser = argparse.ArgumentParser(description='ECI')

    # Model parameters
    parser.add_argument('--model',            default='base',           type=str,     help='select model for training, evaluation and testing')
    parser.add_argument('--model_name',       default='roberta-base',   type=str,     help='PLM used to be encoder')
    parser.add_argument('--embedding_size',   default=768,              type=int,     help='PLM embedding size')
    parser.add_argument('--plm_len',          default=200,              type=int,     help='PLM max padding length')
    parser.add_argument('--mlp_size',         default=2,                type=int,     help='mlp layer_size')

    # Training parameters
    parser.add_argument('--batch_size',       default=16,               type=int,     help='batchsize for optimizer updates')
    parser.add_argument('--num_epoch',        default=10,               type=int,     help='number of total epochs to run')
    parser.add_argument('--lr',               default=5e-6,             type=float,   help='initial learning rate')

    # Others
    parser.add_argument('--seed', default=2022, type=int, help='Seed for reproducibility')
    parser.add_argument('--log', default='./out/', type=str, help='Log result file name')

    # Dataset parameters
    parser.add_argument('--fold', default=1, type=int, help='Fold number used to be test set')
    parser.add_argument('--sample_rate', default=0, type=float, help='Delete {sample_rate}% of Negative samples')

    args = parser.parse_args()
    return args