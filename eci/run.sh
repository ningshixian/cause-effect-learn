conda create --name causal python=3.10 ipykernel -y
source activate causal

# There are 3 options for available models: base, lstm, and gat.

# roberta-base
CUDA_VISIBLE_DEVICES=4 python main.py \
--model 'base' \
--model_name '/lpai/volumes/nlp-data-ga/nsx/models/roberta-base' \
--embedding_size 768 \
--plm_len 200 \
--batch_size 16 \
--num_epoch 10 \
--lr 5e-6 \
--fold 1

# bert-base-uncased
CUDA_VISIBLE_DEVICES=4 python main.py \
--model 'base' \
--model_name '/lpai/volumes/nlp-data-ga/nsx/models/bert-base-uncased' \
--embedding_size 768 \
--plm_len 200 \
--batch_size 16 \
--num_epoch 10 \
--lr 5e-6 \
--fold 1
