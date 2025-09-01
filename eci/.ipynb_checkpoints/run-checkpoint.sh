conda create --name causal python=3.10 ipykernel -y
source activate causal

python main.py --model [MODEL_NAME]
# There are 3 options for available models: base, lstm, and gat.
