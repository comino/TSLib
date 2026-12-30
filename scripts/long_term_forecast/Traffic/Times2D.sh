export CUDA_VISIBLE_DEVICES=0

model_name=Times2D

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_96_96 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --enc_in 862 \
  --e_layers 3 \
  --n_heads 4 \
  --d_model 1024 \
  --d_ff 2024 \
  --dropout 0.5 \
  --patch_length 48 32 16 6 3 \
  --des 'Exp' \
  --itr 1 \
  --train_epochs 50 \
  --patience 5 \
  --batch_size 16 \
  --lradj TST


python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_96_192 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --enc_in 862 \
  --e_layers 3 \
  --n_heads 4 \
  --d_model 1024 \
  --d_ff 2024 \
  --dropout 0.5 \
  --patch_length 48 32 16 6 3 \
  --des 'Exp' \
  --itr 1 \
  --train_epochs 50 \
  --patience 5 \
  --batch_size 16 \
  --lradj TST


python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_96_336 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --enc_in 862 \
  --e_layers 3 \
  --n_heads 4 \
  --d_model 1024 \
  --d_ff 2024 \
  --dropout 0.5 \
  --patch_length 48 32 16 6 3 \
  --des 'Exp' \
  --itr 1 \
  --train_epochs 50 \
  --patience 5 \
  --batch_size 16 \
  --lradj TST


python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_96_720 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --enc_in 862 \
  --e_layers 3 \
  --n_heads 4 \
  --d_model 1024 \
  --d_ff 2024 \
  --dropout 0.5 \
  --patch_length 48 32 16 6 3 \
  --des 'Exp' \
  --itr 1 \
  --train_epochs 50 \
  --patience 5 \
  --batch_size 16 \
  --lradj TST
