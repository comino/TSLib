export CUDA_VISIBLE_DEVICES=0

model_name=Times2D

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id weather_720_96 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 720 \
  --label_len 48 \
  --pred_len 96 \
  --enc_in 21 \
  --e_layers 3 \
  --n_heads 16 \
  --d_model 64 \
  --d_ff 64 \
  --patch_length 48 32 16 6 3 \
  --dropout 0.5 \
  --batch_size 128 \
  --des 'Exp' \
  --itr 1 \
  --train_epochs 50 \
  --patience 5 \
  --lradj TST


python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id weather_720_192 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 720 \
  --label_len 48 \
  --pred_len 192 \
  --enc_in 21 \
  --e_layers 3 \
  --n_heads 16 \
  --d_model 64 \
  --d_ff 64 \
  --patch_length 48 32 16 6 3 \
  --dropout 0.5 \
  --batch_size 128 \
  --des 'Exp' \
  --itr 1 \
  --train_epochs 50 \
  --patience 5 \
  --lradj TST


python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id weather_720_336 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 720 \
  --label_len 48 \
  --pred_len 336 \
  --enc_in 21 \
  --e_layers 3 \
  --n_heads 16 \
  --d_model 64 \
  --d_ff 64 \
  --patch_length 48 32 16 6 3 \
  --dropout 0.5 \
  --batch_size 128 \
  --des 'Exp' \
  --itr 1 \
  --train_epochs 50 \
  --patience 5 \
  --lradj TST


python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id weather_720_720 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 720 \
  --label_len 48 \
  --pred_len 720 \
  --enc_in 21 \
  --e_layers 3 \
  --n_heads 16 \
  --d_model 64 \
  --d_ff 64 \
  --patch_length 48 32 16 6 3 \
  --dropout 0.5 \
  --batch_size 128 \
  --des 'Exp' \
  --itr 1 \
  --train_epochs 50 \
  --patience 5 \
  --lradj TST
