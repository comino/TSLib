
model_name=TSMixer
learning_rate=0.001

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_512_96 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 512 \
  --label_len 96 \
  --pred_len 96 \
  --e_layers 8 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --d_model 64 \
  --des 'Exp' \
  --itr 1 \
  --learning_rate 0.0001 \
  --dropout 0.7 \
  --revin 1 \
  --train_epochs 100 \
  --patience 5 \
  --lradj constant


python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_512_192 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 512 \
  --label_len 96 \
  --pred_len 192 \
  --e_layers 8 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --d_model 256 \
  --des 'Exp' \
  --itr 1 \
  --learning_rate 0.0001 \
  --dropout 0.7 \
  --revin 1 \
  --train_epochs 100 \
  --patience 5 \
  --lradj constant

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_512_336 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 512 \
  --label_len 96 \
  --pred_len 336 \
  --e_layers 6 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --d_model 512 \
  --des 'Exp' \
  --itr 1 \
  --learning_rate 0.0001 \
  --dropout 0.7 \
  --revin 1 \
  --train_epochs 100 \
  --patience 5 \
  --lradj constant


python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_512_720 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 512 \
  --label_len 96 \
  --pred_len 720 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --d_model 256 \
  --des 'Exp' \
  --itr 1 \
  --learning_rate 0.0001 \
  --dropout 0.9 \
  --revin 1 \
  --train_epochs 100 \
  --patience 5 \
  --lradj constant
