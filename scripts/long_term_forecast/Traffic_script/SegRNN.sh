export CUDA_VISIBLE_DEVICES=0

model_name=SegRNN

seq_len=96
for pred_len in 96 192 336 720
do
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_$seq_len'_'$pred_len \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len $seq_len \
  --pred_len $pred_len \
  --seg_len 24 \
  --enc_in 862 \
  --d_model 512 \
  --dropout 0 \
  --learning_rate 0.003 \
  --des 'Exp' \
  --itr 1 \
  --label_len 0 \
  --channel_id 0 \
  --revin 1 \
  --batch_size 8 \
  --train_epochs 30 \
  --patience 10 \
  --lradj segrnn
done

