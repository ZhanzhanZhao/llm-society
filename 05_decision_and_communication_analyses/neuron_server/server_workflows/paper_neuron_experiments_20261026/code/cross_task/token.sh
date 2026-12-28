# python train.py \
#   --dataset_pt dataset.pt \
#   --C $1 \
#   --test_size 0.2 \
#   --out_model pt/lr_l1_$1.pt

# python token_ridge_train.py \
#   --dataset_pt token_dataset_social.pt \
#   --alpha 1.0 \
#   --test_size 0.2 \
#   --seed 1234 \
#   --max_iter 5000 \
#   --tol 1e-4 \
#   --out_model token_pt/token_ridge_social_alpha_1.0.pt

python token_ridge_train.py \
  --dataset_pt token_dataset_social.pt \
  --model_type lasso \
  --alpha $1 \
  --out_model token_pt/token_lasso_social_alpha_$1.pt \
  --max_iter 5000