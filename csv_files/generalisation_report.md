# Generalisation report (train row = seen sources, new mixtures)

             n  score_1_minus_rmse    rmse    bias  pearson_r  within_0.05  within_0.10  presence_auc
split                                                                                                
train    24000              0.9748  0.0252  0.0033     0.9944       0.9518       0.9887        0.9976
val       9000              0.9623  0.0377 -0.0031     0.9870       0.9022       0.9689        0.9944
test      9000              0.9510  0.0490 -0.0065     0.9789       0.8740       0.9517        0.9880
holdout  18000              0.9619  0.0381 -0.0029     0.9871       0.9050       0.9691        0.9958
overall  60000              0.9645  0.0355 -0.0010     0.9886       0.9186       0.9743        0.9955

val: RMSE gap vs train +0.0126; skill vs constant 83.9%
  -> 0.99 target not met (reported as is)
test: RMSE gap vs train +0.0239; skill vs constant 79.4%
  -> unseen sources are harder: add independent vessel recordings first, then regularise
  -> 0.99 target not met (reported as is)
holdout: RMSE gap vs train +0.0129; skill vs constant 84.0%
  -> 0.99 target not met (reported as is)

Leave-station-out:
          station     n  score  constant_score
   1 Richards Bay 28864 0.9020          0.7631
  13 Saldhana Bay  6807 0.9201          0.7626
         2 Durban  6023 0.9302          0.7642
    3 Cape_Recife  3026 0.9454          0.7733
    4 Bird Island  7577 0.9219          0.7636
5 St Croix Island 12988 0.9316          0.7625
      6 Riy_Banks  2592 0.9392          0.7679
     7 St_Francis  5358 0.8372          0.7648
      9 Fish Hoek  6765 0.9009          0.7639

Synthetic scores do not establish accuracy on natural vessel activity.