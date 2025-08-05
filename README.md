
# Time-Enhanced Compound Geometric Operations for Temporal Knowledge Graph

This repository provides the official PyTorch implementation of the research paper Time-Enhanced Compound Geometric Operations for Temporal Knowledge Graph. It will update soon. Thanks for your attention.

### Requirements


* tqdm
* pytorch
* numpy
* scikit-learn
* scipy


### How to run

Step 1: pre-process the dataset
```
python process_icews.py
```
step 2: training the model
```
python  learner.py --dataset ICEWS14 --emb_reg 0.005 --time_reg 0.02 --learning_rate 0.01  --rank 10000  --batch_size 2000  --max_epochs 15 --model TTComE
```