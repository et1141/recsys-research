# Run training on the profiles extracted by jev


Use the features extracted by jev and run the neighbour regularization training (for both MF + LightGCN)

Note:
Have to  decide how to agregate features extracted by jev;
for each user we update their profile?

what we do for each type of feature (noul/score/category?)

Same time, the training pipeline has to be written in a way it generalizes very well over time. Especially:
- let's to train with a subset of features
- adding new feature is easy (define it in config, define function/agregate strategy for it, ... ?)
- ...
