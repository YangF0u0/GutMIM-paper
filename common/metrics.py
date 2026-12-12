from sklearn.metrics import roc_auc_score,average_precision_score
def binary_oof_metrics(truth,score):
    return {'auroc':float(roc_auc_score(truth,score)), 'average_precision':float(average_precision_score(truth,score))}
def macro_mean(values):
    if not values:raise ValueError('macro axis must not be empty')
    return sum(values)/len(values)
