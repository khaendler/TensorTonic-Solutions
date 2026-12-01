import math

def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    """
    Returns a predicted class label for every test sample.
    """
    classes = sorted(set(y_train))
    n, d = len(y_train), len(X_train[0])
    class_data = {cls: [] for cls in classes}
    for i in range(n):
        class_data[y_train[i]].append(X_train[i])

    priors, means, variances = {}, {}, {}
    for cls in classes:
        data = class_data[cls]
        nc = len(data)
        
        priors[cls] = nc / n
        means[cls] = [sum(data[i][j] for i in range(nc)) / nc for j in range(d)]
        variances[cls] = [sum((data[i][j] - means[cls][j])**2 for i in range(nc)) / nc for j in range(d)]

    eps = 1e-9
    preds = []
    for sample in X_test:
        best_cls = classes[0]
        best_log_posterior = -math.inf
        for cls in classes:
            log_prior = math.log(priors[cls])
            log_prob = 0
            for j in range(d):
                var = variances[cls][j] + eps
                lhs = -math.log(2 * math.pi * var)
                rhs = ((sample[j] - means[cls][j]) ** 2) / (2 * var)
                log_prob += lhs - rhs
                
            log_posterior = log_prior + log_prob
            if best_log_posterior < log_posterior:
                best_cls = cls
                best_log_posterior = log_posterior

        preds.append(best_cls)

    return preds