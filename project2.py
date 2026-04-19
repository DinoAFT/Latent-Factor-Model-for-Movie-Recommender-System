from surprise import SVD, KNNWithMeans, Dataset, Reader, accuracy
from surprise.model_selection import GridSearchCV, KFold

# Load data
reader = Reader(line_format='user item rating timestamp', sep='\t')

movie_train = Dataset.load_from_file('movielens_100k.base', reader=reader)
movie_test = Dataset.load_from_file('movielens_100k.test', reader=reader)

# Train latent factor model

# Parameter grid
param_grid = {
    'n_factors': [5, 10, 25, 50, 100, 250, 500], # Number of factors
    'reg_all': [0.005, 0.01, 0.025, 0.05, 0.1], # Regularization parameter
    'lr_all': [0.002, 0.005], # Test slow and fast learning rate
    'random_state': [42] # For reproducibility
}

# Cross-validation
cv = KFold(n_splits=5, random_state=42, shuffle=True)
gs = GridSearchCV(SVD, param_grid, measures=['rmse'], cv=cv)

gs.fit(movie_train)

# Best RMSE and parameters
print(f"Best RMSE: {gs.best_score['rmse']}")
print(f"Best parameters: {gs.best_params['rmse']}")

# Train best model from cv and calculate RMSE on test set
best = gs.best_estimator['rmse']
trainset = movie_train.build_full_trainset()
best.fit(trainset)

testset = [(line[0],line[1],line[2]) for line in movie_test.raw_ratings]
predict = best.test(testset)

rmse = accuracy.rmse(predict)
print(f"RMSE on test data: {rmse}")

# Baseline model: predict rating as user average
algo = KNNWithMeans(sim_options={'name': 'cosine', 'user_based': True})
algo.fit(trainset)
predict = algo.test(testset)

rmse = accuracy.rmse(predict)
print(f"User-Average Baseline RMSE: {rmse}")
