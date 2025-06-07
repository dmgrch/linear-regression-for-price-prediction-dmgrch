import numpy as np
from sklearn.model_selection import train_test_split  # type: ignore


class GDRegressor:
    def __init__(self, alpha=0.001, n_iter=100, progress=True):
        self.alpha = alpha
        self.n_iter = n_iter
        self.progress = progress
        self.coef_ = None
        self.intercept_ = None
        self.theta_history = []
        self.loss_history = []

    def fit(self, X_train, y_train):
        """
        Подбирает коэффициенты линейной модели, ориентируясь на отклонение
        предсказаний от реальных данных по MSE с помощью градиентного спуска.
        """
        X = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
        y = np.array(y_train).reshape(-1, 1)
        m, n = X.shape

        theta = np.zeros((n, 1))

        self.theta_history = [[] for _ in range(n)]
        self.loss_history = []

        for i in range(self.n_iter):
            preds = X @ theta
            error = preds - y
            grad = (1 / m) * X.T @ (preds - y)
            theta -= self.alpha * grad

            for j in range(n):
                self.theta_history[j].append(theta[j, 0])
            loss = (1 / (2 * m)) * np.sum(error**2)
            self.loss_history.append(loss)

            if self.progress and i % 1000 == 0:
                print(f"Iteration {i}: Loss = {loss}")

        self.intercept_ = theta[0, 0]
        self.coef_ = theta[1:, 0]

    def predict(self, X_test):
        """
        Считает предсказание, подставив в линейную модель найденные коэффициенты.
        """
        return X_test @ self.coef_ + self.intercept_


def z_scaler(feature):
    """
    Проводит стандартизацию для X.
    Возвращает обновленную матрицу X.
    """
    mean = np.mean(feature, axis=0)
    std = np.std(feature, axis=0)
    return (feature - mean) / std


def min_max(feature):
    """
    Проводит минимаксную нормализацию для X.
    Возвращает обновленную матрицу X.
    """
    min_val = np.min(feature, axis=0)
    max_val = np.max(feature, axis=0)
    return (feature - min_val) / (max_val - min_val)


def rmse(y_hat, y):
    """
    Считает и возвращает корень из среднеквадратичной ошибки.
    """
    y_hat = np.ravel(y_hat)
    y = np.ravel(y)
    return np.sqrt(np.mean((y_hat - y) ** 2))


def r_squared(y_hat, y):
    """
    Считает и возвращает коэффициент детерминации.
    """
    y_hat = np.ravel(y_hat)
    y = np.ravel(y)
    ss_res = np.sum((y_hat - y) ** 2)
    ss_tot = np.sum((y_hat - np.mean(y_hat)) ** 2)
    return 1 - ss_res / ss_tot


def find_optimal_params(X, y):
    """
    Подбирает лучшие гиперпараметры для поданных модели данных.
    Нужно разбить данные на тренировочную и тестовую выборки,
    обучать модель с разными гиперпараметрами на тренировочной выборке, оценивать на тестовой.
    Вернуть нужно лучшие гиперпараметры: max_iter, alpha.
    Лучшие - это те, при которых на тестовой выборке R^2 ≥ 0.49, RMSE ≤ 6.45.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=18)

    alphas = np.linspace(0.0001, 0.01, 20)
    iters = [3000, 7000, 15000, 25000]

    best_params = None
    best_r2 = float("-inf")

    for alpha in alphas:
        for n_iter in iters:
            model = GDRegressor(alpha=alpha, n_iter=n_iter, progress=False)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            curr_rmse = rmse(y_test, y_pred)
            curr_r2 = r_squared(y_test, y_pred)

            if curr_rmse < 6.45 and curr_r2 > best_r2:
                best_r2 = curr_r2
                best_params = (n_iter, alpha)

    return best_params
