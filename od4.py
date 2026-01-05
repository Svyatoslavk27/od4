# ==========================================
# 1. ІМПОРТ БІБЛІОТЕК
# ==========================================
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Налаштування для графіків
sns.set(style="whitegrid")

# Функція для відображення результатів
def evaluate_model(model, X_test, y_test, title="Model Evaluation"):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"\n--- {title} ---")
    print(f"Accuracy: {acc:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Матриця плутанини
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f"Confusion Matrix: {title}\nAccuracy: {acc:.4f}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()

# ==========================================
# ЗАВДАННЯ 1: DATASET IRIS
# ==========================================
print("="*40)
print("ЗАВДАННЯ 1: IRIS DATASET")
print("="*40)

# 1. Завантаження даних
iris = datasets.load_iris()
X_iris = iris.data
y_iris = iris.target
class_names_iris = iris.target_names

# 2. Розбиття на train/test
X_train_iris, X_test_iris, y_train_iris, y_test_iris = train_test_split(
    X_iris, y_iris, test_size=0.3, random_state=42
)

# 3. Стандартизація (важливо для SVM та LogReg)
scaler_iris = StandardScaler()
X_train_iris = scaler_iris.fit_transform(X_train_iris)
X_test_iris = scaler_iris.transform(X_test_iris)

# 4. Моделі (OvR та OvO)
models_iris = [
    ("LogReg (OvR)", OneVsRestClassifier(LogisticRegression())),
    ("LogReg (OvO)", OneVsOneClassifier(LogisticRegression())),
    ("SVM (OvR)", OneVsRestClassifier(SVC(kernel='linear'))),
    ("SVM (OvO)", OneVsOneClassifier(SVC(kernel='linear')))
]

# 5. Навчання та оцінка
for name, model in models_iris:
    model.fit(X_train_iris, y_train_iris)
    evaluate_model(model, X_test_iris, y_test_iris, title=f"Iris - {name}")


# ==========================================
# ЗАВДАННЯ 2: DATASET MNIST
# ==========================================
print("\n" + "="*40)
print("ЗАВДАННЯ 2: MNIST DATASET")
print("="*40)

# 1. Завантаження даних (завантажується з OpenML, може зайняти хвилину)
print("Завантаження MNIST... (це може зайняти час)")
mnist = datasets.fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
X_mnist = mnist.data
y_mnist = mnist.target.astype(int)

# 2. Нормалізація даних (пікселі 0-255 -> 0-1)
X_mnist = X_mnist / 255.0

# !!! ОПТИМІЗАЦІЯ ШВИДКОДІЇ !!!
# Використовуємо лише 5000 зразків для навчання, щоб код виконавсь миттєво.
# Для повної точності (як у методичці) змініть train_size на 60000.
X_train_mnist, X_test_mnist, y_train_mnist, y_test_mnist = train_test_split(
    X_mnist, y_mnist, train_size=5000, test_size=1000, random_state=42, stratify=y_mnist
)

print(f"Розмір навчальної вибірки: {X_train_mnist.shape[0]}")
print(f"Розмір тестової вибірки: {X_test_mnist.shape[0]}")

# 3. Моделі для MNIST
# Використовуємо SVM (rbf) для кращої якості на картинках
models_mnist = [
    ("LogReg (OvR)", OneVsRestClassifier(LogisticRegression(max_iter=1000))),
    ("SVM (OvO)", OneVsOneClassifier(SVC(kernel='rbf', C=10, gamma='scale')))
]

# 4. Навчання та оцінка
for name, model in models_mnist:
    print(f"\nНавчання моделі {name}...")
    model.fit(X_train_mnist, y_train_mnist)
    evaluate_model(model, X_test_mnist, y_test_mnist, title=f"MNIST - {name}")

print("Роботу завершено.")