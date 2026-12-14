import numpy as np

# 입력 행렬: 변수 2개 × 학생 5명
X = np.array([
    [10, 9, 3, 2, 11],
    [5, 5, 2, 4, 1]
])

y = np.array([[90, 80, 50, 60, 40]])

# 초기 가중치
w = np.array([[0.0], [0.0]])
b = 0

# 학습률, 데이터 개수
alpha = 0.005
m = 5

for i in range(200):
    # 예측값 계산
    H = w.T @ X + b

    # 비용 계산
    cost = np.mean((H - y)**2)

    # 기울기 계산
    dw = (2 / m) * X @ (H - y).T

    # 가중치 갱신
    w = w - alpha * dw

H = w.T @ X + b

print("가중치:", w)
print("예측값:", H)
print("실제값:", y)
print(f"MSE: {np.mean((H - y)**2):.3f}")
