import math
import random
import matplotlib.pyplot as plt

def dist(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])

def shortest_hamilton_path(points):
    n = len(points)
    d = [[dist(points[i], points[j]) for j in range(n)] for i in range(n)]

    INF = float("inf")
    dp = [[INF] * n for _ in range(1 << n)]
    parent = [[-1] * n for _ in range(1 << n)]

    for i in range(n):
        dp[1 << i][i] = 0

    for mask in range(1 << n):
        for j in range(n):
            if not (mask & (1 << j)):
                continue

            old = mask ^ (1 << j)
            if old == 0:
                continue

            for k in range(n):
                if old & (1 << k):
                    val = dp[old][k] + d[k][j]
                    if val < dp[mask][j]:
                        dp[mask][j] = val
                        parent[mask][j] = k

    full = (1 << n) - 1
    end = min(range(n), key=lambda j: dp[full][j])
    length = dp[full][end]

    path = []
    mask = full
    cur = end

    while cur != -1:
        path.append(cur)
        pre = parent[mask][cur]
        mask ^= 1 << cur
        cur = pre

    path.reverse()
    return length, path


def project_to_disk(p):
    x, y = p
    r = math.hypot(x, y)

    if r <= 1:
        return [x, y]

    return [x / r, y / r]


def random_point():
    """
    混合采样：
    一部分点在圆内均匀随机；
    一部分点偏向圆周；
    一部分点偏向圆心。
    """
    u = random.random()

    if u < 0.20:
        r = 1.0
    elif u < 0.30:
        r = random.random() * 0.05
    elif u < 0.50:
        r = 0.85 + 0.15 * random.random()
    else:
        r = math.sqrt(random.random())

    theta = 2 * math.pi * random.random()
    return [r * math.cos(theta), r * math.sin(theta)]


def random_configuration(n):
    return [random_point() for _ in range(n)]


def mutate(points, T):
    """
    对构型做随机变异。
    T 是温度，越大扰动越大。
    """
    points = [p[:] for p in points]
    n = len(points)
    move = random.random()

    if move < 0.58:
        # 普通高斯扰动
        i = random.randrange(n)
        points[i] = project_to_disk([
            points[i][0] + random.gauss(0, T),
            points[i][1] + random.gauss(0, T)
        ])

    elif move < 0.75:
        # 把一个点推到圆周上，并轻微改变角度
        i = random.randrange(n)
        theta = math.atan2(points[i][1], points[i][0])
        theta += random.gauss(0, 3.5 * T)
        points[i] = [math.cos(theta), math.sin(theta)]

    elif move < 0.86:
        # 把一个点推到圆心附近
        i = random.randrange(n)
        points[i] = [random.gauss(0, 0.5 * T), random.gauss(0, 0.5 * T)]

    elif move < 0.95:
        # 整体旋转，保留相对形状
        angle = random.gauss(0, 2 * T)
        c = math.cos(angle)
        s = math.sin(angle)

        points = [
            [c * x - s * y, s * x + c * y]
            for x, y in points
        ]

    else:
        # 重置一个点
        i = random.randrange(n)
        points[i] = random_point()

    return points


def local_polish(points, rounds=20):
    """
    最后做局部精修：
    试着把点吸到圆心或圆周；
    再做小步坐标扰动。
    """
    points = [p[:] for p in points]
    best, _ = shortest_hamilton_path(points)

    directions = [
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (1, -1), (-1, 1), (-1, -1)
    ]

    directions = [
        (x / math.hypot(x, y), y / math.hypot(x, y))
        for x, y in directions
    ]

    step = 0.12

    for _ in range(rounds):
        improved = False

        # 尝试把每个点吸到圆心或圆周
        for i in range(len(points)):
            old = points[i][:]
            x, y = old
            r = math.hypot(x, y)
            theta = math.atan2(y, x) if r > 1e-12 else 0

            candidates = [
                [0, 0],
                [math.cos(theta), math.sin(theta)]
            ]

            for cand in candidates:
                points[i] = cand
                value, _ = shortest_hamilton_path(points)

                if value > best:
                    best = value
                    old = cand[:]
                    improved = True
                else:
                    points[i] = old[:]

        # 小步局部搜索
        for i in range(len(points)):
            old = points[i][:]

            for dx, dy in directions:
                cand = project_to_disk([
                    old[0] + step * dx,
                    old[1] + step * dy
                ])

                points[i] = cand
                value, _ = shortest_hamilton_path(points)

                if value > best:
                    best = value
                    old = cand[:]
                    improved = True
                else:
                    points[i] = old[:]

        if improved:
            step *= 0.80
        else:
            step *= 0.55

    return best, points


def optimize(n=5, population=80, generations=800, seed=2026):
    random.seed(seed)

    pop = []

    for _ in range(population):
        points = random_configuration(n)
        value, _ = shortest_hamilton_path(points)
        pop.append((value, points))

    best_value, best_points = max(pop, key=lambda x: x[0])
    best_points = [p[:] for p in best_points]

    history = [best_value]
    T = 0.22

    for _ in range(generations):
        pop.sort(key=lambda x: x[0], reverse=True)

        elite_count = max(4, population // 5)
        elites = pop[:elite_count]

        new_pop = elites[:]

        while len(new_pop) < population:
            base_value, base_points = random.choice(elites)
            cand_points = mutate(base_points, T)
            cand_value, _ = shortest_hamilton_path(cand_points)

            if cand_value >= base_value:
                new_pop.append((cand_value, cand_points))
            else:
                prob = math.exp((cand_value - base_value) / max(T, 1e-12))

                if random.random() < prob:
                    new_pop.append((cand_value, cand_points))
                else:
                    fresh = random_configuration(n)
                    fresh_value, _ = shortest_hamilton_path(fresh)
                    new_pop.append((fresh_value, fresh))

        pop = new_pop

        cur_value, cur_points = max(pop, key=lambda x: x[0])

        if cur_value > best_value:
            best_value = cur_value
            best_points = [p[:] for p in cur_points]

        history.append(best_value)
        T *= 0.986

    polished_value, polished_points = local_polish(best_points)

    if polished_value > best_value:
        best_value = polished_value
        best_points = polished_points
        history.append(best_value)

    best_value, best_path = shortest_hamilton_path(best_points)
    return best_value, best_points, best_path, history


def plot_configuration(points, path, value):
    fig, ax = plt.subplots(figsize=(6, 6))

    circle = plt.Circle((0, 0), 1, fill=False, linewidth=2)
    ax.add_patch(circle)

    path_points = [points[i] for i in path]
    px = [p[0] for p in path_points]
    py = [p[1] for p in path_points]

    ax.plot(px, py, linewidth=2.5, color="tab:orange", label="shortest path")

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]

    ax.scatter(xs, ys, s=90, color="tab:blue", zorder=3)

    for i, (x, y) in enumerate(points):
        ax.text(x + 0.035, y + 0.035, str(i), fontsize=12)

    ax.set_aspect("equal")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(f"Best configuration, shortest path = {value:.6f}")

    plt.savefig("best_configuration.png", dpi=200, bbox_inches="tight")
    plt.show()


def plot_history(history):
    target = 2 + 2 * math.sqrt(2)

    plt.figure(figsize=(7, 4))
    plt.plot(history, label="best found")
    plt.axhline(target, linestyle="--", color="red", label=r"$2+2\sqrt{2}$")

    plt.xlabel("generation")
    plt.ylabel("best shortest path")
    plt.title("Optimization history")
    plt.grid(alpha=0.3)
    plt.legend()

    plt.savefig("optimization_history.png", dpi=200, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    n = 5

    value, points, path, history = optimize(
        n=n,
        population=100,
        generations=1000,
        seed=2026
    )

    print("搜索得到的最大最短路径：")
    print(value)

    print()
    print("理论值：")
    print(2 + 2 * math.sqrt(2))

    print()
    print("最短路径访问顺序：")
    print(path)

    print()
    print("点的位置：")
    for i, p in enumerate(points):
        r = math.hypot(p[0], p[1])
        print(f"{i}: ({p[0]: .6f}, {p[1]: .6f}), r = {r:.6f}")

    plot_configuration(points, path, value)
    plot_history(history)