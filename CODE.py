
"""
WSN Coverage Optimization
Methods: Random, SPSO, FPSO, FPSO+ED

Requirements:
    numpy, pandas, matplotlib

Outputs:
    WSN_Results folder beside this script.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------- Configuration ---------------------------

L = 50.0
R_SENSE = 7.0
N_NODES = 25
GRID_STEP = 1.0

POP = 30
ITERS = 100
N_RUNS = 10
BASE_SEED = 42

W_MAX, W_MIN = 0.9, 0.4
C1, C2 = 1.8, 1.8
VMAX = 5.0

FREE_FRAC = 0.20
FREE_SIGMA = 1.5

ED_EVERY = 10
ED_STEPS = 5
ED_GAIN = 0.8

METHODS = ["Random", "SPSO", "FPSO", "FPSO+ED"]

OUT = Path(__file__).resolve().parent / "WSN_Results"
OUT.mkdir(exist_ok=True)


# --------------------------- Coverage Model ---------------------------

def make_grid(field_size, step):
    axis = np.arange(0, field_size + step * 0.5, step)
    xx, yy = np.meshgrid(axis, axis)
    return np.column_stack((xx.ravel(), yy.ravel()))


def coverage_rate(positions, points, radius):
    distances_sq = np.sum(
        (points[:, None, :] - positions[None, :, :]) ** 2,
        axis=2
    )
    covered = np.any(distances_sq <= radius ** 2, axis=1)
    return float(np.mean(covered))


def objective(position_vector, n_nodes, points, radius, field_size):
    positions = position_vector.reshape(n_nodes, 2)
    positions = np.clip(positions, 0, field_size)

    return coverage_rate(positions, points, radius)


# --------------------------- Random Deployment ---------------------------

def random_deployment(n_nodes, field_size, rng):
    return rng.uniform(0, field_size, size=(n_nodes, 2))


# --------------------------- PSO Algorithm ---------------------------

def run_pso(
    method, n_nodes, radius, field_size, points,
    population, iterations, w_max, w_min,
    c1, c2, vmax, free_frac, free_sigma,
    ed_every, ed_steps, ed_gain, rng
):

    dimensions = n_nodes * 2

    swarm = rng.uniform(
        0, field_size, size=(population, dimensions)
    )

    velocity = rng.uniform(
        -1, 1, size=(population, dimensions)
    )

    personal_best = swarm.copy()

    personal_scores = np.array([
        objective(p, n_nodes, points, radius, field_size)
        for p in swarm
    ])

    best_index = int(np.argmax(personal_scores))

    global_best = personal_best[best_index].copy()
    global_score = float(personal_scores[best_index])

    history = [global_score]

    n_free = max(1, int(round(n_nodes * free_frac)))

    for iteration in range(iterations):

        progress = iteration / max(1, iterations - 1)

        inertia = w_max - (w_max - w_min) * progress

        if method in ("FPSO", "FPSO+ED"):

            inertia = (
                w_min +
                (w_max - w_min) * (1 - progress ** 1.5)
            )

            adaptive_c1 = c1 * (1 - 0.5 * progress)
            adaptive_c2 = c2 * (0.5 + 0.5 * progress)

        else:
            adaptive_c1 = c1
            adaptive_c2 = c2

        r1 = rng.random((population, dimensions))
        r2 = rng.random((population, dimensions))

        velocity = (
            inertia * velocity
            + adaptive_c1 * r1 * (personal_best - swarm)
            + adaptive_c2 * r2 * (global_best - swarm)
        )

        velocity = np.clip(velocity, -vmax, vmax)

        swarm += velocity
        swarm = np.clip(swarm, 0, field_size)

        # Evaluate particles
        scores = np.array([
            objective(p, n_nodes, points, radius, field_size)
            for p in swarm
        ])

        # Update personal best
        improved = scores > personal_scores

        personal_best[improved] = swarm[improved]
        personal_scores[improved] = scores[improved]

        # Update global best
        best_index = int(np.argmax(personal_scores))

        if personal_scores[best_index] > global_score:

            global_score = float(personal_scores[best_index])
            global_best = personal_best[best_index].copy()

        # FPSO + Elite Diversification
        if method == "FPSO+ED" and (iteration + 1) % ed_every == 0:

            candidate = global_best.copy().reshape(n_nodes, 2)

            for _ in range(ed_steps):

                trial = candidate.copy()

                selected = rng.choice(
                    n_nodes, size=n_free, replace=False
                )

                trial[selected] += rng.normal(
                    0, free_sigma, size=(n_free, 2)
                ) * ed_gain

                trial = np.clip(trial, 0, field_size)

                trial_score = coverage_rate(
                    trial, points, radius
                )

                if trial_score > global_score:

                    global_score = trial_score
                    candidate = trial.copy()
                    global_best = candidate.ravel().copy()

            # Include improved solution in swarm
            worst_index = int(np.argmin(personal_scores))

            swarm[worst_index] = global_best.copy()
            personal_best[worst_index] = global_best.copy()
            personal_scores[worst_index] = global_score

        history.append(global_score)

    return (
        global_best.reshape(n_nodes, 2),
        global_score,
        history
    )


# --------------------------- Run Experiments ---------------------------

def main():

    rng = np.random.default_rng(BASE_SEED)

    points = make_grid(L, GRID_STEP)

    all_results = []
    all_histories = {}
    best_positions = {}
    best_scores = {}

    print("\nWSN COVERAGE OPTIMIZATION")
    print("=" * 45)

    for method in METHODS:

        print(f"\nRunning {method}...")

        method_histories = []
        method_positions = []
        method_scores = []

        for run in range(N_RUNS):

            run_rng = np.random.default_rng(
                BASE_SEED + run * 100 + METHODS.index(method)
            )

            if method == "Random":

                positions = random_deployment(
                    N_NODES, L, run_rng
                )

                score = coverage_rate(
                    positions, points, R_SENSE
                )

                history = [score] * (ITERS + 1)

            else:

                positions, score, history = run_pso(
                    method,
                    N_NODES,
                    R_SENSE,
                    L,
                    points,
                    POP,
                    ITERS,
                    W_MAX,
                    W_MIN,
                    C1,
                    C2,
                    VMAX,
                    FREE_FRAC,
                    FREE_SIGMA,
                    ED_EVERY,
                    ED_STEPS,
                    ED_GAIN,
                    run_rng
                )

            method_histories.append(history)
            method_positions.append(positions)
            method_scores.append(score)

            all_results.append({
                "Method": method,
                "Run": run + 1,
                "Coverage (%)": score * 100
            })

        all_histories[method] = np.mean(
            method_histories, axis=0
        )

        best_index = int(np.argmax(method_scores))

        best_positions[method] = method_positions[best_index]
        best_scores[method] = method_scores[best_index]

        print(
            f"Average Coverage: "
            f"{np.mean(method_scores) * 100:.2f}%"
        )

    # --------------------------- Save Results ---------------------------

    df = pd.DataFrame(all_results)

    df.to_csv(
        OUT / "coverage_results.csv",
        index=False
    )

    summary = df.groupby("Method")["Coverage (%)"].agg(
        ["mean", "std", "max", "min"]
    )

    summary.to_csv(
        OUT / "coverage_summary.csv"
    )

    print("\nCOVERAGE SUMMARY")
    print(summary.round(2))

    # --------------------------- Graph 1: Convergence ---------------------------

    plt.figure(figsize=(10, 6))

    for method in METHODS:

        plt.plot(
            np.arange(ITERS + 1),
            all_histories[method] * 100,
            label=method,
            linewidth=2
        )

    plt.xlabel("Iterations")
    plt.ylabel("Coverage (%)")
    plt.title("WSN Coverage Optimization - Convergence")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        OUT / "convergence_graph.png",
        dpi=300
    )

    # --------------------------- Graph 2: Sensor Deployment ---------------------------

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    for ax, method in zip(axes.flat, METHODS):

        positions = best_positions[method]

        ax.scatter(
            positions[:, 0],
            positions[:, 1],
            color="blue",
            marker="o",
            label="Sensors"
        )

        for x, y in positions:

            circle = plt.Circle(
                (x, y),
                R_SENSE,
                color="green",
                fill=False,
                alpha=0.25
            )

            ax.add_patch(circle)

        ax.set_xlim(0, L)
        ax.set_ylim(0, L)
        ax.set_aspect("equal")

        ax.set_title(
            f"{method} - {best_scores[method] * 100:.2f}% Coverage"
        )

        ax.set_xlabel("X Position (m)")
        ax.set_ylabel("Y Position (m)")
        ax.grid(True)

    plt.suptitle("WSN Sensor Deployment Comparison")
    plt.tight_layout()

    plt.savefig(
        OUT / "sensor_deployment.png",
        dpi=300
    )

    # --------------------------- Graph 3: Coverage Comparison ---------------------------

    plt.figure(figsize=(9, 6))

    mean_values = [
        df[df["Method"] == method]["Coverage (%)"].mean()
        for method in METHODS
    ]

    bars = plt.bar(
        METHODS,
        mean_values
    )

    plt.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

    plt.xlabel("Optimization Methods")
    plt.ylabel("Average Coverage (%)")
    plt.title("Average WSN Coverage Comparison")
    plt.ylim(0, 105)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUT / "coverage_comparison.png",
        dpi=300
    )

    # --------------------------- Graph 4: Coverage Distribution ---------------------------

    plt.figure(figsize=(9, 6))

    data = [
        df[df["Method"] == method]["Coverage (%)"].values
        for method in METHODS
    ]

    plt.boxplot(
        data,
        tick_labels=METHODS
    )

    plt.xlabel("Optimization Methods")
    plt.ylabel("Coverage (%)")
    plt.title("Coverage Distribution Across Runs")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUT / "coverage_distribution.png",
        dpi=300
    )

    # --------------------------- Display All Graphs ---------------------------

    print("\nAll graphs are being displayed...")

    plt.show()

    print("\nEXPERIMENT COMPLETED SUCCESSFULLY!")
    print(f"Results saved in: {OUT}")


if __name__ == "__main__":
    main()
