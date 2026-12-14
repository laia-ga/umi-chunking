"""Compara los resultados de distintos modelos de reranking."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# RUTAS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = PROJECT_ROOT / "output" / "judge"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "output"
    / "graphics"
    / "reranking"
)


# ============================================================
# MODELOS DE RERANKING
# ============================================================

FILES = {
    "GTE Alibaba": (
        "reranking_alibaba/"
        "local_judge_alibaba_c20_top10.csv"
    ),
    "BGE v2 M3": (
        "reranking_bge/"
        "local_judge_bge_c20_top10.csv"
    ),
    "Qwen3 0.6B": (
        "reranking_qwen_0_6b/"
        "local_judge_qwen_0_6_c20_top10.csv"
    ),
    "Qwen3 4B": (
        "reranking_qwen_4b/"
        "local_judge_qwen_4_c20_top10.csv"
    ),
    "Qwen3 8B": (
        "reranking_qwen_8b/"
        "local_judge_qwen_8b_c20_top10.csv"
    ),
}


K_VALUES = (3, 5, 7, 10)

METRICS = (
    "Mean_nDCG",
    "HitRate",
    "MRR",
)


# ============================================================
# ARGUMENTOS CLI
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Compara modelos de reranking."
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=INPUT_DIR,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )

    return parser.parse_args()


# ============================================================
# CÁLCULO DE MÉTRICAS
# ============================================================

def dcg(scores):

    scores = np.asarray(scores, dtype=float)

    gains = (2 ** scores) - 1

    discounts = np.log2(
        np.arange(2, len(scores) + 2)
    )

    return float(np.sum(gains / discounts))


def ndcg_at_k(scores, k):

    ranked_scores = list(scores)[:k]

    # Ideal fijo: todos los chunks tienen score 2.
    ideal_scores = [2] * k

    ideal_dcg = dcg(ideal_scores)

    if ideal_dcg == 0:
        return 0.0

    return dcg(ranked_scores) / ideal_dcg


def hit_at_k(scores, k):

    return int(
        any(score == 2 for score in scores[:k])
    )


def reciprocal_rank_at_k(scores, k):

    for rank, score in enumerate(
        scores[:k],
        start=1,
    ):

        if score == 2:
            return 1.0 / rank

    return 0.0


# ============================================================
# CARGAR RESULTADOS DEL JUDGE
# ============================================================

def load_judge_file(path):

    if not path.is_file():
        raise FileNotFoundError(
            f"No existe el archivo: {path}"
        )

    df = pd.read_csv(
        path,
        dtype={"question_id": str},
    )

    required_columns = {
        "question_id",
        "rank",
        "relevance_score",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Faltan columnas en {path.name}: "
            f"{sorted(missing)}"
        )

    if df.empty:
        raise ValueError(
            f"El archivo está vacío: {path}"
        )

    if df["question_id"].isna().any():
        raise ValueError(
            f"Hay preguntas sin question_id en {path.name}"
        )

    df["rank"] = pd.to_numeric(
        df["rank"],
        errors="coerce",
    )

    if (
        df["rank"].isna().any()
        or (df["rank"] < 1).any()
        or (df["rank"] % 1 != 0).any()
    ):
        raise ValueError(
            f"Hay ranks no válidos en {path.name}"
        )

    df["rank"] = df["rank"].astype(int)

    df["relevance_score"] = pd.to_numeric(
        df["relevance_score"],
        errors="coerce",
    )

    # Identificar evaluaciones inválidas o fallidas.
    df["valid_score"] = (
        df["relevance_score"].isin([0, 1, 2])
    )

    # No debe haber dos chunks con el mismo rank
    # para una misma pregunta.
    duplicated = df.duplicated(
        subset=["question_id", "rank"],
        keep=False,
    )

    if duplicated.any():
        raise ValueError(
            f"Hay ranks duplicados en {path.name}"
        )

    return df.sort_values(
        ["question_id", "rank"]
    )


# ============================================================
# VALIDAR PREGUNTAS COMPARABLES
# ============================================================

def get_comparable_questions(datasets, k):

    valid_questions = []

    for model_name, df in datasets.items():

        model_questions = set()

        for question_id, group in df.groupby(
            "question_id"
        ):

            top = group[group["rank"] <= k]

            expected_ranks = set(
                range(1, k + 1)
            )

            observed_ranks = set(
                top["rank"]
            )

            # Excluir preguntas con posiciones ausentes.
            if observed_ranks != expected_ranks:
                continue

            # Excluir preguntas con errores del judge.
            if not top["valid_score"].all():
                continue

            model_questions.add(question_id)

        valid_questions.append(model_questions)

        print(
            f"{model_name} | @{k}: "
            f"{len(model_questions)} preguntas válidas"
        )

    # Utilizar exactamente las mismas preguntas
    # para comparar todos los modelos.
    common_questions = set.intersection(
        *valid_questions
    )

    if not common_questions:
        raise ValueError(
            f"No hay preguntas comparables para k={k}"
        )

    return common_questions


# ============================================================
# MÉTRICAS POR MODELO
# ============================================================

def calculate_model_metrics(
    df,
    comparable_questions,
):

    summary = {}

    summary["n_questions_total"] = (
        df["question_id"].nunique()
    )

    summary["n_chunks"] = len(df)

    summary["n_invalid_scores"] = (
        (~df["valid_score"]).sum()
    )

    question_metrics = []

    for k in K_VALUES:

        valid_ids = comparable_questions[k]

        selected = df[
            df["question_id"].isin(valid_ids)
            & (df["rank"] <= k)
        ]

        ndcg_values = []
        hit_values = []
        mrr_values = []

        for question_id, group in selected.groupby(
            "question_id"
        ):

            group = group.sort_values("rank")

            scores = (
                group["relevance_score"]
                .astype(int)
                .tolist()
            )

            ndcg = ndcg_at_k(scores, k)

            hit = hit_at_k(scores, k)

            mrr = reciprocal_rank_at_k(scores, k)

            ndcg_values.append(ndcg)
            hit_values.append(hit)
            mrr_values.append(mrr)

            question_metrics.append({
                "question_id": question_id,
                "k": k,
                "nDCG": ndcg,
                "Hit": hit,
                "MRR": mrr,
            })

        summary[f"Mean_nDCG@{k}"] = np.mean(
            ndcg_values
        )

        summary[f"HitRate@{k}"] = np.mean(
            hit_values
        )

        summary[f"MRR@{k}"] = np.mean(
            mrr_values
        )

        summary[f"n_questions@{k}"] = len(
            ndcg_values
        )

    # --------------------------------------------------------
    # DISTRIBUCIÓN DE SCORES EN TOP 10
    # --------------------------------------------------------

    top10 = df[
        df["question_id"].isin(
            comparable_questions[10]
        )
        & (df["rank"] <= 10)
    ]

    counts = (
        top10["relevance_score"]
        .value_counts()
    )

    total = len(top10)

    for score in (0, 1, 2):

        summary[f"%score{score}@10"] = (
            100 * counts.get(score, 0) / total
            if total > 0
            else 0.0
        )

    return summary, pd.DataFrame(
        question_metrics
    )


# ============================================================
# GRÁFICA DE MÉTRICAS
# ============================================================

def plot_metrics(summary, output_dir):

    labels = summary["model"].tolist()

    x = np.arange(len(K_VALUES))

    width = 0.8 / len(labels)

    for metric in METRICS:

        fig, ax = plt.subplots(
            figsize=(10, 5.5)
        )

        for i, row in summary.iterrows():

            values = [
                row[f"{metric}@{k}"]
                for k in K_VALUES
            ]

            offset = (
                i - (len(labels) - 1) / 2
            ) * width

            bars = ax.bar(
                x + offset,
                values,
                width=width,
                label=row["model"],
            )

            ax.bar_label(
                bars,
                fmt="%.3f",
                fontsize=7,
                padding=2,
                rotation=90,
            )

        ax.set_xticks(
            x,
            [f"@{k}" for k in K_VALUES],
        )

        ax.set_ylabel(metric)

        ax.set_xlabel("Top-k")

        ax.set_title(
            f"Reranking model comparison — {metric}"
        )

        ax.set_ylim(
            0,
            min(
                1.12,
                summary[
                    [
                        f"{metric}@{k}"
                        for k in K_VALUES
                    ]
                ].max().max() + 0.12,
            ),
        )

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.25,
        )

        ax.set_axisbelow(True)

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=3,
            frameon=False,
        )

        fig.tight_layout()

        fig.savefig(
            output_dir / f"comparison_{metric}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)


# ============================================================
# CURVAS DE RENDIMIENTO SEGÚN TOP-K
# ============================================================

def plot_metric_curves(summary, output_dir):

    for metric in METRICS:

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        for _, row in summary.iterrows():

            values = [
                row[f"{metric}@{k}"]
                for k in K_VALUES
            ]

            ax.plot(
                K_VALUES,
                values,
                marker="o",
                linewidth=2,
                label=row["model"],
            )

        ax.set_xticks(K_VALUES)

        ax.set_xlabel("Top-k")

        ax.set_ylabel(metric)

        ax.set_title(
            f"{metric} across retrieval depths"
        )

        ax.grid(
            linestyle="--",
            alpha=0.3,
        )

        ax.legend(
            frameon=False
        )

        fig.tight_layout()

        fig.savefig(
            output_dir / f"curve_{metric}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)


# ============================================================
# HEATMAP DE TODAS LAS MÉTRICAS
# ============================================================

def plot_heatmap(summary, output_dir):

    columns = [
        f"{metric}@{k}"
        for metric in METRICS
        for k in K_VALUES
    ]

    matrix = summary.set_index(
        "model"
    )[columns]

    values = matrix.to_numpy()

    fig, ax = plt.subplots(
        figsize=(15, 5)
    )

    image = ax.imshow(
        values,
        cmap="viridis",
        aspect="auto",
    )

    ax.set_xticks(
        np.arange(len(columns)),
        columns,
        rotation=45,
        ha="right",
    )

    ax.set_yticks(
        np.arange(len(matrix.index)),
        matrix.index,
    )

    for i in range(values.shape[0]):

        for j in range(values.shape[1]):

            value = values[i, j]

            normalized = image.norm(value)

            ax.text(
                j,
                i,
                f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=9,
                color=(
                    "white"
                    if normalized < 0.5
                    else "black"
                ),
            )

    # Separar visualmente las familias de métricas.
    for position in (3.5, 7.5):

        ax.axvline(
            position,
            color="white",
            linewidth=2,
        )

    fig.colorbar(
        image,
        ax=ax,
        label="Metric value",
    )

    ax.set_title(
        "Reranking models — Evaluation metrics"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "comparison_heatmap.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# DISTRIBUCIÓN DE SCORES
# ============================================================

def plot_score_distribution(summary, output_dir):

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    bottom = np.zeros(len(summary))

    colors = {
        0: "#CC6677",
        1: "#DDCC77",
        2: "#228833",
    }

    labels = {
        0: "Score 0 — Irrelevant",
        1: "Score 1 — Partially relevant",
        2: "Score 2 — Relevant",
    }

    for score in (0, 1, 2):

        values = summary[
            f"%score{score}@10"
        ].to_numpy()

        bars = ax.bar(
            summary["model"],
            values,
            bottom=bottom,
            color=colors[score],
            label=labels[score],
        )

        bar_labels = [
            f"{value:.1f}%" if value >= 3 else ""
            for value in values
        ]

        ax.bar_label(
            bars,
            labels=bar_labels,
            label_type="center",
            fontsize=9,
        )

        bottom += values

    ax.set_ylabel("Percentage of chunks (%)")

    ax.set_ylim(0, 100)

    ax.set_title(
        "Relevance score distribution — Top 10"
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        frameon=False,
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "score_distribution_top10.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# GRÁFICA RESUMEN TOP-5
# ============================================================

def plot_top5_summary(summary, output_dir):

    ordered = summary.sort_values(
        "Mean_nDCG@5",
        ascending=False,
    )

    metrics = [
        "Mean_nDCG@5",
        "HitRate@5",
        "MRR@5",
    ]

    y = np.arange(len(ordered))

    height = 0.24

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for i, metric in enumerate(metrics):

        bars = ax.barh(
            y + (i - 1) * height,
            ordered[metric],
            height=height,
            label=metric,
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4,
            fontsize=9,
        )

    ax.set_yticks(
        y,
        ordered["model"],
    )

    ax.invert_yaxis()

    ax.set_xlim(0, 1.1)

    ax.set_xlabel("Metric value")

    ax.set_title(
        "Reranking model comparison — Top 5"
    )

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3,
    )

    ax.set_axisbelow(True)

    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=3,
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "comparison_top5.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    input_dir = args.input_dir.resolve()

    output_dir = args.output_dir.resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. CARGAR ARCHIVOS
    # --------------------------------------------------------

    datasets = {}

    for model_name, filename in FILES.items():

        path = input_dir / filename

        print(f"\nCargando {model_name}:")
        print(path)

        df = load_judge_file(path)

        datasets[model_name] = df

        print(
            f"Preguntas: {df['question_id'].nunique()}"
        )

        print(f"Chunks: {len(df)}")

        print(
            "Scores inválidos: "
            f"{(~df['valid_score']).sum()}"
        )

    # --------------------------------------------------------
    # 2. SELECCIONAR PREGUNTAS COMPARABLES
    # --------------------------------------------------------

    comparable_questions = {}

    for k in K_VALUES:

        print(f"\nValidación de preguntas @{k}")

        comparable_questions[k] = (
            get_comparable_questions(
                datasets,
                k,
            )
        )

        print(
            "Preguntas comunes a todos los modelos: "
            f"{len(comparable_questions[k])}"
        )

    # --------------------------------------------------------
    # 3. CALCULAR MÉTRICAS
    # --------------------------------------------------------

    summaries = []

    all_question_metrics = []

    for model_name, df in datasets.items():

        metrics, question_metrics = (
            calculate_model_metrics(
                df,
                comparable_questions,
            )
        )

        summaries.append({
            "model": model_name,
            **metrics,
        })

        question_metrics.insert(
            0,
            "model",
            model_name,
        )

        all_question_metrics.append(
            question_metrics
        )

    summary = pd.DataFrame(summaries)

    per_question = pd.concat(
        all_question_metrics,
        ignore_index=True,
    )

    # --------------------------------------------------------
    # 4. GUARDAR RESULTADOS
    # --------------------------------------------------------

    summary.to_csv(
        output_dir / "reranking_metrics.csv",
        index=False,
        float_format="%.6f",
    )

    per_question.to_csv(
        output_dir / "reranking_per_question.csv",
        index=False,
        float_format="%.6f",
    )

    # --------------------------------------------------------
    # 5. GENERAR GRÁFICAS
    # --------------------------------------------------------

    plot_metrics(summary, output_dir)

    plot_metric_curves(summary, output_dir)

    plot_heatmap(summary, output_dir)

    plot_score_distribution(summary, output_dir)

    plot_top5_summary(summary, output_dir)

    # --------------------------------------------------------
    # 6. MOSTRAR RANKING FINAL
    # --------------------------------------------------------

    ranking = summary.sort_values(
        "Mean_nDCG@5",
        ascending=False,
    )

    ranking.to_csv(
        output_dir / "reranking_ranking.csv",
        index=False,
        float_format="%.6f",
    )

    print("\n" + "=" * 70)
    print("RANKING DE MODELOS")
    print("=" * 70)

    print(
        ranking[
            [
                "model",
                "Mean_nDCG@5",
                "HitRate@5",
                "MRR@5",
                "Mean_nDCG@10",
                "HitRate@10",
                "MRR@10",
                "%score2@10",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nMejor modelo según nDCG@5:")

    print(
        ranking.iloc[0]["model"]
    )

    print(f"\nResultados guardados en: {output_dir}")


if __name__ == "__main__":
    main()