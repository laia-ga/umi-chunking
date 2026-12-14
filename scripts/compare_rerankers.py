"""Compare rerankers against dense retrieval using existing judge CSVs.
Save in scripts/compare_rerankers.py and run from the repository root.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / 'output' / 'judge'
OUTPUT_DIR = PROJECT_ROOT / 'output' / 'graphics' / 'reranking'
BASELINE = 'Dense (baseline)'
FILES = {
    BASELINE: 'hybrid_retrieval/qwen_uro_JSON_dense/local_judge_qwen3_embedding_4b_dense_top30_urology.csv',
    'GTE Alibaba': 'reranking_alibaba/local_judge_alibaba_c20_top10.csv',
    'BGE v2 M3': 'reranking_bge/local_judge_bge_c20_top10.csv',
    'Qwen3 0.6B': 'reranking_qwen_0_6b/local_judge_qwen_0_6_c20_top10.csv',
    'Qwen3 4B': 'reranking_qwen_4b/local_judge_qwen_4_c20_top10.csv',
    'Qwen3 8B': 'reranking_qwen_8b/local_judge_qwen_8b_c20_top10.csv',
}
K_VALUES = (3, 5, 7, 10)
METRICS = ('Mean_nDCG', 'HitRate', 'MRR')
LABELS = {'Mean_nDCG': 'Mean nDCG (fixed ideal)', 'HitRate': 'HitRate', 'MRR': 'MRR'}
COLORS = dict(zip(FILES, plt.get_cmap('tab10').colors))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=INPUT_DIR)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--common-top10', action='store_true',
                        help='Use the same complete set of questions at every cutoff.')
    return parser.parse_args()


def dcg(scores):
    scores = np.asarray(scores, dtype=float)
    return float(np.sum((2 ** scores - 1) / np.log2(np.arange(2, len(scores) + 2))))


def ndcg_at_k(scores, k):
    return dcg(scores[:k]) / dcg([2] * k)


def hit_at_k(scores, k):
    return int(any(s == 2 for s in scores[:k]))


def reciprocal_rank_at_k(scores, k):
    return next((1.0 / i for i, s in enumerate(scores[:k], 1) if s == 2), 0.0)


def load_judge_file(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, dtype={'question_id': str})
    required = {'question_id', 'rank', 'relevance_score'}
    if required - set(df):
        raise ValueError(f'{path}: missing columns {sorted(required - set(df))}')
    if df.empty or df['question_id'].isna().any():
        raise ValueError(f'{path}: empty CSV or missing question_id')
    df['rank'] = pd.to_numeric(df['rank'], errors='coerce')
    if (~np.isfinite(df['rank']) | (df['rank'] < 1) | (df['rank'] % 1 != 0)).any():
        raise ValueError(f'{path}: invalid ranks')
    df['rank'] = df['rank'].astype(int)
    if df.duplicated(['question_id', 'rank']).any():
        raise ValueError(f'{path}: duplicate question_id/rank; check strategy or experiment mixtures')
    df['relevance_score'] = pd.to_numeric(df['relevance_score'], errors='coerce')
    df['valid_score'] = df['relevance_score'].isin([0, 1, 2])
    return df.sort_values(['question_id', 'rank'])


def validate_question_text(datasets):
    """Detect reused question IDs when question text is available."""
    texts = {}
    for model, df in datasets.items():
        if 'question' not in df:
            print(f'WARNING: {model}: no question column; matching by ID only.')
            continue
        for qid, group in df.groupby('question_id'):
            values = set(group['question'].dropna().astype(str).map(lambda s: ' '.join(s.split())))
            values.discard('')
            if len(values) > 1:
                raise ValueError(f'{model}: inconsistent question text for {qid}')
            if values:
                value = next(iter(values))
                if qid in texts and texts[qid] != value:
                    raise ValueError(f'{model}: question text differs for {qid}')
                texts[qid] = value


def get_comparable_questions(datasets, k):
    valid = []
    expected = set(range(1, k + 1))
    for model, df in datasets.items():
        ids = {qid for qid, g in df[df['rank'] <= k].groupby('question_id')
               if set(g['rank']) == expected and g['valid_score'].all()}
        valid.append(ids)
        print(f'{model} | @{k}: {len(ids)} valid questions')
    common = set.intersection(*valid)
    if not common:
        raise ValueError(f'No common valid questions at k={k}')
    print(f'Common questions @{k}: {len(common)}')
    return common


def calculate_model_metrics(df, comparable_questions):
    summary = {'n_questions_total': df['question_id'].nunique(),
               'n_chunks': len(df), 'n_invalid_scores': int((~df['valid_score']).sum()),
               'n_invalid_scores_top10': int((~df.loc[df['rank'] <= 10, 'valid_score']).sum())}
    rows = []
    for k in K_VALUES:
        selected = df[df['question_id'].isin(comparable_questions[k]) & (df['rank'] <= k)]
        per_k = []
        for qid, group in selected.groupby('question_id'):
            scores = group.sort_values('rank')['relevance_score'].astype(int).tolist()
            per_k.append({'question_id': qid, 'k': k, 'nDCG': ndcg_at_k(scores, k),
                          'Hit': hit_at_k(scores, k), 'MRR': reciprocal_rank_at_k(scores, k)})
        per_k = pd.DataFrame(per_k)
        summary.update({f'Mean_nDCG@{k}': per_k['nDCG'].mean(),
                        f'HitRate@{k}': per_k['Hit'].mean(), f'MRR@{k}': per_k['MRR'].mean(),
                        f'n_questions@{k}': len(per_k)})
        rows.append(per_k)
    top10 = df[df['question_id'].isin(comparable_questions[10]) & (df['rank'] <= 10)]
    for score in (0, 1, 2):
        summary[f'%score{score}@10'] = 100 * top10['relevance_score'].eq(score).mean()
    return summary, pd.concat(rows, ignore_index=True)


def save_plot(fig, output_dir, filename):
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=300, bbox_inches='tight')
    plt.close(fig)


def legend_below(ax):
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)


def plot_metrics(summary, output_dir):
    x = np.arange(len(K_VALUES))
    width = 0.8 / len(summary)
    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(12, 6))
        for i, (_, row) in enumerate(summary.iterrows()):
            bars = ax.bar(x + (i - (len(summary) - 1) / 2) * width,
                          [row[f'{metric}@{k}'] for k in K_VALUES], width,
                          label=row['model'], color=COLORS[row['model']])
            ax.bar_label(bars, fmt='%.3f', fontsize=7, padding=2, rotation=90)
        ax.set(xticks=x, xticklabels=[f'@{k}' for k in K_VALUES], xlabel='Top-k',
               ylabel=LABELS[metric], ylim=(0, 1.14), title=f'Reranking comparison — {LABELS[metric]}')
        ax.grid(axis='y', alpha=.25, linestyle='--')
        ax.set_axisbelow(True)
        legend_below(ax)
        save_plot(fig, output_dir, f'comparison_{metric}.png')


def plot_metric_curves(summary, output_dir):
    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(9, 5))
        for _, row in summary.iterrows():
            model = row['model']
            ax.plot(K_VALUES, [row[f'{metric}@{k}'] for k in K_VALUES], marker='o',
                    label=model, color=COLORS[model], linestyle='--' if model == BASELINE else '-')
        ax.set(xticks=K_VALUES, xlabel='Top-k', ylabel=LABELS[metric], ylim=(0, 1.05),
               title=f'{LABELS[metric]} across retrieval depths')
        ax.grid(alpha=.25)
        legend_below(ax)
        save_plot(fig, output_dir, f'curve_{metric}.png')


def plot_heatmap(summary, output_dir):
    columns = [f'{m}@{k}' for m in METRICS for k in K_VALUES]
    matrix = summary.set_index('model')[columns]
    fig, ax = plt.subplots(figsize=(15, 5))
    image = ax.imshow(matrix.to_numpy(), cmap='viridis', aspect='auto', vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(columns)), columns, rotation=45, ha='right')
    ax.set_yticks(np.arange(len(matrix)), matrix.index)
    for i, row in enumerate(matrix.to_numpy()):
        for j, value in enumerate(row):
            ax.text(j, i, f'{value:.3f}', ha='center', va='center',
                    color='white' if value < .5 else 'black', fontsize=9)
    for pos in (3.5, 7.5):
        ax.axvline(pos, color='white', linewidth=2)
    fig.colorbar(image, ax=ax, label='Metric value')
    ax.set_title('Reranking models — Evaluation metrics')
    save_plot(fig, output_dir, 'comparison_heatmap.png')


def plot_score_distribution(summary, output_dir):
    fig, ax = plt.subplots(figsize=(11, 5))
    bottom = np.zeros(len(summary))
    for score, color, label in [(0, '#CC6677', '0 — Irrelevant'),
                                (1, '#DDCC77', '1 — Partially relevant'),
                                (2, '#228833', '2 — Sufficient')]:
        values = summary[f'%score{score}@10'].to_numpy()
        bars = ax.bar(summary['model'], values, bottom=bottom, color=color, label=label)
        ax.bar_label(bars, labels=[f'{v:.1f}%' if v >= 3 else '' for v in values],
                     label_type='center', fontsize=9)
        bottom += values
    ax.set(ylabel='Percentage of chunks (%)', ylim=(0, 100), title='Relevance score distribution — Top 10')
    legend_below(ax)
    save_plot(fig, output_dir, 'score_distribution_top10.png')


def plot_top5_summary(summary, output_dir):
    ordered = summary.sort_values('Mean_nDCG@5', ascending=False)
    y = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, metric in enumerate(METRICS):
        bars = ax.barh(y + (i - 1) * .24, ordered[f'{metric}@5'], height=.24, label=LABELS[metric])
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9)
    ax.set(yticks=y, yticklabels=ordered['model'], xlim=(0, 1.12), xlabel='Metric value',
           title='Reranking model comparison — Top 5')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.25)
    legend_below(ax)
    save_plot(fig, output_dir, 'comparison_top5.png')


def build_improvements(summary):
    baseline = summary.set_index('model').loc[BASELINE]
    ranking = summary.copy()
    rows = []
    for metric in METRICS:
        for k in K_VALUES:
            col = f'{metric}@{k}'
            base = float(baseline[col])
            ranking[f'Delta_{col}'] = ranking[col] - base
            ranking[f'Improvement_pct_{col}'] = 100 * ranking[f'Delta_{col}'] / base if base else np.nan
            for _, row in ranking[ranking['model'] != BASELINE].iterrows():
                rows.append({'model': row['model'], 'metric': metric, 'k': k, 'baseline': base,
                             'reranking': row[col], 'absolute_improvement': row[f'Delta_{col}'],
                             'relative_improvement_pct': row[f'Improvement_pct_{col}']})
    return ranking.sort_values('Mean_nDCG@5', ascending=False), pd.DataFrame(rows)


def plot_baseline_improvement(improvements, output_dir):
    models = [m for m in FILES if m != BASELINE]
    x = np.arange(len(K_VALUES))
    width = .8 / len(models)
    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(11, 6))
        for i, model in enumerate(models):
            vals = improvements[(improvements['model'] == model) & (improvements['metric'] == metric)]
            vals = vals.set_index('k').loc[list(K_VALUES), 'absolute_improvement']
            bars = ax.bar(x + (i - (len(models) - 1) / 2) * width, vals, width,
                          label=model, color=COLORS[model])
            ax.bar_label(bars, fmt='%+.3f', fontsize=8, padding=3, rotation=90)
        ax.axhline(0, color='black', linestyle='--', linewidth=1)
        ax.set(xticks=x, xticklabels=[f'@{k}' for k in K_VALUES], xlabel='Top-k',
               ylabel='Absolute difference', title=f'{LABELS[metric]} improvement over Dense baseline')
        ax.margins(y=.25)
        ax.grid(axis='y', alpha=.25)
        legend_below(ax)
        save_plot(fig, output_dir, f'baseline_improvement_{metric}.png')


def plot_relative_improvement_top5(ranking, output_dir):
    rerankers = ranking[ranking['model'] != BASELINE]
    y = np.arange(len(rerankers))
    fig, ax = plt.subplots(figsize=(10, 6))
    plotted = False
    for i, metric in enumerate(METRICS):
        values = rerankers[f'Improvement_pct_{metric}@5']
        if values.isna().all():
            print(f'WARNING: relative improvement undefined for {metric}@5 (baseline=0).')
            continue
        bars = ax.barh(y + (i - 1) * .24, values, height=.24, label=LABELS[metric])
        ax.bar_label(bars, fmt='%+.1f%%', padding=3, fontsize=9)
        plotted = True
    ax.axvline(0, color='black', linestyle='--')
    ax.set(yticks=y, yticklabels=rerankers['model'], xlabel='Relative improvement over baseline (%)',
           title='Reranking improvement over Dense retrieval — Top 5')
    ax.invert_yaxis()
    ax.margins(x=.25)
    ax.grid(axis='x', alpha=.25)
    if plotted:
        legend_below(ax)
    else:
        ax.text(.5, .5, 'Undefined: all baseline metrics are zero', transform=ax.transAxes, ha='center')
    save_plot(fig, output_dir, 'relative_improvement_top5.png')


def main():
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    datasets = {}
    for model, filename in FILES.items():
        df = load_judge_file(input_dir / filename)
        datasets[model] = df
        print(f'{model}: {df.question_id.nunique()} questions, {len(df)} rows, '
              f'{(~df.valid_score).sum()} invalid scores')
    validate_question_text(datasets)
    common = {k: get_comparable_questions(datasets, k) for k in K_VALUES}
    if args.common_top10:
        common = {k: common[10].copy() for k in K_VALUES}
    pd.DataFrame([{'k': k, 'question_id': qid} for k, ids in common.items() for qid in sorted(ids)]).to_csv(
        output_dir / 'comparable_questions.csv', index=False)
    summaries, per_question = [], []
    for model, df in datasets.items():
        metrics, questions = calculate_model_metrics(df, common)
        summaries.append({'model': model, **metrics})
        questions.insert(0, 'model', model)
        per_question.append(questions)
    summary = pd.DataFrame(summaries)
    ranking, improvements = build_improvements(summary)
    for name, df in [('reranking_metrics', summary), ('reranking_per_question', pd.concat(per_question, ignore_index=True)),
                     ('reranking_ranking', ranking), ('baseline_improvements', improvements)]:
        df.to_csv(output_dir / f'{name}.csv', index=False, float_format='%.6f')
    plot_metrics(summary, output_dir)
    plot_metric_curves(summary, output_dir)
    plot_heatmap(summary, output_dir)
    plot_score_distribution(summary, output_dir)
    plot_top5_summary(summary, output_dir)
    plot_baseline_improvement(improvements, output_dir)
    plot_relative_improvement_top5(ranking, output_dir)
    print('\nRANKING (Mean nDCG@5)')
    print(ranking[['model', 'Mean_nDCG@5', 'HitRate@5', 'MRR@5', 'Delta_Mean_nDCG@5',
                   'Improvement_pct_Mean_nDCG@5', 'Improvement_pct_HitRate@5', 'Improvement_pct_MRR@5']].to_string(
                       index=False, float_format=lambda x: f'{x:.4f}'))
    best = ranking[ranking['model'] != BASELINE].iloc[0]
    print(f'\nBest reranker: {best["model"]}')
    print(f'Best method including baseline: {ranking.iloc[0]["model"]}')
    print(f'Absolute nDCG@5 difference: {best["Delta_Mean_nDCG@5"]:+.4f}')
    print(f'Relative nDCG@5 difference: {best["Improvement_pct_Mean_nDCG@5"]:+.2f}%')
    print(f'Output: {output_dir}')


if __name__ == '__main__':
    main()
