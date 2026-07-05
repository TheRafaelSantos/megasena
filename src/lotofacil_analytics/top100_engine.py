from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from math import ceil
from pathlib import Path
from statistics import median
from typing import Dict, List, Mapping, Sequence, Tuple, TypeVar

import pandas as pd

from .context_features import build_target_context
from .exhaustive_optimizer import (
    EXHAUSTIVE_SOURCE_MODEL,
    TOTAL_COMBINATIONS,
    build_exhaustive_candidates,
    format_exhaustive_weights,
    resolve_exhaustive_weights,
)
from .mandel_strategy import greedy_reduced_closure
from .normalize import DEZENAS
from .selection_guard import enrich_candidates_with_decision_guard
from .storage import sanitize_dataframe_for_tabular_output
from .supervised_calibration import _apply_weights, _score_candidate_table
from .top50_refinement import apply_top50_refinement
from .top100_learning import apply_top100_learning


NUMBERS = tuple(range(1, 26))
GRID_ROWS = tuple(range(5))
GRID_COLS = tuple(range(5))
BORDER = {1, 2, 3, 4, 5, 6, 10, 11, 15, 16, 20, 21, 22, 23, 24, 25}
CENTER_3X3 = {7, 8, 9, 12, 13, 14, 17, 18, 19}
DIAGONAL_1 = {1, 7, 13, 19, 25}
DIAGONAL_2 = {5, 9, 13, 17, 21}
TOP100_SOURCE_MODEL = "top100_ranker_v1_hard_negatives_advanced_studies"
_ADVANCED_MODEL_CACHE: Dict[Tuple[int, int, str], "AdvancedStudyModel"] = {}
_TRANSITION_PROFILE_CACHE: Dict[Tuple[int, int, str], Dict[str, object]] = {}
T = TypeVar("T")


@dataclass(frozen=True)
class Top100Summary:
    concurso_alvo: int
    generated_at: str
    top_count: int
    top_pool: int
    selected_rows: int
    data_proximo_concurso: str
    prediction_csv_path: str
    report_path: str
    excel_path: str
    metodo: str = TOP100_SOURCE_MODEL

    def to_console(self) -> str:
        return "\n".join(
            [
                "",
                "Resumo Lotofacil Analytics - Motor Top 100 / Top 50",
                f"Concurso-alvo: {self.concurso_alvo}",
                f"Gerado em: {self.generated_at}",
                f"Data do proximo concurso: {self.data_proximo_concurso}",
                f"Jogos selecionados: {self.selected_rows}",
                f"Top solicitado: {self.top_count}",
                f"Pool analisado: {self.top_pool}",
                f"Metodo: {self.metodo}",
                f"CSV: {self.prediction_csv_path}",
                f"Relatorio: {self.report_path}",
                f"Excel: {self.excel_path}",
                "Aviso: ranking estatistico; nao existe garantia de acerto em sorteios aleatorios.",
            ]
        )


@dataclass(frozen=True)
class Top100BacktestSummary:
    concursos_avaliados: int
    top_count: int
    top_pool: int
    hit_top10: int
    hit_top50: int
    hit_top100: int
    taxa_top10: float
    taxa_top50: float
    taxa_top100: float
    rank_diagnostico_medio: float
    results_csv_path: str
    summary_csv_path: str
    excel_path: str

    def to_console(self) -> str:
        return "\n".join(
            [
                "",
                "Resumo Lotofacil Analytics - Backtest Top 100 / Top 50",
                f"Concursos avaliados: {self.concursos_avaliados}",
                f"Top solicitado: {self.top_count}",
                f"Pool por concurso: {self.top_pool}",
                f"Hits Top 10: {self.hit_top10} ({self.taxa_top10:.2f}%)",
                f"Hits Top 50: {self.hit_top50} ({self.taxa_top50:.2f}%)",
                f"Hits Top 100: {self.hit_top100} ({self.taxa_top100:.2f}%)",
                f"Rank diagnostico medio: {self.rank_diagnostico_medio:.2f}",
                f"CSV resultados: {self.results_csv_path}",
                f"CSV resumo: {self.summary_csv_path}",
                f"Excel: {self.excel_path}",
            ]
        )


@dataclass
class AdvancedStudyModel:
    draws: List[Tuple[int, ...]]
    pair_freq: Counter[Tuple[int, int]]
    trio_freq: Counter[Tuple[int, int, int]]
    quartet_freq: Counter[Tuple[int, int, int, int]]
    pair_last_seen: Dict[Tuple[int, int], int]
    trio_last_seen: Dict[Tuple[int, int, int], int]
    quartet_last_seen: Dict[Tuple[int, int, int, int], int]
    omit_number_freq: Counter[int]
    omit_pair_freq: Counter[Tuple[int, int]]
    number_regime_scores: Dict[int, float]
    graph_centrality: Dict[int, float]
    medians: Dict[str, object]
    expected: Dict[str, float]
    n_draws: int


def _nums_from_row(row: pd.Series) -> Tuple[int, ...]:
    return tuple(sorted(int(row[col]) for col in DEZENAS))


def _parse_nums(text: str) -> Tuple[int, ...]:
    nums = tuple(sorted(int(part) for part in str(text).split()))
    if len(nums) != 15 or len(set(nums)) != 15 or any(n < 1 or n > 25 for n in nums):
        raise ValueError(f"Candidato invalido: {text}")
    return nums


def _format_nums(nums: Sequence[int]) -> str:
    return " ".join(f"{int(n):02d}" for n in sorted(nums))


def _expanded_top_pool(top_count: int, requested_top_pool: int) -> int:
    return int(requested_top_pool)


def _score_closeness(value: float, target: float, scale: float) -> float:
    scale = max(0.000001, float(scale))
    penalty = abs(float(value) - float(target)) / scale * 18.0
    return round(max(0.0, min(100.0, 100.0 - penalty)), 6)


def _avg(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _grid_counts(nums: Sequence[int]) -> Tuple[List[int], List[int]]:
    rows = [0, 0, 0, 0, 0]
    cols = [0, 0, 0, 0, 0]
    for n in nums:
        value = int(n) - 1
        rows[value // 5] += 1
        cols[value % 5] += 1
    return rows, cols


def _mod_counts(nums: Sequence[int], modulo: int) -> List[int]:
    counts = [0 for _ in range(int(modulo))]
    for n in nums:
        counts[int(n) % int(modulo)] += 1
    return counts


def _distribution_score(values: Sequence[int], targets: Sequence[float], *, scale: float = 1.4) -> float:
    penalty = sum(abs(float(v) - float(t)) for v, t in zip(values, targets))
    return round(max(0.0, min(100.0, 100.0 - penalty * float(scale) * 8.0)), 6)


def _build_counter_and_last_seen(draws: Sequence[Sequence[int]], size: int) -> Tuple[Counter[Tuple[int, ...]], Dict[Tuple[int, ...], int]]:
    counter: Counter[Tuple[int, ...]] = Counter()
    last_seen: Dict[Tuple[int, ...], int] = {}
    for idx, draw in enumerate(draws, start=1):
        for combo in combinations(tuple(sorted(draw)), int(size)):
            counter[combo] += 1
            last_seen[combo] = idx
    return counter, last_seen


def _build_advanced_model(concursos: pd.DataFrame) -> AdvancedStudyModel:
    df = concursos.copy().sort_values("concurso").reset_index(drop=True)
    draws = [_nums_from_row(row) for _, row in df.iterrows()]
    n_draws = len(draws)
    pair_freq, pair_last = _build_counter_and_last_seen(draws, 2)
    trio_freq, trio_last = _build_counter_and_last_seen(draws, 3)
    quartet_freq, quartet_last = _build_counter_and_last_seen(draws, 4)
    omit_number_freq: Counter[int] = Counter()
    omit_pair_freq: Counter[Tuple[int, int]] = Counter()

    row_profiles: List[List[int]] = []
    col_profiles: List[List[int]] = []
    mod3_profiles: List[List[int]] = []
    mod4_profiles: List[List[int]] = []
    mod5_profiles: List[List[int]] = []
    border_counts: List[int] = []
    center_counts: List[int] = []
    diag_counts: List[int] = []

    for draw in draws:
        selected = set(draw)
        omitted = tuple(n for n in NUMBERS if n not in selected)
        omit_number_freq.update(omitted)
        omit_pair_freq.update(tuple(pair) for pair in combinations(omitted, 2))
        rows, cols = _grid_counts(draw)
        row_profiles.append(rows)
        col_profiles.append(cols)
        mod3_profiles.append(_mod_counts(draw, 3))
        mod4_profiles.append(_mod_counts(draw, 4))
        mod5_profiles.append(_mod_counts(draw, 5))
        border_counts.append(len(selected & BORDER))
        center_counts.append(len(selected & CENTER_3X3))
        diag_counts.append(max(len(selected & DIAGONAL_1), len(selected & DIAGONAL_2)))

    def median_profile(profiles: Sequence[Sequence[int]], length: int) -> List[float]:
        if not profiles:
            return [15.0 / length for _ in range(length)]
        return [float(median([profile[idx] for profile in profiles])) for idx in range(length)]

    expected_pair = n_draws * 105.0 / 300.0
    expected_trio = n_draws * 455.0 / 2300.0
    expected_quartet = n_draws * 1365.0 / 12650.0
    expected_omit_pair = n_draws * 45.0 / 300.0
    graph_centrality = {
        n: float(sum(pair_freq.get(tuple(sorted((n, other))), 0) for other in NUMBERS if other != n))
        for n in NUMBERS
    }

    number_regime_scores: Dict[int, float] = {}
    for n in NUMBERS:
        weighted = 0.0
        total_weight = 0.0
        for window, weight in [(30, 0.32), (100, 0.28), (500, 0.22), (n_draws, 0.18)]:
            if n_draws <= 0:
                continue
            recent_draws = draws[-min(int(window), n_draws) :]
            sample = len(recent_draws)
            count = sum(1 for draw in recent_draws if n in set(draw))
            expected_count = sample * 15.0 / 25.0
            score = _score_closeness(count, expected_count, max(1.0, expected_count * 0.20))
            weighted += score * weight
            total_weight += weight
        number_regime_scores[n] = round(weighted / total_weight, 6) if total_weight else 50.0

    medians: Dict[str, object] = {
        "rows": median_profile(row_profiles, 5),
        "cols": median_profile(col_profiles, 5),
        "mod3": median_profile(mod3_profiles, 3),
        "mod4": median_profile(mod4_profiles, 4),
        "mod5": median_profile(mod5_profiles, 5),
        "border": float(median(border_counts)) if border_counts else 9.0,
        "center": float(median(center_counts)) if center_counts else 6.0,
        "diag": float(median(diag_counts)) if diag_counts else 3.0,
    }
    expected = {
        "pair_freq": expected_pair,
        "trio_freq": expected_trio,
        "quartet_freq": expected_quartet,
        "omit_number_freq": n_draws * 10.0 / 25.0,
        "omit_pair_freq": expected_omit_pair,
        "pair_delay": max(1.0, n_draws / max(1.0, expected_pair)),
        "trio_delay": max(1.0, n_draws / max(1.0, expected_trio)),
        "quartet_delay": max(1.0, n_draws / max(1.0, expected_quartet)),
        "graph_centrality": _avg(list(graph_centrality.values())),
    }
    return AdvancedStudyModel(
        draws=draws,
        pair_freq=pair_freq,
        trio_freq=trio_freq,
        quartet_freq=quartet_freq,
        pair_last_seen=pair_last,
        trio_last_seen=trio_last,
        quartet_last_seen=quartet_last,
        omit_number_freq=omit_number_freq,
        omit_pair_freq=omit_pair_freq,
        number_regime_scores=number_regime_scores,
        graph_centrality=graph_centrality,
        medians=medians,
        expected=expected,
        n_draws=n_draws,
    )


def _advanced_model_cache_key(concursos: pd.DataFrame) -> Tuple[int, int, str]:
    if concursos.empty:
        return (0, 0, "")
    df = concursos.copy().sort_values("concurso").reset_index(drop=True)
    last = df.iloc[-1]
    return (int(len(df)), int(last.get("concurso", 0) or 0), str(last.get("data_sorteio", "")))


def _get_advanced_model(concursos: pd.DataFrame) -> AdvancedStudyModel:
    key = _advanced_model_cache_key(concursos)
    cached = _ADVANCED_MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    model = _build_advanced_model(concursos)
    _ADVANCED_MODEL_CACHE[key] = model
    if len(_ADVANCED_MODEL_CACHE) > 4:
        oldest_key = next(iter(_ADVANCED_MODEL_CACHE))
        if oldest_key != key:
            _ADVANCED_MODEL_CACHE.pop(oldest_key, None)
    return model


def _family_combo_score(
    nums: Sequence[int],
    *,
    size: int,
    freq: Counter[Tuple[int, ...]],
    last_seen: Mapping[Tuple[int, ...], int],
    n_draws: int,
    expected_freq: float,
    expected_delay: float,
) -> float:
    values = []
    delays = []
    for combo in combinations(tuple(sorted(nums)), int(size)):
        values.append(float(freq.get(combo, 0)))
        delays.append(float(n_draws + 1 - int(last_seen.get(combo, 0))))
    avg_freq = _avg(values)
    avg_delay = _avg(delays)
    freq_score = _score_closeness(avg_freq, expected_freq, max(1.0, expected_freq * 0.20))
    delay_score = _score_closeness(avg_delay, expected_delay, max(1.0, expected_delay * 0.55))
    return round((freq_score * 0.62) + (delay_score * 0.38), 6)


def _score_advanced_studies(nums: Sequence[int], row: Mapping[str, object], model: AdvancedStudyModel) -> Dict[str, object]:
    selected = tuple(sorted(int(n) for n in nums))
    selected_set = set(selected)
    omitted = tuple(n for n in NUMBERS if n not in selected_set)

    pair_score = _family_combo_score(
        selected,
        size=2,
        freq=model.pair_freq,
        last_seen=model.pair_last_seen,
        n_draws=model.n_draws,
        expected_freq=model.expected["pair_freq"],
        expected_delay=model.expected["pair_delay"],
    )
    trio_score = _family_combo_score(
        selected,
        size=3,
        freq=model.trio_freq,
        last_seen=model.trio_last_seen,
        n_draws=model.n_draws,
        expected_freq=model.expected["trio_freq"],
        expected_delay=model.expected["trio_delay"],
    )
    quartet_score = _family_combo_score(
        selected,
        size=4,
        freq=model.quartet_freq,
        last_seen=model.quartet_last_seen,
        n_draws=model.n_draws,
        expected_freq=model.expected["quartet_freq"],
        expected_delay=model.expected["quartet_delay"],
    )
    score_combinatorio_avancado = round((pair_score * 0.42) + (trio_score * 0.36) + (quartet_score * 0.22), 6)

    pair_values = [float(model.pair_freq.get(tuple(pair), 0)) for pair in combinations(selected, 2)]
    avg_pair_density = _avg(pair_values)
    selected_centrality = _avg([model.graph_centrality.get(n, 0.0) for n in selected])
    graph_density_score = _score_closeness(avg_pair_density, model.expected["pair_freq"], max(1.0, model.expected["pair_freq"] * 0.22))
    graph_centrality_score = _score_closeness(selected_centrality, model.expected["graph_centrality"], max(1.0, model.expected["graph_centrality"] * 0.12))
    score_grafo_dezenas = round((graph_density_score * 0.58) + (graph_centrality_score * 0.42), 6)

    omitted_number_avg = _avg([float(model.omit_number_freq.get(n, 0)) for n in omitted])
    omitted_pair_avg = _avg([float(model.omit_pair_freq.get(tuple(pair), 0)) for pair in combinations(omitted, 2)])
    complement_number_score = _score_closeness(omitted_number_avg, model.expected["omit_number_freq"], max(1.0, model.expected["omit_number_freq"] * 0.18))
    complement_pair_score = _score_closeness(omitted_pair_avg, model.expected["omit_pair_freq"], max(1.0, model.expected["omit_pair_freq"] * 0.24))
    score_complemento_ausentes = round((complement_number_score * 0.45) + (complement_pair_score * 0.55), 6)

    rows, cols = _grid_counts(selected)
    border_count = len(selected_set & BORDER)
    center_count = len(selected_set & CENTER_3X3)
    diag_count = max(len(selected_set & DIAGONAL_1), len(selected_set & DIAGONAL_2))
    score_rows = _distribution_score(rows, model.medians["rows"], scale=1.0)
    score_cols = _distribution_score(cols, model.medians["cols"], scale=1.0)
    score_border = _score_closeness(border_count, float(model.medians["border"]), 1.8)
    score_center = _score_closeness(center_count, float(model.medians["center"]), 1.8)
    score_diag = _score_closeness(diag_count, float(model.medians["diag"]), 1.4)
    score_geometria_volante = round((score_rows * 0.27) + (score_cols * 0.27) + (score_border * 0.18) + (score_center * 0.18) + (score_diag * 0.10), 6)

    score_mod3 = _distribution_score(_mod_counts(selected, 3), model.medians["mod3"], scale=0.9)
    score_mod4 = _distribution_score(_mod_counts(selected, 4), model.medians["mod4"], scale=0.9)
    score_mod5 = _distribution_score(_mod_counts(selected, 5), model.medians["mod5"], scale=0.9)
    finais = [0 for _ in range(10)]
    for n in selected:
        finais[n % 10] += 1
    score_finais = _score_closeness(max(finais), 2.0, 1.6)
    score_residuos_modulares = round((score_mod3 * 0.26) + (score_mod4 * 0.26) + (score_mod5 * 0.26) + (score_finais * 0.22), 6)

    score_regimes_historicos = round(_avg([model.number_regime_scores.get(n, 50.0) for n in selected]), 6)

    score_final = _safe_float(row, "score_final", 50.0)
    score_estatistico = _safe_float(row, "score_estatistico", score_final)
    score_transicao = _safe_float(row, "score_transicao", score_final)
    score_contextual = _safe_float(row, "score_contextual", _safe_float(row, "score_localidade_numerologia", 50.0))
    score_climatico = _safe_float(row, "score_climatico", 50.0)
    max_run = _safe_float(row, "maior_sequencia", 0.0)
    exact_seen = int(_safe_float(row, "ja_saiu_exatamente_no_historico", 0.0))
    false_positive_penalty = 0.0
    false_positive_penalty += 10.0 if exact_seen else 0.0
    false_positive_penalty += 11.0 if score_estatistico >= 98.0 and score_transicao < 72.0 else 0.0
    false_positive_penalty += 9.0 if score_contextual < 43.0 and score_climatico < 43.0 else 0.0
    false_positive_penalty += 8.0 if max_run >= 8.0 else 0.0
    false_positive_penalty += max(0.0, score_final - 92.0) * 0.35 if score_transicao < 70.0 else 0.0
    score_detector_falso_positivo = round(max(0.0, min(100.0, 100.0 - false_positive_penalty)), 6)

    score_hard_negative = round(
        (score_final * 0.44)
        + (score_combinatorio_avancado * 0.12)
        + (score_grafo_dezenas * 0.09)
        + (score_complemento_ausentes * 0.09)
        + (score_geometria_volante * 0.07)
        + (score_residuos_modulares * 0.06)
        + (score_regimes_historicos * 0.06)
        + (score_detector_falso_positivo * 0.07),
        6,
    )
    score_learning_to_rank = round(
        (score_hard_negative * 0.54)
        + (_safe_float(row, "score_decisao_protegida", score_final) * 0.18)
        + (score_transicao * 0.10)
        + (score_complemento_ausentes * 0.06)
        + (score_grafo_dezenas * 0.06)
        + (score_detector_falso_positivo * 0.06),
        6,
    )
    return {
        "score_combinatorio_avancado": score_combinatorio_avancado,
        "score_pares_atraso_freq": pair_score,
        "score_trios_atraso_freq": trio_score,
        "score_quartetos_atraso_freq": quartet_score,
        "score_grafo_dezenas": score_grafo_dezenas,
        "score_complemento_ausentes": score_complemento_ausentes,
        "score_geometria_volante": score_geometria_volante,
        "score_residuos_modulares": score_residuos_modulares,
        "score_regimes_historicos": score_regimes_historicos,
        "score_detector_falso_positivo": score_detector_falso_positivo,
        "score_hard_negative": score_hard_negative,
        "score_learning_to_rank": score_learning_to_rank,
        "linhas_top100": " ".join(str(v) for v in rows),
        "colunas_top100": " ".join(str(v) for v in cols),
        "borda_qtd": int(border_count),
        "centro_3x3_qtd": int(center_count),
        "diagonal_qtd": int(diag_count),
        "mod3": " ".join(str(v) for v in _mod_counts(selected, 3)),
        "mod4": " ".join(str(v) for v in _mod_counts(selected, 4)),
        "mod5": " ".join(str(v) for v in _mod_counts(selected, 5)),
    }


def _safe_float(row: Mapping[str, object], column: str, default: float = 0.0) -> float:
    try:
        value = row.get(column, default)  # type: ignore[attr-defined]
    except AttributeError:
        value = default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return float(default) if pd.isna(out) else out


def _recent_low_frequency_numbers(concursos: pd.DataFrame, *, window: int = 30) -> List[int]:
    if concursos.empty:
        return list(NUMBERS)
    df = concursos.copy().sort_values("concurso").tail(int(window))
    counts: Counter[int] = Counter()
    for _, row in df.iterrows():
        counts.update(_nums_from_row(row))
    return [n for n, _count in sorted(((n, counts.get(n, 0)) for n in NUMBERS), key=lambda item: (item[1], item[0]))]


def _balanced_random_combo(rng: random.Random, *, forced: Sequence[int] = (), excluded: Sequence[int] = ()) -> Tuple[int, ...]:
    forced_set = {int(n) for n in forced}
    excluded_set = {int(n) for n in excluded} - forced_set
    available = [n for n in NUMBERS if n not in forced_set and n not in excluded_set]
    if len(forced_set) > 15 or len(available) < 15 - len(forced_set):
        available = [n for n in NUMBERS if n not in forced_set]
    for _attempt in range(250):
        nums = sorted(forced_set | set(rng.sample(available, 15 - len(forced_set))))
        even_count = sum(1 for n in nums if n % 2 == 0)
        total = sum(nums)
        rows, cols = _grid_counts(nums)
        if 5 <= even_count <= 9 and 165 <= total <= 225 and max(rows) <= 4 and max(cols) <= 4:
            return tuple(nums)
    return tuple(sorted(forced_set | set(rng.sample(available, 15 - len(forced_set)))))


def _build_coverage_hedge_candidates(
    concursos: pd.DataFrame,
    existing_nums: Sequence[str],
    *,
    top_count: int,
    target_rows: int | None = None,
) -> pd.DataFrame:
    if int(top_count) < 50:
        return pd.DataFrame()
    existing = {str(value) for value in existing_nums}
    low_recent = _recent_low_frequency_numbers(concursos, window=30)
    last_concurso = int(concursos["concurso"].max()) if not concursos.empty else 0
    rng = random.Random(730000 + last_concurso)
    target_rows = int(target_rows) if target_rows is not None else max(1200, int(top_count) * 30)
    rows: List[Dict[str, object]] = []
    seen = set(existing)
    attempts = 0
    while len(rows) < target_rows and attempts < target_rows * 40:
        attempts += 1
        scenario = attempts % 6
        forced: List[int] = []
        excluded: List[int] = []
        score_bonus = 0.0
        label = "coverage_balanceado"
        if scenario == 0:
            excluded = [1]
            score_bonus = 2.6
            label = "coverage_sem_01"
        elif scenario == 1:
            excluded = [1, 22, 24, 25]
            forced = rng.sample(low_recent[:10], 3)
            score_bonus = 2.2
            label = "coverage_contrarian"
        elif scenario == 2:
            forced = rng.sample(low_recent[:12], 5)
            score_bonus = 2.0
            label = "coverage_baixa_freq_recente"
        elif scenario == 3:
            excluded = rng.sample([1, 21, 22, 24, 25], 2)
            forced = rng.sample(low_recent[:14], 4)
            score_bonus = 1.8
            label = "coverage_anti_saturacao"
        elif scenario == 4:
            excluded = [1]
            forced = rng.sample([n for n in low_recent[:16] if n != 1], 4)
            score_bonus = 2.4
            label = "coverage_sem_01_baixa_freq"
        combo = _balanced_random_combo(rng, forced=forced, excluded=excluded)
        nums_text = _format_nums(combo)
        if nums_text in seen:
            continue
        seen.add(nums_text)
        score_final = round(70.0 + score_bonus + rng.random() * 2.5, 6)
        rows.append(
            {
                "rank": 900000 + len(rows) + 1,
                "nums": nums_text,
                "score_final": score_final,
                "score_estatistico": score_final,
                "score_historico": 58.0 + score_bonus,
                "score_atraso": 62.0 + score_bonus,
                "score_combinatorio": 58.0,
                "score_localidade_numerologia": 50.0,
                "score_contextual": 50.0,
                "score_climatico": 50.0,
                "score_temporal_profundo": 54.0,
                "score_cenarios": 58.0,
                "score_contrarian": 74.0 + score_bonus,
                "score_transicao": 54.0,
                "score_decisao_protegida": score_final,
                "score_cobertura_risco_falso_negativo": 68.0 + score_bonus,
                "score_weights": "coverage_hedge",
                "source_model": label,
                "metodo": label,
                "concurso_base_final": last_concurso,
            }
        )
    return pd.DataFrame(rows)


def _candidate_number_strength(candidates: pd.DataFrame) -> Dict[int, float]:
    if candidates.empty or "nums" not in candidates.columns:
        return {n: 0.0 for n in NUMBERS}
    strength = {n: 0.0 for n in NUMBERS}
    counts = {n: 0 for n in NUMBERS}
    ranked = candidates.head(min(len(candidates), 3000)).copy().reset_index(drop=True)
    for idx, row in ranked.iterrows():
        try:
            nums = _parse_nums(str(row["nums"]))
        except ValueError:
            continue
        base = _safe_float(row, "score_final", _safe_float(row, "score_top100", 50.0))
        rank_weight = 1.0 / (1.0 + (float(idx) / 500.0))
        for n in nums:
            strength[int(n)] += base * rank_weight
            counts[int(n)] += 1
    return {n: round(strength[n] / max(1, counts[n]), 6) for n in NUMBERS}


def _ranked_universe_numbers(concursos: pd.DataFrame, candidates: pd.DataFrame) -> List[int]:
    strength = _candidate_number_strength(candidates)
    low_recent = _recent_low_frequency_numbers(concursos, window=30)
    low_recent_rank = {n: idx for idx, n in enumerate(low_recent)}
    last_draw = set(_nums_from_row(concursos.sort_values("concurso").iloc[-1])) if not concursos.empty else set()
    return sorted(
        NUMBERS,
        key=lambda n: (
            -strength.get(n, 0.0),
            0 if n in last_draw else 1,
            low_recent_rank.get(n, 999),
            n,
        ),
    )


def _closure_rows_for_universe(
    universe: Sequence[int],
    *,
    label: str,
    max_games: int,
    score_final: float,
    last_concurso: int,
    seen: set[str],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    try:
        games, coverage_pct, complete = greedy_reduced_closure(universe, guarantee_hits=14, max_games=max_games)
    except ValueError:
        return rows
    for game in games:
        nums_text = _format_nums(game)
        if nums_text in seen:
            continue
        seen.add(nums_text)
        rows.append(
            {
                "rank": 850000 + len(seen),
                "nums": nums_text,
                "score_final": float(score_final),
                "score_estatistico": float(score_final),
                "score_historico": 63.0,
                "score_atraso": 61.0,
                "score_combinatorio": 70.0,
                "score_localidade_numerologia": 50.0,
                "score_contextual": 52.0,
                "score_climatico": 50.0,
                "score_temporal_profundo": 58.0,
                "score_cenarios": 62.0,
                "score_contrarian": 60.0,
                "score_transicao": 64.0,
                "score_decisao_protegida": float(score_final),
                "score_cobertura_risco_falso_negativo": 72.0,
                "score_weights": f"{label}_coverage_pct={coverage_pct}_complete={int(complete)}",
                "source_model": label,
                "metodo": label,
                "concurso_base_final": last_concurso,
                "universo_fechamento_top100": _format_nums(universe),
                "cobertura_condicional_pct_top100": float(coverage_pct),
            }
        )
    return rows


def _build_closure_hedge_candidates(
    concursos: pd.DataFrame,
    candidates: pd.DataFrame,
    existing_nums: Sequence[str],
    *,
    top_count: int,
) -> pd.DataFrame:
    if int(top_count) < 50 or candidates.empty:
        return pd.DataFrame()
    last_concurso = int(concursos["concurso"].max()) if not concursos.empty else 0
    ranked_numbers = _ranked_universe_numbers(concursos, candidates)
    rank_order = {n: idx for idx, n in enumerate(ranked_numbers)}
    low_recent = _recent_low_frequency_numbers(concursos, window=30)
    last_draw = set(_nums_from_row(concursos.sort_values("concurso").iloc[-1])) if not concursos.empty else set()
    seen = {str(value) for value in existing_nums}
    universes: List[Tuple[str, List[int], int, float]] = []

    universes.append(("closure_universo_top20", sorted(ranked_numbers[:20]), 36, 77.0))
    universes.append(("closure_universo_top19", sorted(ranked_numbers[:19]), 28, 76.5))

    transition_universe = sorted(set(ranked_numbers[:12]) | last_draw | set(low_recent[:5]), key=lambda n: rank_order.get(n, 999))
    if len(transition_universe) >= 18:
        universes.append(("closure_transicao_20", sorted(transition_universe[:20]), 36, 76.8))

    contrarian_universe = sorted(set(ranked_numbers[:14]) | set(low_recent[:8]), key=lambda n: (0 if n in low_recent[:8] else 1, rank_order.get(n, 999)))
    if len(contrarian_universe) >= 18:
        universes.append(("closure_contrarian_20", sorted(contrarian_universe[:20]), 30, 75.8))

    no_one = [n for n in ranked_numbers if n != 1]
    if len(no_one) >= 19:
        universes.append(("closure_sem_01_19", sorted(no_one[:19]), 24, 75.5))

    rows: List[Dict[str, object]] = []
    for label, universe, max_games, score_final in universes:
        if len(universe) < 15:
            continue
        rows.extend(
            _closure_rows_for_universe(
                universe,
                label=label,
                max_games=max_games,
                score_final=score_final,
                last_concurso=last_concurso,
                seen=seen,
            )
        )
    return pd.DataFrame(rows)


def _spread_pick(items: Sequence[T], *, limit: int, top_quota: int, bottom_quota: int = 0) -> List[T]:
    if not items or int(limit) <= 0:
        return []
    picked: List[T] = []
    seen: set[str] = set()

    def add_item(item: T) -> None:
        key = repr(item)
        if key in seen or len(picked) >= int(limit):
            return
        picked.append(item)
        seen.add(key)

    for item in items[: max(0, int(top_quota))]:
        add_item(item)
    if bottom_quota > 0:
        for item in items[-int(bottom_quota) :]:
            add_item(item)
    if len(picked) < int(limit):
        span = len(items) - 1
        slots = max(1, int(limit) - len(picked))
        for step in range(1, slots * 3 + 1):
            pos = min(span, int(round(float(step) * float(span) / float(slots * 3 + 1))))
            add_item(items[pos])
            if len(picked) >= int(limit):
                break
    if len(picked) < int(limit):
        for item in items:
            add_item(item)
            if len(picked) >= int(limit):
                break
    return picked


def _build_regime_break_candidates(
    concursos: pd.DataFrame,
    existing_nums: Sequence[str],
    *,
    top_count: int,
    target_rows: int | None = None,
) -> pd.DataFrame:
    if int(top_count) < 50 or concursos.empty or len(concursos) < 2:
        return pd.DataFrame()
    df = concursos.copy().sort_values("concurso").reset_index(drop=True)
    last_concurso = int(df.iloc[-1]["concurso"])
    last_draw = tuple(_nums_from_row(df.iloc[-1]))
    last_set = set(last_draw)
    outside = tuple(n for n in NUMBERS if n not in last_set)
    if len(outside) < 6:
        return pd.DataFrame()

    profile = _build_transition_profile(df)
    add_scores = profile.get("add_scores", {}) if isinstance(profile.get("add_scores"), dict) else {}
    recent_add_scores = profile.get("recent_add_scores", {}) if isinstance(profile.get("recent_add_scores"), dict) else {}
    keep_scores = profile.get("keep_scores", {}) if isinstance(profile.get("keep_scores"), dict) else {}
    recent_keep_scores = profile.get("recent_keep_scores", {}) if isinstance(profile.get("recent_keep_scores"), dict) else {}
    remove_scores = profile.get("remove_scores", {}) if isinstance(profile.get("remove_scores"), dict) else {}

    def add_score(combo: Sequence[int]) -> float:
        return sum((float(add_scores.get(int(n), 0.0)) * 0.62) + (float(recent_add_scores.get(int(n), 0.0)) * 0.38) for n in combo)

    def keep_score(combo: Sequence[int]) -> float:
        return sum(
            (float(keep_scores.get(int(n), 0.0)) * 0.46)
            + (float(recent_keep_scores.get(int(n), 0.0)) * 0.24)
            + ((100.0 - float(remove_scores.get(int(n), 0.0))) * 0.30)
            for n in combo
        )

    target_rows = int(target_rows) if target_rows is not None else max(int(top_count) * 18, 1800)
    seen = {str(value) for value in existing_nums}
    rows: List[Dict[str, object]] = []
    rng = random.Random(970000 + last_concurso)
    scenarios = [(7, 118, 34, 26, 80, 24, 8), (6, 96, 30, 18, 70, 22, 6)]

    for swap_size, keep_limit, keep_top, keep_bottom, add_limit, add_top, add_bottom in scenarios:
        keep_size = 15 - int(swap_size)
        if keep_size <= 0 or int(swap_size) > len(outside):
            continue
        keep_ranked = sorted(
            ((keep_score(combo), tuple(sorted(combo))) for combo in combinations(last_draw, keep_size)),
            key=lambda item: (-item[0], item[1]),
        )
        add_ranked = sorted(
            ((add_score(combo), tuple(sorted(combo))) for combo in combinations(outside, int(swap_size))),
            key=lambda item: (-item[0], item[1]),
        )
        keep_picks = _spread_pick(keep_ranked, limit=keep_limit, top_quota=keep_top, bottom_quota=keep_bottom)
        add_picks = _spread_pick(add_ranked, limit=add_limit, top_quota=add_top, bottom_quota=add_bottom)
        if not keep_picks or not add_picks:
            continue
        for idx, (kscore, kept) in enumerate(keep_picks):
            candidate_adds = [
                add_picks[idx % len(add_picks)],
                add_picks[(idx * 7 + 3) % len(add_picks)],
                add_picks[-1 - (idx % min(len(add_picks), max(1, add_bottom or 1)))],
            ]
            if idx < len(add_picks):
                candidate_adds.append(add_picks[idx])
            for ascore, added in candidate_adds:
                nums = tuple(sorted(set(kept) | set(added)))
                if len(nums) != 15 or len(set(nums)) != 15:
                    continue
                rows_count, cols_count = _grid_counts(nums)
                even_count = sum(1 for n in nums if int(n) % 2 == 0)
                total = sum(int(n) for n in nums)
                if not (5 <= even_count <= 10 and 160 <= total <= 230 and max(rows_count) <= 5 and max(cols_count) <= 5):
                    continue
                nums_text = _format_nums(nums)
                if nums_text in seen:
                    continue
                seen.add(nums_text)
                geometry_score = (_distribution_score(rows_count, [3, 3, 3, 3, 3], scale=0.75) * 0.55) + (
                    _distribution_score(cols_count, [3, 3, 3, 3, 3], scale=0.75) * 0.45
                )
                score = 74.0 + (float(kscore) / max(1.0, keep_size) * 0.052) + (float(ascore) / max(1.0, swap_size) * 0.050) + (geometry_score * 0.050) + rng.random() * 1.6
                rows.append(
                    {
                        "rank": 780000 + len(rows) + 1,
                        "nums": nums_text,
                        "score_final": round(min(94.0, max(73.0, score)), 6),
                        "score_estatistico": round(min(94.0, max(73.0, score)), 6),
                        "score_historico": 63.0,
                        "score_atraso": 64.0,
                        "score_combinatorio": 71.0,
                        "score_localidade_numerologia": 50.0,
                        "score_contextual": 52.0,
                        "score_climatico": 50.0,
                        "score_temporal_profundo": 59.0,
                        "score_cenarios": 72.0,
                        "score_contrarian": 78.0,
                        "score_transicao": 76.0,
                        "score_decisao_protegida": round(min(94.0, max(73.0, score)), 6),
                        "score_cobertura_risco_falso_negativo": 86.0,
                        "score_weights": f"regime_break_swap{int(swap_size)}_coverage",
                        "source_model": f"regime_break_swap{int(swap_size)}",
                        "metodo": f"regime_break_swap{int(swap_size)}",
                        "concurso_base_final": last_concurso,
                        "regime_break_trocas": int(swap_size),
                        "regime_break_repetidas": _format_nums(kept),
                        "regime_break_entradas": _format_nums(added),
                    }
                )
                if len(rows) >= target_rows:
                    return pd.DataFrame(rows)
    return pd.DataFrame(rows)


def _number_score_from_payload(payload: Mapping[str, object], key: str) -> Dict[int, float]:
    raw = payload.get(key)
    if not isinstance(raw, dict):
        return {}
    out: Dict[int, float] = {}
    for number, value in raw.items():
        try:
            out[int(number)] = float(value)
        except (TypeError, ValueError):
            continue
    return out


def _normalize_number_scores(values: Mapping[int, float]) -> Dict[int, float]:
    if not values:
        return {}
    max_value = max(float(value) for value in values.values()) or 1.0
    return {int(key): round(float(value) / max_value * 100.0, 6) for key, value in values.items()}


def _normalize_swap_scores(values: Mapping[int, float]) -> Dict[int, float]:
    if not values:
        return {}
    max_value = max(float(value) for value in values.values()) or 1.0
    return {int(key): round(float(value) / max_value * 100.0, 6) for key, value in values.items()}


def _build_transition_profile(concursos: pd.DataFrame) -> Dict[str, object]:
    key = _advanced_model_cache_key(concursos)
    cached = _TRANSITION_PROFILE_CACHE.get(key)
    if cached is not None:
        return cached
    if concursos.empty or len(concursos) < 2:
        return {"add_scores": {}, "remove_scores": {}, "keep_scores": {}, "swap_scores": {}}

    df = concursos.copy().sort_values("concurso").reset_index(drop=True)
    draws = [_nums_from_row(row) for _, row in df.iterrows()]
    add_counter: Counter[int] = Counter()
    remove_counter: Counter[int] = Counter()
    keep_counter: Counter[int] = Counter()
    absent_counter: Counter[int] = Counter()
    present_counter: Counter[int] = Counter()
    swap_counter: Counter[int] = Counter()
    recent_add_counter: Counter[int] = Counter()
    recent_remove_counter: Counter[int] = Counter()
    recent_keep_counter: Counter[int] = Counter()
    recent_window = 180
    total_transitions = max(1, len(draws) - 1)

    for idx in range(1, len(draws)):
        prev = set(draws[idx - 1])
        current = set(draws[idx])
        entered = current - prev
        exited = prev - current
        stayed = current & prev
        recency_weight = 0.65 + (float(idx) / float(total_transitions)) * 0.70
        if idx >= len(draws) - recent_window:
            recency_weight += 0.55
        for n in NUMBERS:
            if n in prev:
                present_counter[n] += recency_weight
            else:
                absent_counter[n] += recency_weight
        for n in entered:
            add_counter[n] += recency_weight
            if idx >= len(draws) - recent_window:
                recent_add_counter[n] += recency_weight
        for n in exited:
            remove_counter[n] += recency_weight
            if idx >= len(draws) - recent_window:
                recent_remove_counter[n] += recency_weight
        for n in stayed:
            keep_counter[n] += recency_weight
            if idx >= len(draws) - recent_window:
                recent_keep_counter[n] += recency_weight
        swap_counter[len(entered)] += recency_weight

    add_rate = {
        n: (float(add_counter.get(n, 0.0)) / max(1.0, float(absent_counter.get(n, 0.0)))) * 100.0
        for n in NUMBERS
    }
    remove_rate = {
        n: (float(remove_counter.get(n, 0.0)) / max(1.0, float(present_counter.get(n, 0.0)))) * 100.0
        for n in NUMBERS
    }
    keep_rate = {
        n: (float(keep_counter.get(n, 0.0)) / max(1.0, float(present_counter.get(n, 0.0)))) * 100.0
        for n in NUMBERS
    }
    profile = {
        "add_scores": _normalize_number_scores(add_rate),
        "remove_scores": _normalize_number_scores(remove_rate),
        "keep_scores": _normalize_number_scores(keep_rate),
        "recent_add_scores": _normalize_number_scores(recent_add_counter),
        "recent_remove_scores": _normalize_number_scores(recent_remove_counter),
        "recent_keep_scores": _normalize_number_scores(recent_keep_counter),
        "swap_scores": _normalize_swap_scores(swap_counter),
    }
    _TRANSITION_PROFILE_CACHE[key] = profile
    if len(_TRANSITION_PROFILE_CACHE) > 4:
        oldest_key = next(iter(_TRANSITION_PROFILE_CACHE))
        if oldest_key != key:
            _TRANSITION_PROFILE_CACHE.pop(oldest_key, None)
    return profile


def _ranked_combos_by_number_score(
    pool: Sequence[int],
    size: int,
    scores: Mapping[int, float],
    *,
    limit: int,
) -> List[Tuple[float, Tuple[int, ...]]]:
    rows: List[Tuple[float, Tuple[int, ...]]] = []
    for combo in combinations(tuple(sorted(int(n) for n in pool)), int(size)):
        strength = _avg([float(scores.get(int(n), 0.0)) for n in combo])
        spread_bonus = (max(combo) - min(combo)) * 0.015 if combo else 0.0
        rows.append((round(strength + spread_bonus, 6), tuple(combo)))
    rows.sort(key=lambda item: (-item[0], item[1]))
    return rows[: max(1, int(limit))]


def _build_last_draw_neighborhood_candidates(
    concursos: pd.DataFrame,
    existing_nums: Sequence[str],
    *,
    top_count: int,
    repair_payload: Mapping[str, object] | None = None,
    target_rows: int | None = None,
    quick_mode: bool = False,
) -> pd.DataFrame:
    if int(top_count) < 50 or concursos.empty:
        return pd.DataFrame()
    df = concursos.copy().sort_values("concurso").reset_index(drop=True)
    last_row = df.iloc[-1]
    last_concurso = int(last_row["concurso"])
    last_draw = _nums_from_row(last_row)
    last_set = set(last_draw)
    outside = [n for n in NUMBERS if n not in last_set]
    if not outside:
        return pd.DataFrame()

    payload = repair_payload or {}
    add_scores = _number_score_from_payload(payload, "add_scores")
    remove_scores = _number_score_from_payload(payload, "remove_scores")
    learned_contests = int(payload.get("contests", 0) or 0) if payload else 0
    transition_profile = _build_transition_profile(df)
    transition_add = transition_profile.get("add_scores", {}) if isinstance(transition_profile.get("add_scores"), dict) else {}
    transition_remove = transition_profile.get("remove_scores", {}) if isinstance(transition_profile.get("remove_scores"), dict) else {}
    transition_keep = transition_profile.get("keep_scores", {}) if isinstance(transition_profile.get("keep_scores"), dict) else {}
    recent_transition_add = transition_profile.get("recent_add_scores", {}) if isinstance(transition_profile.get("recent_add_scores"), dict) else {}
    recent_transition_remove = transition_profile.get("recent_remove_scores", {}) if isinstance(transition_profile.get("recent_remove_scores"), dict) else {}
    recent_transition_keep = transition_profile.get("recent_keep_scores", {}) if isinstance(transition_profile.get("recent_keep_scores"), dict) else {}
    transition_swap_scores = transition_profile.get("swap_scores", {}) if isinstance(transition_profile.get("swap_scores"), dict) else {}
    low_recent = _recent_low_frequency_numbers(df, window=30)
    low_rank = {int(n): int(idx) for idx, n in enumerate(low_recent)}

    all_counts: Counter[int] = Counter()
    recent_counts: Counter[int] = Counter()
    for _, row in df.iterrows():
        all_counts.update(_nums_from_row(row))
    recent_df = df.tail(min(30, len(df)))
    for _, row in recent_df.iterrows():
        recent_counts.update(_nums_from_row(row))
    expected_all = max(1.0, float(len(df)) * 15.0 / 25.0)
    expected_recent = max(1.0, float(len(recent_df)) * 15.0 / 25.0)

    def add_strength(n: int) -> float:
        learned = float(add_scores.get(int(n), 0.0))
        transition = float(transition_add.get(int(n), 0.0))
        transition_recent = float(recent_transition_add.get(int(n), 0.0))
        recent_balance = _score_closeness(recent_counts.get(int(n), 0), expected_recent, max(1.0, expected_recent * 0.22))
        history_balance = _score_closeness(all_counts.get(int(n), 0), expected_all, max(1.0, expected_all * 0.16))
        low_bonus = max(0.0, 24.0 - float(low_rank.get(int(n), 24))) / 24.0 * 18.0
        return round((learned * 0.34) + (transition * 0.28) + (transition_recent * 0.12) + (recent_balance * 0.10) + (history_balance * 0.06) + low_bonus, 6)

    def remove_strength(n: int) -> float:
        learned = float(remove_scores.get(int(n), 0.0))
        transition = float(transition_remove.get(int(n), 0.0))
        transition_recent = float(recent_transition_remove.get(int(n), 0.0))
        keep = float(transition_keep.get(int(n), 0.0))
        recent_keep = float(recent_transition_keep.get(int(n), 0.0))
        recent_over = max(0.0, float(recent_counts.get(int(n), 0)) - expected_recent) / max(1.0, expected_recent * 0.18) * 22.0
        history_over = max(0.0, float(all_counts.get(int(n), 0)) - expected_all) / max(1.0, expected_all * 0.12) * 12.0
        return round(max(0.0, (learned * 0.34) + (transition * 0.28) + (transition_recent * 0.12) + recent_over + history_over - (keep * 0.07) - (recent_keep * 0.05)), 6)

    add_rank = {n: add_strength(n) for n in outside}
    remove_rank = {n: remove_strength(n) for n in last_draw}
    add_pool = sorted(outside, key=lambda n: (-add_rank.get(n, 0.0), low_rank.get(n, 999), n))[:10]
    remove_pool = sorted(last_draw, key=lambda n: (-remove_rank.get(n, 0.0), -recent_counts.get(n, 0), n))[:12]
    if len(add_pool) < 2 or len(remove_pool) < 2:
        return pd.DataFrame()

    swap_counter_raw = payload.get("swap_counter", {}) if payload else {}
    learned_order: List[int] = []
    if isinstance(swap_counter_raw, dict):
        for key, _value in sorted(swap_counter_raw.items(), key=lambda item: (-float(item[1] or 0.0), str(item[0]))):
            if str(key).isdigit() and 2 <= int(key) <= 6 and int(key) not in learned_order:
                learned_order.append(int(key))
    transition_order = [
        int(key)
        for key, _value in sorted(
            transition_swap_scores.items(),
            key=lambda item: (-float(item[1] or 0.0), str(item[0])),
        )
        if 2 <= int(key) <= 7
    ]
    swap_order = learned_order + [size for size in transition_order if size not in learned_order] + [size for size in [5, 4, 6, 3, 2, 7] if size not in learned_order and size not in transition_order]
    combo_limit = 10 if quick_mode else 34
    target_rows = int(target_rows) if target_rows is not None else max(int(top_count) * (6 if quick_mode else 18), 600 if quick_mode else 1600)
    seen = {str(value) for value in existing_nums}
    rng = random.Random(910000 + last_concurso + (learned_contests * 31))
    rows: List[Dict[str, object]] = []

    for swap_size in swap_order:
        if int(swap_size) > len(add_pool) or int(swap_size) > len(remove_pool):
            continue
        dynamic_combo_limit = combo_limit
        if quick_mode and int(swap_size) in {4, 5, 6}:
            dynamic_combo_limit = 24
        add_combos = _ranked_combos_by_number_score(add_pool, int(swap_size), add_rank, limit=dynamic_combo_limit)
        remove_combos = _ranked_combos_by_number_score(remove_pool, int(swap_size), remove_rank, limit=dynamic_combo_limit)
        local: List[Tuple[float, str, Tuple[int, ...], Tuple[int, ...]]] = []
        for remove_score, removed in remove_combos:
            for add_score, added in add_combos:
                nums = tuple(sorted((last_set - set(removed)) | set(added)))
                if len(nums) != 15 or len(set(nums)) != 15:
                    continue
                nums_text = _format_nums(nums)
                if nums_text in seen:
                    continue
                rows_count, cols_count = _grid_counts(nums)
                even_count = sum(1 for n in nums if int(n) % 2 == 0)
                total = sum(int(n) for n in nums)
                if not (5 <= even_count <= 10 and 160 <= total <= 230 and max(rows_count) <= 5 and max(cols_count) <= 5):
                    continue
                geometry_score = (_distribution_score(rows_count, [3, 3, 3, 3, 3], scale=0.75) * 0.55) + (
                    _distribution_score(cols_count, [3, 3, 3, 3, 3], scale=0.75) * 0.45
                )
                transition_swap = float(transition_swap_scores.get(int(swap_size), 0.0))
                swap_preference = {2: 78.0, 3: 88.0, 4: 91.0, 5: 94.0, 6: 86.0, 7: 78.0}.get(int(swap_size), 76.0)
                score = (
                    swap_preference * 0.26
                    + transition_swap * 0.16
                    + ((float(remove_score) + float(add_score)) / 2.0) * 0.36
                    + geometry_score * 0.14
                    + rng.random() * 1.8
                    + min(8.0, learned_contests * 0.06)
                )
                local.append((round(score, 6), nums_text, tuple(sorted(removed)), tuple(sorted(added))))
        local.sort(key=lambda item: (-item[0], item[1]))
        for score, nums_text, removed, added in local[: max(55 if quick_mode else 80, int(top_count))]:
            if nums_text in seen:
                continue
            seen.add(nums_text)
            bounded_score = round(min(97.0, max(72.0, float(score))), 6)
            rows.append(
                {
                    "rank": 760000 + len(rows) + 1,
                    "nums": nums_text,
                    "score_final": bounded_score,
                    "score_estatistico": bounded_score,
                    "score_historico": 68.0,
                    "score_atraso": 64.0,
                    "score_combinatorio": 73.0,
                    "score_localidade_numerologia": 50.0,
                    "score_contextual": 52.0,
                    "score_climatico": 50.0,
                    "score_temporal_profundo": 61.0,
                    "score_cenarios": 66.0,
                    "score_contrarian": 66.0,
                    "score_transicao": 73.0,
                    "score_decisao_protegida": bounded_score,
                    "score_cobertura_risco_falso_negativo": 80.0,
                    "score_weights": f"last_draw_neighborhood_repair_contests={learned_contests}",
                    "source_model": f"last_draw_neighborhood_swap{int(swap_size)}",
                    "metodo": f"last_draw_neighborhood_swap{int(swap_size)}",
                    "concurso_base_final": last_concurso,
                    "vizinhanca_trocas": int(swap_size),
                    "vizinhanca_base_concurso": last_concurso,
                    "vizinhanca_dezenas_base": _format_nums(last_draw),
                    "vizinhanca_dezenas_sair": _format_nums(removed),
                    "vizinhanca_dezenas_entrar": _format_nums(added),
                    "score_vizinhanca_ultimo_sorteio": bounded_score,
                }
            )
            if len(rows) >= target_rows:
                return pd.DataFrame(rows)
    return pd.DataFrame(rows)


def _build_top100_repair_swap_candidates(
    selected_games: pd.DataFrame,
    repair_payload: Mapping[str, object] | None,
    existing_nums: Sequence[str],
    *,
    top_count: int,
    quick_mode: bool = False,
) -> pd.DataFrame:
    if int(top_count) < 50 or not repair_payload or selected_games.empty:
        return pd.DataFrame()
    add_scores = _number_score_from_payload(repair_payload, "add_scores")
    remove_scores = _number_score_from_payload(repair_payload, "remove_scores")
    if not add_scores or not remove_scores:
        return pd.DataFrame()
    learned_contests = int(repair_payload.get("contests", 0) or 0)
    if learned_contests <= 0:
        return pd.DataFrame()
    swap_counter_raw = repair_payload.get("swap_counter", {})
    swap_order = [3, 4, 2, 1, 5]
    if isinstance(swap_counter_raw, dict) and swap_counter_raw:
        swap_order = [
            int(key)
            for key, _value in sorted(
                swap_counter_raw.items(),
                key=lambda item: (-float(item[1] or 0.0), str(item[0])),
            )
            if str(key).isdigit() and 1 <= int(key) <= 5
        ] or [3, 4, 2, 1, 5]
    swap_order = swap_order + [size for size in [3, 4, 2, 1, 5] if size not in swap_order]

    seen = {str(value) for value in existing_nums}
    rows: List[Dict[str, object]] = []
    seed_limit = max(40, min(int(top_count), 100)) if quick_mode else max(30, int(top_count))
    seed_rows = selected_games.head(min(len(selected_games), seed_limit)).copy()
    target_rows = max(int(top_count) * (30 if quick_mode else 28), 3000 if quick_mode else 2200)
    pool_limit = 15 if quick_mode else 12
    local_limit = 46 if quick_mode else 36
    repair_combo_limit = 120 if quick_mode else 24

    def pick_local_repairs(local_rows: List[Tuple[float, str, int, Tuple[int, ...], Tuple[int, ...]]], limit: int) -> List[Tuple[float, str, int, Tuple[int, ...], Tuple[int, ...]]]:
        if not local_rows:
            return []
        local_rows.sort(key=lambda item: (-item[0], item[1]))
        selected_local: List[Tuple[float, str, int, Tuple[int, ...], Tuple[int, ...]]] = []
        selected_nums_local: set[str] = set()

        def add_item(item: Tuple[float, str, int, Tuple[int, ...], Tuple[int, ...]]) -> None:
            if len(selected_local) >= int(limit):
                return
            nums_text = item[1]
            if nums_text in selected_nums_local:
                return
            selected_local.append(item)
            selected_nums_local.add(nums_text)

        top_quota = max(10, int(limit) // 2)
        for item in local_rows[:top_quota]:
            add_item(item)
        remaining = int(limit) - len(selected_local)
        if remaining > 0 and len(local_rows) > top_quota:
            span = len(local_rows) - 1
            steps = max(remaining * 3, 1)
            for step in range(1, steps + 1):
                pos = min(span, int(round(float(step) * float(span) / float(steps + 1))))
                add_item(local_rows[pos])
                if len(selected_local) >= int(limit):
                    break
        if len(selected_local) < int(limit):
            for item in local_rows[top_quota:]:
                add_item(item)
                if len(selected_local) >= int(limit):
                    break
        return selected_local

    for _, seed in seed_rows.iterrows():
        try:
            nums = _parse_nums(str(seed["nums"]))
        except ValueError:
            continue
        nums_set = set(nums)
        outside = [n for n in NUMBERS if n not in nums_set]
        add_pool = sorted(outside, key=lambda n: (-add_scores.get(n, 0.0), n))[:pool_limit]
        remove_pool = sorted(nums, key=lambda n: (-remove_scores.get(n, 0.0), n))[:pool_limit]
        if not add_pool or not remove_pool:
            continue
        local: List[Tuple[float, str, int, Tuple[int, ...], Tuple[int, ...]]] = []
        seed_score = _safe_float(seed, "score_diversidade_top100", _safe_float(seed, "score_top100", 70.0))
        for swap_size in swap_order:
            if swap_size > len(add_pool) or swap_size > len(remove_pool):
                continue
            remove_combos = _ranked_combos_by_number_score(remove_pool, int(swap_size), remove_scores, limit=repair_combo_limit)
            add_combos = _ranked_combos_by_number_score(add_pool, int(swap_size), add_scores, limit=repair_combo_limit)
            for remove_avg, removed in remove_combos:
                remove_strength = float(remove_avg) * float(swap_size)
                if remove_strength <= 0.0:
                    continue
                for add_avg, added in add_combos:
                    add_strength = float(add_avg) * float(swap_size)
                    if add_strength <= 0.0:
                        continue
                    repaired = tuple(sorted((nums_set - set(removed)) | set(added)))
                    if len(repaired) != 15 or len(set(repaired)) != 15:
                        continue
                    rows_count, cols_count = _grid_counts(repaired)
                    even_count = sum(1 for n in repaired if int(n) % 2 == 0)
                    total = sum(int(n) for n in repaired)
                    if not (5 <= even_count <= 10 and 160 <= total <= 230 and max(rows_count) <= 5 and max(cols_count) <= 5):
                        continue
                    nums_text = _format_nums(repaired)
                    if nums_text in seen:
                        continue
                    repair_score = seed_score + ((add_strength + remove_strength) / float(swap_size) * 0.12) - (float(swap_size) * 0.85)
                    local.append((repair_score, nums_text, int(swap_size), tuple(sorted(removed)), tuple(sorted(added))))
        for repair_score, nums_text, swap_size, removed, added in pick_local_repairs(local, local_limit):
            if nums_text in seen:
                continue
            seen.add(nums_text)
            rows.append(
                {
                    "rank": 800000 + len(rows) + 1,
                    "nums": nums_text,
                    "score_final": round(min(96.0, max(72.0, repair_score)), 6),
                    "score_estatistico": round(min(96.0, max(72.0, repair_score)), 6),
                    "score_historico": 66.0,
                    "score_atraso": 66.0,
                    "score_combinatorio": 72.0,
                    "score_localidade_numerologia": 50.0,
                    "score_contextual": 52.0,
                    "score_climatico": 50.0,
                    "score_temporal_profundo": 60.0,
                    "score_cenarios": 64.0,
                    "score_contrarian": 68.0,
                    "score_transicao": 70.0,
                    "score_decisao_protegida": round(min(96.0, max(72.0, repair_score)), 6),
                    "score_cobertura_risco_falso_negativo": 76.0,
                    "score_weights": f"top100_repair_learning_contests={learned_contests}",
                    "source_model": "repair_top100_quase_acerto",
                    "metodo": "repair_top100_quase_acerto",
                    "score_reparo_top100": round(float(repair_score), 6),
                    "reparo_seed_rank": int(seed.get("rank_top100", 0) or 0),
                    "reparo_tamanho_troca": int(swap_size),
                    "reparo_dezenas_sair": _format_nums(removed),
                    "reparo_dezenas_entrar": _format_nums(added),
                }
            )
            if len(rows) >= target_rows:
                return pd.DataFrame(rows)
    return pd.DataFrame(rows)


def enrich_candidates_with_top100_scores(
    candidates: pd.DataFrame,
    concursos: pd.DataFrame,
    *,
    refinement_payload: Mapping[str, object] | None = None,
    top100_learning_payload: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    if candidates.empty:
        return candidates.copy()
    prepared = candidates.copy().reset_index(drop=True)
    if "rank_top100_pool" in prepared.columns:
        prepared = prepared.drop(columns=["rank_top100_pool"])
    if "rank" in prepared.columns:
        prepared["rank"] = pd.to_numeric(prepared["rank"], errors="coerce")
        fallback_ranks = pd.Series(range(1, len(prepared) + 1), index=prepared.index, dtype="float64")
        prepared["rank"] = prepared["rank"].fillna(fallback_ranks).astype(int)
    else:
        prepared.insert(0, "rank", range(1, len(prepared) + 1))
    model = _get_advanced_model(concursos)
    guarded = enrich_candidates_with_decision_guard(prepared)
    rows: List[Dict[str, object]] = []
    for _, row in guarded.iterrows():
        nums = _parse_nums(str(row["nums"]))
        out = row.to_dict()
        out.update(_score_advanced_studies(nums, out, model))
        rows.append(out)
    enriched = pd.DataFrame(rows)
    enriched["score_top100"] = pd.to_numeric(enriched["score_learning_to_rank"], errors="coerce").fillna(0.0)
    enriched = apply_top50_refinement(enriched, refinement_payload, override_score_top100=True)
    enriched = apply_top100_learning(enriched, top100_learning_payload, override_score_top100=True)
    enriched = enriched.sort_values(["score_top100", "score_final", "nums"], ascending=[False, False, True]).reset_index(drop=True)
    enriched.insert(0, "rank_top100_pool", range(1, len(enriched) + 1))
    return enriched


def _max_overlap_with_selected(nums: Sequence[int], selected_rows: Sequence[Mapping[str, object]]) -> int:
    nums_set = set(int(n) for n in nums)
    best = 0
    for row in selected_rows:
        other = set(_parse_nums(str(row["nums"])))
        best = max(best, len(nums_set & other))
    return int(best)


def _is_closure_candidate(row: Mapping[str, object]) -> bool:
    source = str(row.get("source_model", "") or "")
    weights = str(row.get("score_weights", "") or "")
    return source.startswith("closure_") or weights.startswith("closure_")


def _is_repair_candidate(row: Mapping[str, object]) -> bool:
    source = str(row.get("source_model", "") or "")
    weights = str(row.get("score_weights", "") or "")
    return source.startswith("repair_top100_") or weights.startswith("top100_repair_")


def _is_last_draw_neighborhood_candidate(row: Mapping[str, object]) -> bool:
    source = str(row.get("source_model", "") or "")
    weights = str(row.get("score_weights", "") or "")
    return source.startswith("last_draw_neighborhood_") or weights.startswith("last_draw_neighborhood_")


def _is_regime_break_candidate(row: Mapping[str, object]) -> bool:
    source = str(row.get("source_model", "") or "")
    weights = str(row.get("score_weights", "") or "")
    return source.startswith("regime_break_") or weights.startswith("regime_break_")


def _portfolio_adjusted_score(
    row: Mapping[str, object],
    nums: Sequence[int],
    *,
    selected_len: int,
    top_count: int,
    number_counts: Counter[int],
    first_counts: Counter[int],
) -> float:
    base = _safe_float(row, "score_top100", _safe_float(row, "score_final", 50.0))
    expected_next = float(selected_len + 1) * 15.0 / 25.0
    overuse_penalty = 0.0
    underuse_bonus = 0.0
    for n in nums:
        projected = float(number_counts[int(n)] + 1)
        overuse_penalty += max(0.0, projected - expected_next - 1.0) ** 1.48
        underuse_bonus += max(0.0, expected_next - projected)

    first = min(int(n) for n in nums)
    first_expected = _first_number_soft_target(selected_len + 1, first)
    first_penalty = max(0.0, float(first_counts[first] + 1) - first_expected - 1.0) ** 1.25
    first_bonus = max(0.0, first_expected - float(first_counts[first] + 1)) * 0.035

    final_cap = max(1.0, float(top_count) * 15.0 / 25.0)
    late_overuse = sum(max(0.0, float(number_counts[int(n)] + 1) - final_cap) for n in nums)
    closure_bonus = 0.0
    if _is_closure_candidate(row):
        coverage_pct = _safe_float(row, "cobertura_condicional_pct_top100", 0.0)
        closure_bonus = 5.5 + min(10.0, coverage_pct * 0.16)
    repair_bonus = 0.0
    if _is_repair_candidate(row):
        repair_bonus = 8.0 + min(10.0, _safe_float(row, "score_reparo_top100", 0.0) * 0.060)
    neighborhood_bonus = 0.0
    if _is_last_draw_neighborhood_candidate(row):
        swap_size = int(_safe_float(row, "vizinhanca_trocas", 4.0))
        swap_bonus = {2: 3.5, 3: 6.5, 4: 6.0, 5: 4.8, 6: 4.2, 7: 5.2}.get(swap_size, 3.0)
        neighborhood_bonus = swap_bonus + min(7.0, _safe_float(row, "score_vizinhanca_ultimo_sorteio", base) * 0.055)
    regime_break_bonus = 0.0
    if _is_regime_break_candidate(row):
        swap_size = int(_safe_float(row, "regime_break_trocas", 6.0))
        regime_break_bonus = {6: 8.5, 7: 10.0}.get(swap_size, 7.0)
    return round(
        base
        - (overuse_penalty * 1.08)
        - (first_penalty * 1.65)
        - (late_overuse * 0.95)
        + (underuse_bonus * 0.18)
        + first_bonus
        + closure_bonus
        + repair_bonus
        + neighborhood_bonus
        + regime_break_bonus,
        6,
    )


def _first_number_soft_target(position: int, first_number: int) -> float:
    # In sorted 15-number Lotofacil games, "first number = 1" means the
    # number 01 is present. Its neutral probability is 15/25 = 60%.
    ratios = {1: 0.60, 2: 0.25, 3: 0.10, 4: 0.04, 5: 0.015}
    return float(position) * ratios.get(int(first_number), 0.10)


def _first_number_cap(top_count: int, first_number: int, multiplier: float | None) -> int | None:
    if multiplier is None:
        return None
    soft_ratios = {1: 0.60, 2: 0.25, 3: 0.10, 4: 0.04, 5: 0.015}
    hard_ratios = {1: 0.64, 2: 0.30, 3: 0.14, 4: 0.08, 5: 0.04}
    first = int(first_number)
    soft_cap = ceil(float(top_count) * soft_ratios.get(first, 0.10) * float(multiplier))
    hard_cap = ceil(float(top_count) * hard_ratios.get(first, 0.12))
    return max(1, min(int(soft_cap), int(hard_cap)))


def select_top100_portfolio(candidates: pd.DataFrame, *, top_count: int, max_overlap: int = 13) -> pd.DataFrame:
    if candidates.empty:
        raise ValueError("Nenhum candidato disponivel para selecionar Top 100.")
    ranked = candidates.sort_values(["score_top100", "score_final", "nums"], ascending=[False, False, True]).reset_index(drop=True)
    ranked_records: List[Tuple[Dict[str, object], Tuple[int, ...], set[int]]] = []
    for _, row in ranked.iterrows():
        row_dict = row.to_dict()
        try:
            nums = _parse_nums(str(row_dict["nums"]))
        except ValueError:
            continue
        ranked_records.append((row_dict, nums, set(int(n) for n in nums)))
    selected: List[Dict[str, object]] = []
    selected_sets: List[set[int]] = []
    selected_nums: set[str] = set()
    number_counts: Counter[int] = Counter()
    first_counts: Counter[int] = Counter()
    start_overlap = max(8, min(13, int(max_overlap)))
    expected_number_count = float(top_count) * 15.0 / 25.0
    if int(top_count) >= 50:
        stages = [
            (min(12, start_overlap), ceil(expected_number_count + 4), 1.00),
            (min(12, start_overlap + 1), ceil(expected_number_count + 6), 1.04),
            (12, ceil(expected_number_count + 8), 1.08),
            (12, ceil(expected_number_count + 10), 1.12),
        ]
    else:
        stages = [
            (start_overlap, ceil(float(top_count) * 0.62), 1.00),
            (min(15, start_overlap + 1), ceil(float(top_count) * 0.66), 1.08),
            (min(15, start_overlap + 2), ceil(float(top_count) * 0.70), 1.16),
            (min(15, start_overlap + 3), ceil(float(top_count) * 0.73), 1.24),
            (15, ceil(float(top_count) * 0.76), 1.32),
        ]
    for overlap_limit, number_cap, first_cap_multiplier in stages:
        while len(selected) < int(top_count):
            best_row: Dict[str, object] | None = None
            best_score: float | None = None
            best_overlap = 0
            best_nums: Tuple[int, ...] | None = None
            for row, nums, nums_set in ranked_records:
                nums_text = str(row["nums"])
                if nums_text in selected_nums:
                    continue
                overlap = max((len(nums_set & other) for other in selected_sets), default=0)
                if selected and overlap > int(overlap_limit):
                    continue
                if number_cap is not None and any(number_counts[int(n)] >= int(number_cap) for n in nums):
                    continue
                first = min(int(n) for n in nums)
                first_cap = _first_number_cap(int(top_count), first, first_cap_multiplier)
                if first_cap is not None and first_counts[first] >= int(first_cap):
                    continue
                adjusted = _portfolio_adjusted_score(
                    row,
                    nums,
                    selected_len=len(selected),
                    top_count=int(top_count),
                    number_counts=number_counts,
                    first_counts=first_counts,
                )
                if best_score is None or adjusted > best_score:
                    best_score = adjusted
                    best_row = dict(row)
                    best_overlap = int(overlap)
                    best_nums = nums
            if best_row is None or best_nums is None:
                break
            best_row["max_overlap_top100_anterior"] = int(best_overlap)
            best_row["score_diversidade_top100"] = float(best_score or 0.0)
            best_row["qtd_dezenas_saturadas_antes"] = int(
                sum(1 for n in best_nums if number_cap is not None and number_counts[int(n)] >= max(0, int(number_cap) - 1))
            )
            best_first = min(int(n) for n in best_nums)
            best_row["primeira_dezena_top100"] = int(best_first)
            best_row["qtd_primeira_dezena_antes"] = int(first_counts[best_first])
            best_row["criterio_top100"] = (
                f"ranking_top100_diverso_overlap<={overlap_limit}"
                + (f"_cap_dezena<={int(number_cap)}" if number_cap is not None else "_sem_cap_dezena")
                + (
                    f"_cap_primeira_dezena<={_first_number_cap(int(top_count), best_first, first_cap_multiplier)}"
                    if first_cap_multiplier is not None
                    else "_sem_cap_primeira_dezena"
                )
            )
            selected.append(best_row)
            selected_sets.append(set(int(n) for n in best_nums))
            selected_nums.add(str(best_row["nums"]))
            number_counts.update(int(n) for n in best_nums)
            first_counts[best_first] += 1
        if len(selected) >= int(top_count):
            break
    fallback_stages = (
        [(12, ceil(expected_number_count + 10), 1.12), (12, ceil(expected_number_count + 12), 1.16), (13, ceil(expected_number_count + 14), 1.20), (15, None, None)]
        if int(top_count) >= 50
        else [(15, None, None)]
    )
    for overlap_limit, number_cap, first_cap_multiplier in fallback_stages:
        while len(selected) < int(top_count):
            best_row = None
            best_score = None
            best_overlap = 0
            best_nums = None
            for row, nums, nums_set in ranked_records:
                nums_text = str(row["nums"])
                if nums_text in selected_nums:
                    continue
                overlap = max((len(nums_set & other) for other in selected_sets), default=0)
                if selected and overlap > int(overlap_limit):
                    continue
                if number_cap is not None and any(number_counts[int(n)] >= int(number_cap) for n in nums):
                    continue
                first = min(int(n) for n in nums)
                first_cap = _first_number_cap(int(top_count), first, first_cap_multiplier)
                if first_cap is not None and first_counts[first] >= int(first_cap):
                    continue
                adjusted = _portfolio_adjusted_score(
                    row,
                    nums,
                    selected_len=len(selected),
                    top_count=int(top_count),
                    number_counts=number_counts,
                    first_counts=first_counts,
                )
                if best_score is None or adjusted > best_score:
                    best_score = adjusted
                    best_row = dict(row)
                    best_overlap = int(overlap)
                    best_nums = nums
            if best_row is None or best_nums is None:
                break
            best_first = min(int(n) for n in best_nums)
            best_row["max_overlap_top100_anterior"] = int(best_overlap)
            best_row["score_diversidade_top100"] = float(best_score or 0.0)
            best_row["qtd_dezenas_saturadas_antes"] = int(
                sum(1 for n in best_nums if number_cap is not None and number_counts[int(n)] >= max(0, int(number_cap) - 1))
            )
            best_row["primeira_dezena_top100"] = int(best_first)
            best_row["qtd_primeira_dezena_antes"] = int(first_counts[best_first])
            best_row["criterio_top100"] = (
                f"ranking_top100_refino_final_overlap<={overlap_limit}"
                + (f"_cap_dezena<={int(number_cap)}" if number_cap is not None else "_sem_cap_dezena")
                + (
                    f"_cap_primeira_dezena<={_first_number_cap(int(top_count), best_first, first_cap_multiplier)}"
                    if first_cap_multiplier is not None
                    else "_sem_cap_primeira_dezena"
                )
            )
            selected.append(best_row)
            selected_sets.append(set(int(n) for n in best_nums))
            selected_nums.add(str(best_row["nums"]))
            number_counts.update(int(n) for n in best_nums)
            first_counts[best_first] += 1
        if len(selected) >= int(top_count):
            break
    out_df = pd.DataFrame(selected).head(int(top_count)).reset_index(drop=True)
    out_df.insert(0, "rank_top100", range(1, len(out_df) + 1))
    out_df["grupo_top"] = out_df["rank_top100"].map(lambda rank: "top10" if int(rank) <= 10 else ("top50" if int(rank) <= 50 else "top100"))
    if "source_model" in out_df.columns:
        out_df["estrategia_origem_top100"] = out_df["source_model"].fillna(TOP100_SOURCE_MODEL).astype(str)
    else:
        out_df["estrategia_origem_top100"] = TOP100_SOURCE_MODEL
    out_df["source_model"] = TOP100_SOURCE_MODEL
    out_df["metodo"] = TOP100_SOURCE_MODEL
    return out_df


def _build_report(
    final_games: pd.DataFrame,
    *,
    summary: Top100Summary,
    target_context: object,
    weights: Mapping[str, float],
    refinement_payload: Mapping[str, object] | None = None,
    top100_learning_payload: Mapping[str, object] | None = None,
) -> str:
    refinement_metrics = refinement_payload.get("metrics", {}) if isinstance(refinement_payload, dict) and isinstance(refinement_payload.get("metrics"), dict) else {}
    top100_learning_metrics = top100_learning_payload.get("metrics", {}) if isinstance(top100_learning_payload, dict) and isinstance(top100_learning_payload.get("metrics"), dict) else {}
    lines = [
        "# Relatorio tecnico - Motor Top 100 / Top 50",
        "",
        f"Gerado em: {summary.generated_at}",
        f"Concurso-alvo: {summary.concurso_alvo}",
        f"Data do proximo concurso: {summary.data_proximo_concurso}",
        f"Metodo: {summary.metodo}",
        f"Top solicitado: {summary.top_count}",
        f"Pool analisado: {summary.top_pool}",
        f"Pesos supervisionados: {format_exhaustive_weights(resolve_exhaustive_weights(weights))}",
        f"Refinador Top50 aplicado: {'sim' if refinement_payload else 'nao'}",
        f"Refinador Top50 modelo: {refinement_payload.get('model', '-') if isinstance(refinement_payload, dict) else '-'}",
        f"Refinador Top50 rank medio historico antes/depois: {refinement_metrics.get('rank_before_avg', '-')} / {refinement_metrics.get('rank_after_avg', '-')}",
        f"Refinador Top50 Hit@50 historico antes/depois: {refinement_metrics.get('hit_top50_before', '-')}% / {refinement_metrics.get('hit_top50_after', '-')}%",
        f"Aprendizado Top100 aplicado: {'sim' if top100_learning_payload else 'nao'}",
        f"Aprendizado Top100 modelo: {top100_learning_payload.get('model', '-') if isinstance(top100_learning_payload, dict) else '-'}",
        f"Aprendizado Top100 melhor acerto medio: {top100_learning_metrics.get('best_hits_avg', '-')}",
        "",
        "## Contexto",
        "",
        f"- Dia da semana: {getattr(target_context, 'dia_semana_nome', '-')}",
        f"- Lua: {getattr(target_context, 'fase_lua', '-')} ({float(getattr(target_context, 'iluminacao_lua_percentual', 0.0)):.2f}% iluminada)",
        f"- Numerologia data: {getattr(target_context, 'numerologia_data_raiz', '-')}",
        f"- Localidade: {getattr(target_context, 'local_sorteio_assumido', '-')}; {getattr(target_context, 'cidade_sorteio_assumida', '-')}/{getattr(target_context, 'uf_sorteio_assumida', '-')}",
        f"- Clima assinatura: {getattr(target_context, 'clima_assinatura', '-')}",
        "",
        "## Estudos adicionais desta camada",
        "",
        "1. objetivo Top 100 / Top 50 / Top 10;",
        "2. hard negatives: os jogos competem contra candidatos fortes do motor exaustivo, nao contra amostras faceis;",
        "3. pares, trios e quartetos por frequencia e atraso;",
        "4. grafo de dezenas por densidade e centralidade de pares;",
        "5. complemento das 10 ausentes;",
        "6. geometria do volante 5x5;",
        "7. residuos matematicos mod 3, mod 4, mod 5 e finais;",
        "8. regimes historicos recentes e longos;",
        "9. detector de falso positivo;",
        "10. score learning-to-rank interno para reordenar os candidatos;",
        "11. refinador Top50 pos-erro, quando treinado, para subir gabaritos historicos contra falsos positivos;",
        "12. reparo Top100 por quase-acerto, quando treinado, para trocar dezenas provaveis de sair/entrar a partir de concursos encerrados;",
        "13. aprendizado walk-forward Top100, quando treinado, para ajustar o ranking dos 100 jogos concurso a concurso;",
        "14. vizinhanca do ultimo sorteio real, criando jogos por troca controlada de 2 a 6 dezenas para capturar transicoes proximas.",
        "",
        "## Top 100",
        "",
    ]
    for _, row in final_games.iterrows():
        lines.append(
            f"{int(row['rank_top100']):03d}. {row['nums']} | grupo={row['grupo_top']} | "
            f"score_top100={float(row['score_top100']):.6f} | score_base={float(row.get('score_final', 0.0)):.6f} | "
            f"score_refinado={float(row.get('score_top50_refinado', row.get('score_top100', 0.0))):.6f} | "
            f"comb_avancado={float(row.get('score_combinatorio_avancado', 0.0)):.2f} | "
            f"grafo={float(row.get('score_grafo_dezenas', 0.0)):.2f} | complemento={float(row.get('score_complemento_ausentes', 0.0)):.2f} | "
            f"geometria={float(row.get('score_geometria_volante', 0.0)):.2f} | falso_positivo={float(row.get('score_detector_falso_positivo', 0.0)):.2f}"
        )
    lines.extend(
        [
            "",
            "## Limite tecnico",
            "",
            f"A Lotofacil tem {TOTAL_COMBINATIONS} combinacoes possiveis de 15 dezenas. Este ranking aumenta disciplina e cobertura, mas nao garante que o resultado real esteja no Top 100.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_top100_prediction(
    concursos: pd.DataFrame,
    *,
    existing_candidates: pd.DataFrame | None,
    top_count: int,
    top_pool: int,
    max_overlap: int,
    draw_hour: int,
    draw_minute: int,
    exhaustive_limit: int | None,
    climate_features: pd.DataFrame | None,
    target_climate: Mapping[str, object] | None,
    weights: Mapping[str, float] | None,
    refinement_payload: Mapping[str, object] | None = None,
    repair_payload: Mapping[str, object] | None = None,
    top100_learning_payload: Mapping[str, object] | None = None,
    quick_mode: bool = False,
    prediction_csv_path: Path,
    report_path: Path,
    excel_path: Path,
) -> Top100Summary:
    if concursos.empty:
        raise ValueError("Historico local nao encontrado. Rode primeiro: python main.py --update")
    df = concursos.copy().sort_values("concurso").reset_index(drop=True)
    last_concurso = int(df.iloc[-1]["concurso"])
    target_context = build_target_context(df, draw_hour=draw_hour, draw_minute=draw_minute, target_climate=target_climate)
    resolved_weights = resolve_exhaustive_weights(weights)
    analysis_pool = _expanded_top_pool(int(top_count), int(top_pool))
    expected_weights = format_exhaustive_weights(resolved_weights)
    candidates = existing_candidates.copy() if existing_candidates is not None and not existing_candidates.empty else pd.DataFrame()
    valid_cached = False
    if not candidates.empty and {"nums", "score_final", "score_weights", "concurso_base_final", "contexto_data_proximo_concurso"}.issubset(candidates.columns):
        base = pd.to_numeric(candidates["concurso_base_final"], errors="coerce").max()
        valid_cached = bool(
            pd.notna(base)
            and int(base) == last_concurso
            and str(candidates["contexto_data_proximo_concurso"].iloc[0]) == target_context.data_proximo_concurso
            and str(candidates["score_weights"].iloc[0]) == expected_weights
            and len(candidates) >= int(analysis_pool)
        )
    if not valid_cached:
        candidates, _summary = build_exhaustive_candidates(
            df,
            top_games=max(int(analysis_pool), int(top_count)),
            draw_hour=draw_hour,
            draw_minute=draw_minute,
            limit_combinations=exhaustive_limit,
            weights=resolved_weights,
            climate_features=climate_features,
            target_climate=target_climate,
        )
    base_pool = candidates.head(int(analysis_pool)).copy()
    if quick_mode:
        hedge_pool = _build_coverage_hedge_candidates(
            df,
            base_pool["nums"].astype(str).tolist() if "nums" in base_pool.columns else [],
            top_count=int(top_count),
            target_rows=max(int(top_count) * 8, 800),
        )
        neighborhood_pool = _build_last_draw_neighborhood_candidates(
            df,
            list(base_pool["nums"].astype(str)) + (list(hedge_pool["nums"].astype(str)) if "nums" in hedge_pool.columns else []),
            top_count=int(top_count),
            repair_payload=repair_payload,
            target_rows=max(int(top_count) * 6, 600),
            quick_mode=True,
        )
        regime_break_pool = _build_regime_break_candidates(
            df,
            list(base_pool["nums"].astype(str))
            + (list(hedge_pool["nums"].astype(str)) if "nums" in hedge_pool.columns else [])
            + (list(neighborhood_pool["nums"].astype(str)) if "nums" in neighborhood_pool.columns else []),
            top_count=int(top_count),
            target_rows=max(int(top_count) * 14, 1400),
        )
        scored_pool = pd.concat([base_pool, hedge_pool, neighborhood_pool, regime_break_pool], ignore_index=True).drop_duplicates(subset=["nums"], keep="first")
    else:
        hedge_pool = _build_coverage_hedge_candidates(df, base_pool["nums"].astype(str).tolist() if "nums" in base_pool.columns else [], top_count=int(top_count))
        closure_pool = _build_closure_hedge_candidates(
            df,
            base_pool,
            list(base_pool["nums"].astype(str)) + (list(hedge_pool["nums"].astype(str)) if "nums" in hedge_pool.columns else []),
            top_count=int(top_count),
        )
        neighborhood_pool = _build_last_draw_neighborhood_candidates(
            df,
            list(base_pool["nums"].astype(str))
            + (list(hedge_pool["nums"].astype(str)) if "nums" in hedge_pool.columns else [])
            + (list(closure_pool["nums"].astype(str)) if "nums" in closure_pool.columns else []),
            top_count=int(top_count),
            repair_payload=repair_payload,
            quick_mode=False,
        )
        regime_break_pool = _build_regime_break_candidates(
            df,
            list(base_pool["nums"].astype(str))
            + (list(hedge_pool["nums"].astype(str)) if "nums" in hedge_pool.columns else [])
            + (list(closure_pool["nums"].astype(str)) if "nums" in closure_pool.columns else [])
            + (list(neighborhood_pool["nums"].astype(str)) if "nums" in neighborhood_pool.columns else []),
            top_count=int(top_count),
        )
        scored_pool = pd.concat([base_pool, hedge_pool, closure_pool, neighborhood_pool, regime_break_pool], ignore_index=True).drop_duplicates(subset=["nums"], keep="first")
    enriched = enrich_candidates_with_top100_scores(
        scored_pool,
        df,
        refinement_payload=refinement_payload,
        top100_learning_payload=top100_learning_payload,
    )
    preliminary_games = select_top100_portfolio(enriched, top_count=int(top_count), max_overlap=int(max_overlap))
    repair_pool = _build_top100_repair_swap_candidates(
        preliminary_games,
        repair_payload,
        list(scored_pool["nums"].astype(str)) + list(preliminary_games["nums"].astype(str)),
        top_count=int(top_count),
        quick_mode=quick_mode,
    )
    if not repair_pool.empty:
        repair_enriched = enrich_candidates_with_top100_scores(
            repair_pool,
            df,
            refinement_payload=refinement_payload,
            top100_learning_payload=top100_learning_payload,
        )
        enriched = pd.concat([enriched, repair_enriched], ignore_index=True).drop_duplicates(subset=["nums"], keep="first")
    final_games = select_top100_portfolio(enriched, top_count=int(top_count), max_overlap=int(max_overlap))
    generated_at = datetime.now().isoformat(timespec="seconds")
    final_games.insert(0, "generated_at", generated_at)
    final_games.insert(1, "concurso_alvo", last_concurso + 1)
    final_games.insert(2, "data_proximo_concurso", target_context.data_proximo_concurso)
    final_games["aviso"] = "Ranking estatistico; nao existe garantia de acerto em sorteios aleatorios."
    final_games = sanitize_dataframe_for_tabular_output(final_games)
    prediction_csv_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    excel_path.parent.mkdir(parents=True, exist_ok=True)
    final_games.to_csv(prediction_csv_path, index=False, encoding="utf-8-sig")
    summary = Top100Summary(
        concurso_alvo=last_concurso + 1,
        generated_at=generated_at,
        top_count=int(top_count),
        top_pool=int(analysis_pool),
        selected_rows=int(len(final_games)),
        data_proximo_concurso=target_context.data_proximo_concurso,
        prediction_csv_path=str(prediction_csv_path),
        report_path=str(report_path),
        excel_path=str(excel_path),
    )
    report_path.write_text(
        _build_report(
            final_games,
            summary=summary,
            target_context=target_context,
            weights=resolved_weights,
            refinement_payload=refinement_payload,
            top100_learning_payload=top100_learning_payload,
        ),
        encoding="utf-8",
    )
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        final_games.to_excel(writer, index=False, sheet_name="top100")
        final_games.head(50).to_excel(writer, index=False, sheet_name="top50")
        final_games.head(10).to_excel(writer, index=False, sheet_name="top10")
    return summary


def _actual_candidate_row(
    train_df: pd.DataFrame,
    target_row: pd.Series,
    *,
    climate_features: pd.DataFrame | None,
    draw_hour: int,
    draw_minute: int,
    weights: Mapping[str, float],
) -> pd.DataFrame:
    actual = _nums_from_row(target_row)
    scored = _score_candidate_table(
        train_df=train_df,
        target_row=target_row,
        candidates=[actual],
        climate_features=climate_features,
        draw_hour=draw_hour,
        draw_minute=draw_minute,
    )
    scored = _apply_weights(scored, weights, column="score_final")
    scored["source_model"] = "gabarito_diagnostico_top100"
    scored["metodo"] = "gabarito_diagnostico_top100"
    return scored


def run_top100_backtest(
    concursos: pd.DataFrame,
    *,
    climate_features: pd.DataFrame | None,
    n_eval: int,
    min_history: int,
    top_count: int,
    top_pool: int,
    max_overlap: int,
    draw_hour: int,
    draw_minute: int,
    exhaustive_limit: int | None,
    weights: Mapping[str, float] | None,
    refinement_payload: Mapping[str, object] | None = None,
    repair_payload: Mapping[str, object] | None = None,
    top100_learning_payload: Mapping[str, object] | None = None,
    results_csv_path: Path,
    summary_csv_path: Path,
    excel_path: Path,
) -> Top100BacktestSummary:
    if concursos.empty:
        raise ValueError("Historico local nao encontrado. Rode primeiro: python main.py --update")
    df = concursos.copy().sort_values("concurso").reset_index(drop=True)
    if len(df) <= int(min_history):
        raise ValueError("Historico insuficiente para backtest Top 100.")
    resolved_weights = resolve_exhaustive_weights(weights)
    analysis_pool = _expanded_top_pool(int(top_count), int(top_pool))
    start_idx = max(int(min_history), len(df) - int(n_eval))
    rows: List[Dict[str, object]] = []
    for idx in range(start_idx, len(df)):
        train_df = df.iloc[:idx].copy()
        target_row = df.iloc[idx]
        actual_nums = _nums_from_row(target_row)
        actual_text = _format_nums(actual_nums)
        target_climate = None
        if climate_features is not None and not climate_features.empty and "concurso" in climate_features.columns:
            climate_df = climate_features.copy()
            climate_df["concurso"] = pd.to_numeric(climate_df["concurso"], errors="coerce")
            match = climate_df[climate_df["concurso"] == int(target_row["concurso"])]
            target_climate = match.iloc[0].to_dict() if not match.empty else None
        candidates, _summary = build_exhaustive_candidates(
            train_df,
            top_games=max(int(analysis_pool), int(top_count)),
            draw_hour=draw_hour,
            draw_minute=draw_minute,
            limit_combinations=exhaustive_limit,
            weights=resolved_weights,
            climate_features=climate_features,
            target_climate=target_climate,
        )
        base_pool = candidates.head(int(analysis_pool)).copy()
        hedge_pool = _build_coverage_hedge_candidates(
            train_df,
            base_pool["nums"].astype(str).tolist() if "nums" in base_pool.columns else [],
            top_count=int(top_count),
        )
        closure_pool = _build_closure_hedge_candidates(
            train_df,
            base_pool,
            list(base_pool["nums"].astype(str)) + (list(hedge_pool["nums"].astype(str)) if "nums" in hedge_pool.columns else []),
            top_count=int(top_count),
        )
        neighborhood_pool = _build_last_draw_neighborhood_candidates(
            train_df,
            list(base_pool["nums"].astype(str))
            + (list(hedge_pool["nums"].astype(str)) if "nums" in hedge_pool.columns else [])
            + (list(closure_pool["nums"].astype(str)) if "nums" in closure_pool.columns else []),
            top_count=int(top_count),
            repair_payload=repair_payload,
            quick_mode=False,
        )
        scored_pool = pd.concat([base_pool, hedge_pool, closure_pool, neighborhood_pool], ignore_index=True).drop_duplicates(subset=["nums"], keep="first")
        enriched = enrich_candidates_with_top100_scores(
            scored_pool,
            train_df,
            refinement_payload=refinement_payload,
            top100_learning_payload=top100_learning_payload,
        )
        selected = select_top100_portfolio(enriched, top_count=int(top_count), max_overlap=int(max_overlap))
        selected_nums = set(str(value) for value in selected["nums"].tolist())
        actual_row = _actual_candidate_row(
            train_df,
            target_row,
            climate_features=climate_features,
            draw_hour=draw_hour,
            draw_minute=draw_minute,
            weights=resolved_weights,
        )
        diagnostic_pool = pd.concat([enriched, actual_row], ignore_index=True)
        diagnostic_ranked = enrich_candidates_with_top100_scores(
            diagnostic_pool,
            train_df,
            refinement_payload=refinement_payload,
            top100_learning_payload=top100_learning_payload,
        ).sort_values(
            ["score_top100", "score_final", "nums"], ascending=[False, False, True]
        ).reset_index(drop=True)
        matches = diagnostic_ranked.index[diagnostic_ranked["nums"] == actual_text].tolist()
        rank_diag = int(matches[0] + 1) if matches else 0
        rows.append(
            {
                "concurso": int(target_row["concurso"]),
                "data_sorteio": str(target_row["data_sorteio"]),
                "jogo_real": actual_text,
                "hit_top10": int(actual_text in set(str(v) for v in selected.head(10)["nums"].tolist())),
                "hit_top50": int(actual_text in set(str(v) for v in selected.head(50)["nums"].tolist())),
                "hit_top100": int(actual_text in selected_nums),
                "rank_diagnostico_com_gabarito": int(rank_diag),
                "top_count": int(top_count),
                "top_pool": int(analysis_pool),
                "exhaustive_limit": int(exhaustive_limit) if exhaustive_limit is not None else "",
            }
        )
    results = pd.DataFrame(rows)
    total = max(1, len(results))
    summary_rows = [
        {"metrica": "concursos_avaliados", "valor": int(len(results))},
        {"metrica": "hit_top10", "valor": int(results["hit_top10"].sum()) if not results.empty else 0},
        {"metrica": "hit_top50", "valor": int(results["hit_top50"].sum()) if not results.empty else 0},
        {"metrica": "hit_top100", "valor": int(results["hit_top100"].sum()) if not results.empty else 0},
        {"metrica": "taxa_top10", "valor": round(float(results["hit_top10"].sum()) / total * 100.0, 6) if not results.empty else 0.0},
        {"metrica": "taxa_top50", "valor": round(float(results["hit_top50"].sum()) / total * 100.0, 6) if not results.empty else 0.0},
        {"metrica": "taxa_top100", "valor": round(float(results["hit_top100"].sum()) / total * 100.0, 6) if not results.empty else 0.0},
        {"metrica": "rank_diagnostico_medio", "valor": round(float(pd.to_numeric(results["rank_diagnostico_com_gabarito"], errors="coerce").mean()), 6) if not results.empty else 0.0},
        {"metrica": "observacao", "valor": "hits_topN medem se a sequencia real apareceu no ranking gerado sem gabarito; rank_diagnostico injeta o gabarito apenas para medir capacidade de score."},
    ]
    summary = pd.DataFrame(summary_rows)
    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    excel_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_csv_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_csv_path, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        results.to_excel(writer, index=False, sheet_name="resultados")
        summary.to_excel(writer, index=False, sheet_name="resumo")
    return Top100BacktestSummary(
        concursos_avaliados=int(len(results)),
        top_count=int(top_count),
        top_pool=int(analysis_pool),
        hit_top10=int(results["hit_top10"].sum()) if not results.empty else 0,
        hit_top50=int(results["hit_top50"].sum()) if not results.empty else 0,
        hit_top100=int(results["hit_top100"].sum()) if not results.empty else 0,
        taxa_top10=round(float(results["hit_top10"].sum()) / total * 100.0, 6) if not results.empty else 0.0,
        taxa_top50=round(float(results["hit_top50"].sum()) / total * 100.0, 6) if not results.empty else 0.0,
        taxa_top100=round(float(results["hit_top100"].sum()) / total * 100.0, 6) if not results.empty else 0.0,
        rank_diagnostico_medio=round(float(pd.to_numeric(results["rank_diagnostico_com_gabarito"], errors="coerce").mean()), 6) if not results.empty else 0.0,
        results_csv_path=str(results_csv_path),
        summary_csv_path=str(summary_csv_path),
        excel_path=str(excel_path),
    )
