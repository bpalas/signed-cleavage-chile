from __future__ import annotations
import json
import os

import pandas as pd
from google import genai

from signed_cleavage.swarm.archive import Archive
from signed_cleavage.swarm.config import Config
from signed_cleavage.swarm.extractor import run_extraction
from signed_cleavage.swarm.rubric import compute_metrics, load_union_map
from signed_cleavage.swarm.splits import load_splits
from signed_cleavage.paths import GOLD_V5_DATA, SWARM_RESULTS

GOLD_ARTICLES = GOLD_V5_DATA / "pilot_gold_articles.parquet"
GOLD_PARQUET = GOLD_V5_DATA / "pilot_gold_final.parquet"

_DIAGNOSE_PROMPT = """\
Eres un diagnosticador de errores de extracción de relaciones políticas.

Falsos positivos (relaciones emitidas que NO están en el gold):
{fps}

Falsos negativos (relaciones en el gold que NO fueron emitidas):
{fns}

Identifica 3-5 causas concretas y agrupadas de error.
Ejemplo válido: "El modelo confunde 'distances_from' con 'attacks' cuando el agente no es sujeto gramatical explícito."
Responde SOLO con una lista numerada de causas, sin introducción ni cierre.
"""

_PROPOSE_PROMPT = """\
Eres un optimizador de configuraciones de extracción de relaciones políticas.

Diagnóstico de errores:
{diagnosis}

Config actual (JSON):
{config_json}

Propone UN SOLO cambio pequeño al config que ataque la causa de error más importante.
Reglas:
- Modifica solo lo necesario: un párrafo del prompt, un few-shot, o el flag de arquitectura.
- No reescribas todo el prompt. Haz un diff mínimo.
- Arquitecturas válidas: "one_pass" | "given_entities"
- Devuelve ÚNICAMENTE el JSON del nuevo config completo, sin markdown ni explicaciones.
"""


def should_stop(
    archive: Archive,
    iteration: int,
    max_iter: int,
    target_score: float,
    budget_tokens: int,
) -> bool:
    if iteration >= max_iter:
        return True
    if archive._history and archive._history[-1]["score"] >= target_score:
        return True
    if archive.total_tokens() >= budget_tokens:
        return True
    if archive.is_plateau(window=5, min_delta=0.005):
        return True
    return False


def apply_proposed_config(current: Config, proposed_json: str) -> Config:
    """Parsea el JSON propuesto por el proponente. Si falla → devuelve el actual."""
    try:
        data = json.loads(proposed_json.strip())
        return Config(**data)
    except Exception:
        return current


def _diagnose(fps: list[str], fns: list[str], client: genai.Client) -> str:
    prompt = _DIAGNOSE_PROMPT.format(
        fps="\n".join(fps[:20]) or "(ninguno)",
        fns="\n".join(fns[:20]) or "(ninguno)",
    )
    try:
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        return resp.text or ""
    except Exception:
        return "(diagnóstico no disponible)"


def _propose(diagnosis: str, config: Config, client: genai.Client) -> str:
    prompt = _PROPOSE_PROMPT.format(
        diagnosis=diagnosis,
        config_json=config.to_json(),
    )
    try:
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        return resp.text or ""
    except Exception:
        return config.to_json()


def _format_errors(
    predictions: list[dict],
    gold_df: pd.DataFrame,
    union_map: dict,
) -> tuple[list[str], list[str]]:
    """Extrae descripciones legibles de FP y FN para el diagnosticador."""
    from signed_cleavage.swarm.rubric import match_entity

    fps: list[str] = []
    fns: list[str] = []
    pred_map = {p["article_id"]: p for p in predictions}

    for art_id, pred in pred_map.items():
        union = union_map.get(art_id, {})
        gold_rels = gold_df[gold_df["article_id"] == art_id]
        gold_pairs = {(r.u_from, r.u_to) for r in gold_rels.itertuples()}
        matched_pairs: set[tuple] = set()

        for rel in pred.get("relations", []):
            fu, _ = match_entity(rel["from_entity"], union)
            tu, _ = match_entity(rel["to_entity"], union)
            pair = (fu, tu) if fu and tu else None
            if pair and pair in gold_pairs:
                matched_pairs.add(pair)
            elif fu and tu:
                fps.append(
                    f"{rel['from_entity']} →{rel['act_type']}→ {rel['to_entity']} "
                    f"[{rel.get('polarity', '?')}] ({art_id[:8]})"
                )

        for pair in gold_pairs - matched_pairs:
            gold_row = gold_df[
                (gold_df["article_id"] == art_id)
                & (gold_df["u_from"] == pair[0])
                & (gold_df["u_to"] == pair[1])
            ]
            if not gold_row.empty:
                r = gold_row.iloc[0]
                fns.append(
                    f"{pair[0]} →{r['act_type']}→ {pair[1]} [{r['polarity']}] ({art_id[:8]})"
                )

    return fps, fns


def run_loop(
    max_iter: int = 80,
    budget_usd: float = 8.0,
    target_score: float = 0.85,
    goodhart_check_every: int = 5,
    verbose: bool = True,
) -> Config:
    """Corre el loop completo. Retorna el mejor Config encontrado."""
    archive_path = SWARM_RESULTS / "history.jsonl"
    best_path = SWARM_RESULTS / "best_config.json"

    articles_df = pd.read_parquet(GOLD_ARTICLES)
    gold_df = pd.read_parquet(GOLD_PARQUET)
    splits = load_splits()

    eval_ids = splits["eval"]
    test_ids = splits["test"]

    eval_union_map = load_union_map(eval_ids)
    test_union_map = load_union_map(test_ids)

    # $0.15/1M tokens (conservative estimate for Flash 2.0)
    budget_tokens = int(budget_usd / 0.15 * 1_000_000)

    archive = Archive(archive_path)
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", ""))
    current_config = Config.from_seed()

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Swarm Optimizer — Loop A")
        print(f"  max_iter={max_iter}  budget=${budget_usd}  target={target_score}")
        print(f"  eval={len(eval_ids)} artículos  test={len(test_ids)} artículos")
        print(f"{'='*60}\n")

    for iteration in range(max_iter):
        if verbose:
            print(f"\n[iter {iteration}] Verificando config actual...")

        # 1 Verificar
        preds, tokens = run_extraction(
            eval_ids, articles_df, gold_df, eval_union_map, current_config
        )
        metrics = compute_metrics(preds, eval_ids, gold_df, eval_union_map)
        metrics["tokens"] = tokens
        score = current_config.score(metrics)
        archive.record(iteration, current_config, score, metrics)

        if verbose:
            print(
                f"  score={score:.4f}  F1_rel={metrics['F1_rel']:.3f}  "
                f"Pol={metrics['Polarity_acc']:.3f}  tokens={tokens}"
            )

        # Guarda de Goodhart cada N iteraciones
        if iteration > 0 and iteration % goodhart_check_every == 0:
            test_preds, _ = run_extraction(
                test_ids, articles_df, gold_df, test_union_map, current_config
            )
            test_metrics = compute_metrics(test_preds, test_ids, gold_df, test_union_map)
            test_score = current_config.score(test_metrics)
            gap = score - test_score
            if gap > 0.10:
                import sys
                print(
                    f"  [GOODHART WARNING] eval={score:.4f}  test={test_score:.4f}  gap={gap:.4f}",
                    file=sys.stderr,
                )
            elif verbose:
                print(f"  [TEST] score={test_score:.4f}  gap={gap:.4f}")

        if should_stop(archive, iteration, max_iter, target_score, budget_tokens):
            if verbose:
                print(f"\n  STOP en iter {iteration}")
            break

        # 2 Diagnosticar
        fps, fns = _format_errors(preds, gold_df, eval_union_map)
        diagnosis = _diagnose(fps, fns, client)
        if verbose:
            print(f"  Diagnostico: {diagnosis[:120]}...")

        # 3 Proponer
        proposed_json = _propose(diagnosis, current_config, client)
        proposed_config = apply_proposed_config(current_config, proposed_json)

        # 4 Re-verificar
        preds2, tokens2 = run_extraction(
            eval_ids, articles_df, gold_df, eval_union_map, proposed_config
        )
        metrics2 = compute_metrics(preds2, eval_ids, gold_df, eval_union_map)
        metrics2["tokens"] = tokens2
        score2 = proposed_config.score(metrics2)
        archive.record(iteration, proposed_config, score2, metrics2)

        # 5 Seleccionar (elitista)
        if score2 - score > 0.01:
            current_config = proposed_config
            if verbose:
                print(f"  ACEPTA config nuevo: {score:.4f} -> {score2:.4f}")
        else:
            if verbose:
                print(f"  RECHAZA ({score2:.4f} <= {score:.4f} + 0.01)")

    best_cfg, best_score = archive.best()
    best_path.parent.mkdir(parents=True, exist_ok=True)
    best_path.write_text(best_cfg.to_json(), encoding="utf-8")

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Mejor config: score={best_score:.4f}")
        print(f"  Guardado en: {best_path}")
        print(f"{'='*60}\n")

    return best_cfg
