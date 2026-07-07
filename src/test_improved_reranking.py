#!/usr/bin/env python
"""
改良されたLLM再ランキングの効果を検証するためのテストスクリプト
"""

import json
import os
import logging
import argparse
import hashlib
import time
import statistics as stats
from typing import List, Dict, Any, Optional
import numpy as np
from beam_search_viseme import BeamSearchVisemeProcessor
from llm_reranking import LLMReranker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# スクリプトの場所を取得
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def test_reranking(
    test_sentences,
    mapping_file,
    alpha: float = 0.5,
    output_dir: Optional[str] = None,
    use_cache: bool = True,
    top_k: int = 5,
    use_rrf: bool = False,
    nbest_file: Optional[str] = None,
    min_len: Optional[int] = None,
    max_len: Optional[int] = None,
    gate_max_len: Optional[int] = 12,
    disable_gate: bool = False,
    kenlm_model: Optional[str] = None,
    kenlm_lambda: float = 0.0,
    kenlm_lang: str = 'en',
    rrf_k: int = 50,
    mode: Optional[str] = None,
    beta: float = 1.0,
    gamma: float = 1.0,
    system_name: Optional[str] = None,
    out_path: Optional[str] = None,
    len_pen_sweep: Optional[List[float]] = None,
    decoder: str = "beam",
    exact_topk_K_eval: Optional[int] = None,
    exact_topk_K_cap: int = 20000,
    exact_topk_max_candidates_per_word: int = 200,
    profile_out: Optional[str] = None,
    skip_legacy_results: bool = False,
    llm_model: str = "gpt-4o",
    prompt_mode: str = "full",
    cache_file: Optional[str] = None,
) -> Dict[str, Any]:
    """
    LLM再ランキングのテストを実行
    
    Args:
        test_sentences: テスト対象の文のリスト
        mapping_file: 使用するマッピングファイルのパス
        alpha: N-gramとLLMのスコア重み付けパラメータ
        output_dir: 結果を保存するディレクトリ
        use_cache: キャッシュを使用するか
    """
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # ビームサーチプロセッサを初期化
    processor = BeamSearchVisemeProcessor(
        beam_width=30,
        mapping_file=mapping_file,
        use_enron=True,
        decode_mode=decoder,
        exact_topk_K_eval=exact_topk_K_eval,
        exact_topk_K_cap=exact_topk_K_cap,
        exact_topk_max_candidates_per_word=exact_topk_max_candidates_per_word,
    )
    
    # LLM再ランカーを初期化（LLM不要のモードでも動くように APIキー必須を緩める）
    cache_path = cache_file or "llm_cache.json"
    if use_cache:
        reranker = LLMReranker(require_api_key=False, model=llm_model, prompt_mode=prompt_mode, cache_file=cache_path)
    else:
        import time as _time
        import tempfile
        if cache_file:
            cache_path = cache_file
        else:
            cache_path = os.path.join(tempfile.gettempdir(), f"temp_cache_{int(_time.time())}.json")
        reranker = LLMReranker(cache_file=cache_path, require_api_key=False, model=llm_model, prompt_mode=prompt_mode)
        logger.info("キャッシュを無効化しました（一時ファイル使用）")
    reranker.reset_stats()
    # KenLM読み込み（任意）
    if kenlm_model:
        try:
            reranker.load_kenlm(kenlm_model, phonemizer_lang=kenlm_lang)
        except Exception as e:
            logger.error(f"KenLM読み込み失敗: {e}")
    
    # 結果を格納
    results = []
    systems_items: List[Dict[str, Any]] = []
    # Audit-friendly counters (for ablations / cost trade-off notes)
    # - gate_open_n: utterances where the length gate allows LLM/RRF
    # - llm_apply_n: utterances where an LLM-dependent step is actually attempted (upper bound; may be served from cache)
    gate_open_n = 0
    gate_closed_n = 0
    llm_apply_n = 0
    # KenLM audit counters (only meaningful for KenLM-dependent modes)
    # - kenlm_apply_n: utterances where KenLM scores were actually used
    # - kenlm_drop_n: utterances where KenLM was expected but scoring failed/returned None
    kenlm_apply_n = 0
    kenlm_drop_n = 0
    profile_rows: List[Dict[str, Any]] = []
    default_mode = mode
    if default_mode is None:
        default_mode = "rrf" if use_rrf else "linear"
    
    # n-bestファイルから候補を読む場合
    nbest_records = None
    nbest_by_uid: Dict[str, Any] = {}
    if nbest_file and os.path.exists(nbest_file):
        with open(nbest_file, 'r') as f:
            nbest_records = json.load(f)
        # 構造: [{uid, source, original, candidates:[{text,score},...]}, ...]
        for rec in nbest_records:
            uid = rec.get("uid")
            if uid is None:
                raise SystemExit(f"nbest record missing uid in {nbest_file}")
            nbest_by_uid[str(uid)] = rec

    for i, item in enumerate(test_sentences):
        uid = item['uid']
        source = item['source']
        sentence = item['text']
        logger.info(f"テスト {i+1}/{len(test_sentences)}: {sentence}")

        t_utt0 = time.perf_counter()
        ms_beam = 0.0
        # 長さゲート（適用対象の選別）
        tokens = sentence.lower().split()
        # gating semantics (auditable):
        # disable_gate => always apply LLM/RRF; otherwise use inclusive range check
        eff_min = min_len
        eff_max = max_len if max_len is not None else gate_max_len
        if disable_gate:
            gate_open = True
        else:
            gate_open = True
            if eff_min is not None and len(tokens) < eff_min:
                gate_open = False
            if eff_max is not None and len(tokens) > eff_max:
                gate_open = False

        if gate_open:
            gate_open_n += 1
        else:
            gate_closed_n += 1

        # 1. 候補生成（n-best既存があればそれを使用）
        if nbest_records is not None:
            rec = nbest_by_uid.get(uid)
            if rec:
                beam_results = [(c['text'], c.get('score', 0.0)) for c in rec.get('candidates', [])]
            else:
                raise SystemExit(f"nbest record for uid {uid} not found")
        else:
            t_beam0 = time.perf_counter()
            beam_results = processor.process_sentence(sentence)
            ms_beam = (time.perf_counter() - t_beam0) * 1000.0
        
        # 最上位の候補を取得
        best_beam_match = beam_results[0][0] if beam_results else ""
        best_beam_score = beam_results[0][1] if beam_results else 0.0
        
        # 単語単位の一致率を計算（ビームサーチのみ）
        original_words = sentence.lower().split()
        beam_match_words = best_beam_match.lower().split()
        
        # 共通の単語数を計算
        common_beam_words = sum(1 for w in beam_match_words if w in original_words)
        
        # 一致率を計算
        beam_match_ratio = (common_beam_words / len(original_words)) * 100 if original_words else 0.0
        
        # 2. スコアリングに使う候補を制限
        top_candidates = beam_results[:top_k] if len(beam_results) >= top_k else beam_results

        def calc_llm_rerank(cands):
            if not gate_open:
                return cands
            return reranker.rerank_candidates(cands, top_k=top_k)

        def calc_lm_scores(texts: List[str]):
            if kenlm_model:
                return reranker.get_lm_avg_logp_list(texts)
            return None

        # モード別の最終ランキング
        selected_mode = default_mode

        t_rank0 = time.perf_counter()
        if selected_mode == "beam":
            final_results = sorted(top_candidates, key=lambda x: x[1], reverse=True)
        elif selected_mode == "llm_only":
            if gate_open:
                llm_apply_n += 1
            reranked = calc_llm_rerank(top_candidates)
            final_results = reranked if gate_open else top_candidates
        elif selected_mode == "kenlm_only":
            lm_scores = calc_lm_scores([c[0] for c in top_candidates])
            if lm_scores is None:
                final_results = top_candidates
            else:
                final_results = sorted(
                    [(t, s) for (t, _), s in zip(top_candidates, lm_scores)],
                    key=lambda x: x[1],
                    reverse=True,
                )
        elif selected_mode == "score_fusion":
            # score_fusion: if gamma==0, we avoid LLM calls and only use (beam + beta*KenLM).
            # if gamma>0, we use LLM reranker scores and z-normalize per utterance.
            if (not gate_open) or (gamma == 0.0):
                base_list = top_candidates
                texts = [c[0] for c in base_list]
                beam_scores = np.array([c[1] for c in base_list], dtype=float)
                lm_scores = calc_lm_scores(texts) or [0.0] * len(texts)
                z_llm = np.zeros_like(beam_scores)
            else:
                # LLM-dependent branch
                llm_apply_n += 1
                reranked = calc_llm_rerank(top_candidates)
                texts = [c[0] for c in reranked]
                lm_scores = calc_lm_scores(texts) or [0.0] * len(texts)
                beam_scores = np.array([c[1] for c in reranked], dtype=float)
                llm_scores = np.array([c[2] for c in reranked], dtype=float)
                if len(llm_scores) > 1 and np.std(llm_scores) > 1e-8:
                    z_llm = (llm_scores - np.mean(llm_scores)) / np.std(llm_scores)
                else:
                    z_llm = np.zeros_like(llm_scores)

            fused = []
            for t, b_s, lm_s, z_s in zip(texts, beam_scores, lm_scores, z_llm):
                fused.append((t, float(b_s + beta * lm_s + gamma * z_s)))
            final_results = sorted(fused, key=lambda x: x[1], reverse=True)
        elif selected_mode == "rrf":
            if gate_open:
                llm_apply_n += 1
            reranked = calc_llm_rerank(top_candidates)
            if not gate_open:
                final_results = top_candidates
            else:
                weights = {'beam': 1.0, 'llm': 1.0, 'lm': 0.0}
                final_results = reranker.combine_scores_rrf(reranked, k=rrf_k, lm_scores=None, weights=weights)
        elif selected_mode == "rrf_kenlm":
            # Audit: rrf_kenlm must have a KenLM model configured.
            if not kenlm_model:
                raise SystemExit("ERROR: mode=rrf_kenlm requires --kenlm_model (fail-fast for auditability)")
            if gate_open:
                llm_apply_n += 1
            reranked = calc_llm_rerank(top_candidates)
            if not gate_open:
                final_results = top_candidates
            else:
                texts = [c[0] for c in reranked]
                try:
                    lm_scores = calc_lm_scores(texts)
                except Exception as e:
                    kenlm_drop_n += 1
                    raise SystemExit(f"ERROR: KenLM scoring failed in rrf_kenlm (uid={uid}): {e}")
                if lm_scores is None:
                    kenlm_drop_n += 1
                    raise SystemExit(f"ERROR: KenLM scores are None in rrf_kenlm (uid={uid}). Check --kenlm_model and LM loading.")
                kenlm_apply_n += 1
                weights = {'beam': 1.0, 'llm': 1.0, 'lm': float(kenlm_lambda)}
                final_results = reranker.combine_scores_rrf(reranked, k=rrf_k, lm_scores=lm_scores, weights=weights)
        elif selected_mode == "linear":
            if gate_open:
                llm_apply_n += 1
            reranked = calc_llm_rerank(top_candidates)
            if not gate_open:
                final_results = top_candidates
            else:
                final_results = reranker.combine_scores(reranked, alpha)
        else:
            raise SystemExit(f"Unknown mode: {selected_mode}")
        ms_rank = (time.perf_counter() - t_rank0) * 1000.0
        ms_total = (time.perf_counter() - t_utt0) * 1000.0
        
        # 最上位の候補を取得
        best_llm_match = final_results[0][0] if final_results else ""
        best_llm_score = final_results[0][1] if final_results else 0.0
        
        # 単語単位の一致率を計算（LLM再ランキング後）
        llm_match_words = best_llm_match.lower().split()
        common_llm_words = sum(1 for w in llm_match_words if w in original_words)
        llm_match_ratio = (common_llm_words / len(original_words)) * 100 if original_words else 0.0
        
        # 3. 結果を保存
        result = {
            "uid": uid,
            "source": source,
            "original": sentence,
            "beam_search": {
                "best_match": best_beam_match,
                "score": best_beam_score,
                "match_ratio": beam_match_ratio
            },
            "llm_reranking": {
                "best_match": best_llm_match,
                "score": best_llm_score,
                "match_ratio": llm_match_ratio
            },
            "improvement": llm_match_ratio - beam_match_ratio
        }
        
        results.append(result)
        systems_items.append({
            "uid": uid,
            "source": source,
            "original": sentence,
            "hyp": best_llm_match
        })
        if profile_out is not None:
            profile_rows.append({
                "uid": uid,
                "gate_open": gate_open,
                "ms_beam": ms_beam,
                "ms_rank": ms_rank,
                "ms_total": ms_total,
            })
        
        # 結果をログに出力
        logger.info(f"ビームサーチのみ: {best_beam_match}")
        logger.info(f"一致率: {beam_match_ratio:.2f}%")
        logger.info(f"LLM再ランキング後: {best_llm_match}")
        logger.info(f"一致率: {llm_match_ratio:.2f}%")
        logger.info(f"改善: {result['improvement']:.2f}%")
        logger.info("-" * 80)
    
    # 平均改善率を計算
    avg_improvement = sum(r["improvement"] for r in results) / len(results) if results else 0.0
    logger.info(f"平均改善率: {avg_improvement:.2f}%")
    
    # 結果を保存（従来形式）
    if output_dir and not skip_legacy_results:
        mapping_name = os.path.basename(mapping_file).split('.')[0]
        results_file = os.path.join(output_dir, f"reranking_test_{mapping_name}.json")
        with open(results_file, 'w') as f:
            json.dump({
                "results": results,
                "avg_improvement": avg_improvement,
                "alpha": alpha
            }, f, indent=2)
        logger.info(f"結果を保存しました: {results_file}")

    # systems形式で保存（CI・表用）
    def _p50(vals: List[float]) -> float:
        return float(stats.median(vals)) if vals else 0.0

    def _p95(vals: List[float]) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        idx = int(0.95 * (len(s) - 1))
        return float(s[idx])

    timing_summary = None
    if profile_rows:
        timing_summary = {
            "n": len(profile_rows),
            "ms_beam": {"p50": _p50([r["ms_beam"] for r in profile_rows]), "p95": _p95([r["ms_beam"] for r in profile_rows])},
            "ms_rank": {"p50": _p50([r["ms_rank"] for r in profile_rows]), "p95": _p95([r["ms_rank"] for r in profile_rows])},
            "ms_total": {"p50": _p50([r["ms_total"] for r in profile_rows]), "p95": _p95([r["ms_total"] for r in profile_rows])},
            "llm_cache_hits": reranker.stats.get("llm_cache_hits", 0),
            "llm_cache_misses": reranker.stats.get("llm_cache_misses", 0),
            "llm_api_ms": {
                "p50": _p50(reranker.stats.get("llm_api_ms", [])),
                "p95": _p95(reranker.stats.get("llm_api_ms", [])),
                "n": len(reranker.stats.get("llm_api_ms", [])),
            },
            "llm_total_tokens": int(sum(reranker.stats.get("llm_total_tokens", []))),
            "use_cache": use_cache,
            "live_beam": nbest_file is None,
        }

    if profile_out:
        os.makedirs(os.path.dirname(profile_out) or ".", exist_ok=True)
        with open(profile_out, "w") as f:
            json.dump({"summary": timing_summary, "rows": profile_rows, "llm_stats": reranker.stats}, f, indent=2)
        logger.info(f"profile saved: {profile_out}")

    if out_path:
        sys_name = system_name or default_mode or "system"
        payload = {
            "meta": {
                "mapping_path": os.path.abspath(mapping_file),
                "nbest_path": os.path.abspath(nbest_file) if nbest_file else None,
                "mode": selected_mode,
                "topk": top_k,
                "alpha": alpha,
                "beta": beta,
                "gamma": gamma,
                "rrf_k": rrf_k,
                "kenlm_model": os.path.abspath(kenlm_model) if kenlm_model else None,
                "kenlm_lambda": kenlm_lambda,
                "gate_max_len": gate_max_len,
                "disable_gate": disable_gate,
                "len_pen_sweep": len_pen_sweep,
                "gate_open_n": gate_open_n,
                "gate_closed_n": gate_closed_n,
                "llm_apply_n": llm_apply_n,
                "kenlm_apply_n": kenlm_apply_n,
                "kenlm_drop_n": kenlm_drop_n,
                "timing_summary": timing_summary,
            },
            "systems": {
                sys_name: systems_items
            }
        }
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, 'w') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        logger.info(f"systems JSON saved: {out_path} (system={sys_name}, n={len(systems_items)})")
    
    return {
        "results": results,
        "avg_improvement": avg_improvement,
        "system_items": systems_items,
        "mode": selected_mode,
        "system_name": system_name,
    }

def main():
    # コマンドライン引数のパース
    parser = argparse.ArgumentParser(description="改良されたLLM再ランキングのテスト")
    parser.add_argument("--num_sentences", type=int, default=5, 
                       help="テストする文の数（デフォルト: 5）")
    parser.add_argument("--mapping_file", type=str,
                       default=os.path.join(SCRIPT_DIR, "mappings", "best_mapping.json"),
                       help="使用するマッピングファイル")
    parser.add_argument("--alpha", type=float, default=0.2,
                       help="N-gramとLLMのスコア重み付け（デフォルト: 0.2）")
    parser.add_argument("--test_sentences_file", type=str,
                       default=os.path.join(SCRIPT_DIR, "enron_models", "enron_test_sentences.json"),
                       help="テスト文ファイル（uid/source/text必須のリスト）")
    parser.add_argument("--no_cache", action="store_true",
                       help="キャッシュを使用しない（常に新しいLLMの結果を取得）")
    parser.add_argument("--topk", type=int, default=5, help="LLM再ランクに渡す候補数")
    parser.add_argument("--rrf", action="store_true", help="RRFでスコア融合を行う")
    parser.add_argument("--nbest_file", type=str, default=None, help="結合済みn-best候補のJSONファイル")
    parser.add_argument("--min_len", type=int, default=None, help="LLM再ランク適用の最小トークン数")
    parser.add_argument("--max_len", type=int, default=None, help="LLM再ランク適用の最大トークン数")
    parser.add_argument("--gate_max_len", type=int, default=12, help="LLM適用の最大トークン数（ゲートON時）")
    parser.add_argument("--disable_gate", action="store_true", help="長さゲートを無効化し全件でLLM/RRFを適用")
    parser.add_argument("--kenlm_model", type=str, default=None, help="KenLM .klm もしくは .arpa のパス")
    parser.add_argument("--kenlm_lambda", type=float, default=0.0, help="RRFでのLM重みλ")
    parser.add_argument("--kenlm_lang", type=str, default='en', help="phonemizer言語コード")
    parser.add_argument("--rrf_k", type=int, default=60, help="RRFのk定数")
    parser.add_argument("--mode", type=str, default=None,
                       choices=["beam", "llm_only", "kenlm_only", "score_fusion", "rrf", "rrf_kenlm"],
                       help="再ランクモード。未指定なら従来フラグ互換動作")
    parser.add_argument("--beta", type=float, default=1.0, help="score_fusionのKenLM重み")
    parser.add_argument("--gamma", type=float, default=1.0, help="score_fusionのLLM(z)重み")
    parser.add_argument("--system_name", type=str, default=None, help="systems JSON に記録するシステム名")
    parser.add_argument("--out", type=str, default=None, help="systems形式のJSON出力先 (reports/runs用)")
    parser.add_argument("--len_pen_sweep", type=str, default=None, help="len_pen値のカンマ区切り（メタ情報用）")
    parser.add_argument("--decoder", type=str, default="beam", choices=["beam", "exact_topk"],
                       help="Decoder mode (only used when --nbest_file is not provided)")
    parser.add_argument("--exact_topk_K_eval", type=int, default=None,
                       help="K_eval for exact_topk (default: use beam width)")
    parser.add_argument("--exact_topk_K_cap", type=int, default=20000,
                       help="K_cap for exact_topk")
    parser.add_argument("--exact_topk_max_candidates_per_word", type=int, default=200,
                       help="Per-position candidate cap for exact_topk")
    parser.add_argument("--profile_out", type=str, default=None, help="Write per-utterance timing JSON")
    parser.add_argument("--skip_legacy_results", action="store_true",
                       help="Skip writing reranking_tests/reranking_test_*.json")
    parser.add_argument("--llm_model", type=str, default=None,
                       help="LLM model name (default: env OPENAI_MODEL or gpt-4o)")
    parser.add_argument("--prompt_mode", type=str, default="full", choices=["full", "phonotactic"],
                       help="LLM prompt mode: full criteria or phonotactic-only ablation")
    parser.add_argument("--cache_file", type=str, default=None, help="LLM cache JSON path")
    args = parser.parse_args()
    
    llm_model = args.llm_model or os.getenv("OPENAI_MODEL", "gpt-4o")
    
    # テスト文を読み込む（uid/source/text推奨。欠落時は決定論的に補完）
    with open(args.test_sentences_file, 'r') as f:
        test_data = json.load(f)

    if not isinstance(test_data, list):
        raise SystemExit("ERROR: test_sentences_file must be a list of objects with uid/source/text")

    norm = []
    seen_uids = set()
    for i, item in enumerate(test_data):
        if not isinstance(item, dict) or ("text" not in item):
            raise SystemExit(f"ERROR: test item {i} missing text")
        text = str(item.get("text"))
        uid = item.get("uid")
        source = item.get("source")
        if uid is None:
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            uid = f"auto_{h}"
            logger.warning(f"test item {i} missing uid; generated uid={uid}")
        if source is None:
            source = "UNKNOWN"
            logger.warning(f"test item {i} missing source; defaulted to source={source}")
        uid = str(uid)
        if uid in seen_uids:
            logger.warning(f"duplicate uid in test set; skipping later item {i} (uid={uid})")
            continue
        seen_uids.add(uid)
        norm.append({"uid": uid, "source": str(source), "text": text})
    test_data = norm

    # 処理する文数を制限
    if args.num_sentences > 0:
        test_sentences = test_data[:args.num_sentences]
    else:
        test_sentences = test_data
    
    # 結果の保存先
    output_dir = os.path.join(SCRIPT_DIR, "experiments", "reranking_tests")
    
    # テストを実行
    logger.info(f"マッピングファイル: {args.mapping_file}")
    logger.info(f"α値: {args.alpha}")
    logger.info(f"テスト文数: {len(test_sentences)}")
    logger.info(f"キャッシュ使用: {not args.no_cache}")
    len_pen_list = None
    if args.len_pen_sweep:
        try:
            len_pen_list = [float(x.strip()) for x in args.len_pen_sweep.split(',') if x.strip()]
        except Exception:
            logger.warning("len_pen_sweep のパースに失敗しました（無視します）")
            len_pen_list = None
    
    test_reranking(
        test_sentences,
        args.mapping_file,
        args.alpha,
        output_dir,
        use_cache=not args.no_cache,
        top_k=args.topk,
        use_rrf=args.rrf,
        nbest_file=args.nbest_file,
        min_len=args.min_len,
        max_len=args.max_len,
        gate_max_len=args.gate_max_len,
        disable_gate=args.disable_gate,
        kenlm_model=args.kenlm_model,
        kenlm_lambda=args.kenlm_lambda,
        kenlm_lang=args.kenlm_lang,
        rrf_k=args.rrf_k,
        mode=args.mode,
        beta=args.beta,
        gamma=args.gamma,
        system_name=args.system_name,
        out_path=args.out,
        len_pen_sweep=len_pen_list,
        decoder=args.decoder,
        exact_topk_K_eval=args.exact_topk_K_eval,
        exact_topk_K_cap=args.exact_topk_K_cap,
        exact_topk_max_candidates_per_word=args.exact_topk_max_candidates_per_word,
        profile_out=args.profile_out,
        skip_legacy_results=args.skip_legacy_results,
        llm_model=llm_model,
        prompt_mode=args.prompt_mode,
        cache_file=args.cache_file,
    )

if __name__ == "__main__":
    main() 
