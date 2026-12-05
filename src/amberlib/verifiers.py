"""Verifiers decide whether a candidate's outputs are acceptable relative to the frozen baseline/reference.

Modes (always computed and reported together; the caller selects which gates acceptance):
  - tolerant    : default for LLMs. Either:
                    * CorpusNLLVerifier (full-vocabulary ground-truth corpus NLL across prefill + cached S=1 decode,
                      prefill-vs-decode parity, state sensitivity, per-domain & per-doc tail bounds, fail-closed), or
                    * DistributionVerifier (legacy conditional top-K support KL & ref-top1 conditional loss delta;
                      NOTE: re-normalizes over top-K support only and is NOT full-vocab KL or ground-truth corpus NLL).
  - incremental : tolerant vs baseline AND bit-exact vs current incumbent.
  - strict      : bit-exact vs original baseline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .corpus_nll import paired_bootstrap_ci


@dataclass
class Verdict:
    passed: bool
    metrics: dict[str, Any] = field(default_factory=dict)


class BitExactVerifier:
    name = "strict"

    def check(self, ref, cand, *, scale=None, ref_quality=None, cand_quality=None) -> Verdict:
        import torch

        finite = all(bool(torch.isfinite(c).all()) for c in cand)
        same_len = len(ref) == len(cand)
        exact = bool(finite and same_len and all(torch.equal(r, c) for r, c in zip(ref, cand, strict=False)))
        max_abs = max(
            (float((r - c).abs().max()) for r, c in zip(ref, cand, strict=False) if r.is_floating_point()), default=0.0
        )
        return Verdict(exact, {"finite": finite, "bit_exact": exact, "max_abs": max_abs})


class ToleranceVerifier:
    name = "tolerant"

    def budget(self, metrics: dict) -> dict:
        return _budget(metrics, {"max_scaled_err": "max_scaled_err", "quality_regress_rel": "max_quality_regress"})

    def __init__(self, max_scaled_err: float = 0.02, max_quality_regress: float = 0.01):
        self.max_scaled_err = max_scaled_err
        self.max_quality_regress = max_quality_regress

    def check(self, ref, cand, *, scale=None, ref_quality=None, cand_quality=None) -> Verdict:
        import torch

        finite = all(bool(torch.isfinite(c).all()) for c in cand)
        scaled = 0.0
        for r, c in zip(ref, cand, strict=False):
            d = (r.float() - c.float()).abs()
            if scale is not None:
                d = d / scale.to(d.device).float()
            scaled = max(scaled, float(d.max()))
        qreg = None
        if ref_quality is not None and cand_quality is not None:
            qreg = (cand_quality - ref_quality) / max(abs(ref_quality), 1e-12)
        ok = finite and scaled <= self.max_scaled_err and (qreg is None or qreg <= self.max_quality_regress)
        return Verdict(
            bool(ok),
            {
                "finite": finite,
                "max_scaled_err": scaled,
                "quality_regress_rel": qreg,
                "limits": {"max_scaled_err": self.max_scaled_err, "max_quality_regress": self.max_quality_regress},
            },
        )


def _budget(metrics: dict, mapping: dict) -> dict:
    out = {}
    for metric, limit_name in mapping.items():
        val = metrics.get(metric)
        lim = (metrics.get("limits") or {}).get(limit_name)
        if val is not None and lim:
            out[metric] = {"value": round(float(val), 6), "limit": lim, "used_pct": round(100.0 * float(val) / lim, 1)}
    return out


class CorpusNLLVerifier:
    """Fail-closed full-vocabulary ground-truth corpus NLL verifier (prefill + cached S=1 decode + parity + state).

    Compares candidate full-vocab NLL reports (produced by Amber's own `corpus_nll.score_runner_on_split`, NEVER
    by agent-editable `model.py`) against an immutable frozen original baseline report on identical text documents.

    Predeclared experimental thresholds (never tuned post-hoc to make candidates pass):
      - aggregate delta-NLL <= max_delta_nll_aggregate (default 0.02 nats/token) for BOTH prefill and cached decode
      - every domain delta-NLL <= max_delta_nll_per_domain (default 0.02 nats/token)
      - worst single document delta-NLL <= max_delta_nll_per_doc (default 0.05 nats/token)
      - prefill vs cached S=1 decode parity <= max_prefill_decode_parity_agg (0.01) / _doc (0.03)
      - state sensitivity: wrong-prefix delta >= min_wrong_prefix_nll_increase (0.50) AND zero-state shift >= 0.10
      - full_vocab_exact == True AND non_finite_logit_count == 0
    """

    name = "tolerant"

    def budget(self, metrics: dict) -> dict:
        return _budget(
            metrics,
            {
                "decode_delta_nll": "max_delta_nll_aggregate",
                "prefill_delta_nll": "max_delta_nll_aggregate",
                "worst_domain_delta_nll": "max_delta_nll_per_domain",
                "max_doc_delta_nll": "max_delta_nll_per_doc",
                "parity_agg_abs_diff": "parity_agg_limit",
                "parity_max_doc_abs_diff": "parity_max_doc_limit",
            },
        )

    def __init__(
        self,
        *,
        max_delta_nll_aggregate: float = 0.02,
        max_delta_nll_per_domain: float = 0.02,
        max_delta_nll_per_doc: float = 0.05,
        max_prefill_decode_parity_agg: float = 0.01,
        max_prefill_decode_parity_doc: float = 0.03,
        min_wrong_prefix_nll_increase: float = 0.50,
        min_zero_state_nll_shift: float = 0.10,
        require_state_sensitivity: bool = True,
    ):
        self.max_delta_nll_aggregate = max_delta_nll_aggregate
        self.max_delta_nll_per_domain = max_delta_nll_per_domain
        self.max_delta_nll_per_doc = max_delta_nll_per_doc
        self.max_prefill_decode_parity_agg = max_prefill_decode_parity_agg
        self.max_prefill_decode_parity_doc = max_prefill_decode_parity_doc
        self.min_wrong_prefix_nll_increase = min_wrong_prefix_nll_increase
        self.min_zero_state_nll_shift = min_zero_state_nll_shift
        self.require_state_sensitivity = require_state_sensitivity

    def _limits(self) -> dict[str, Any]:
        return {
            "max_delta_nll_aggregate": self.max_delta_nll_aggregate,
            "max_delta_nll_per_domain": self.max_delta_nll_per_domain,
            "max_delta_nll_per_doc": self.max_delta_nll_per_doc,
            "max_prefill_decode_parity_agg": self.max_prefill_decode_parity_agg,
            "max_prefill_decode_parity_doc": self.max_prefill_decode_parity_doc,
            "min_wrong_prefix_nll_increase": self.min_wrong_prefix_nll_increase,
            "min_zero_state_nll_shift": self.min_zero_state_nll_shift,
        }

    def _fail(self, reason: str, extra: dict[str, Any] | None = None) -> Verdict:
        m: dict[str, Any] = {"finite": False, "reason": reason, "limits": self._limits()}
        if extra:
            m.update(extra)
        return Verdict(False, m)

    def check_report(self, ref_report: dict[str, Any] | None, cand_report: dict[str, Any] | None) -> Verdict:
        """Strictly compare candidate corpus NLL report against frozen original baseline report (fail-closed)."""
        if not isinstance(ref_report, dict) or not isinstance(cand_report, dict):
            return self._fail("missing_reference_or_candidate_report")
        if ref_report.get("corpus_sha256") != cand_report.get("corpus_sha256"):
            return self._fail(
                "corpus_sha256_mismatch",
                {"ref_sha256": ref_report.get("corpus_sha256"), "cand_sha256": cand_report.get("corpus_sha256")},
            )
        if not cand_report.get("full_vocab_exact") or not ref_report.get("full_vocab_exact"):
            return self._fail("full_vocab_exact_required")
        if ref_report.get("vocab_size") != cand_report.get("vocab_size"):
            return self._fail("vocab_size_mismatch")
        non_fin = int(cand_report.get("non_finite_logit_count", 1))
        if non_fin != 0:
            return self._fail("non_finite_logits", {"non_finite_logit_count": non_fin})

        reasons: list[str] = []
        mode_deltas: dict[str, Any] = {}
        worst_dom_delta = float("-inf")
        worst_doc_delta = float("-inf")

        for mode in ("prefill", "cached_decode"):
            rm = ref_report.get(mode)
            cm = cand_report.get(mode)
            if not isinstance(rm, dict) or not isinstance(cm, dict):
                return self._fail(f"missing_mode_{mode}")
            if (
                int(rm.get("total_scored_tokens", -1)) != int(cm.get("total_scored_tokens", -2))
                or int(cm.get("total_scored_tokens", 0)) <= 0
            ):
                return self._fail(f"token_count_mismatch_{mode}")
            r_docs = rm.get("per_doc_nll") or {}
            c_docs = cm.get("per_doc_nll") or {}
            if set(r_docs.keys()) != set(c_docs.keys()) or not r_docs:
                return self._fail(f"doc_id_mismatch_{mode}")

            # Verify per-doc token counts & compute paired per-doc and per-domain deltas
            dom_num: dict[str, float] = {}
            dom_den: dict[str, int] = {}
            doc_deltas: dict[str, float] = {}
            weighted_pairs: list[tuple[float, int]] = []
            tot_num = 0.0
            tot_den = 0
            for doc_id, rd in r_docs.items():
                cd = c_docs[doc_id]
                if int(rd["tokens"]) != int(cd["tokens"]) or rd["domain"] != cd["domain"]:
                    return self._fail(f"doc_shape_mismatch_{mode}_{doc_id}")
                d_val = float(cd["nll"]) - float(rd["nll"])
                if not math.isfinite(d_val):
                    return self._fail(f"non_finite_doc_nll_{mode}_{doc_id}")
                toks = int(rd["tokens"])
                dom = str(rd["domain"])
                doc_deltas[doc_id] = round(d_val, 6)
                weighted_pairs.append((d_val, toks))
                tot_num += d_val * toks
                tot_den += toks
                dom_num[dom] = dom_num.get(dom, 0.0) + d_val * toks
                dom_den[dom] = dom_den.get(dom, 0) + toks

            agg_delta = tot_num / max(1, tot_den)
            per_dom_delta = {dom: round(dom_num[dom] / max(1, dom_den[dom]), 6) for dom in sorted(dom_num)}
            max_dom = max(per_dom_delta.values())
            max_doc = max(doc_deltas.values())
            worst_dom_delta = max(worst_dom_delta, max_dom)
            worst_doc_delta = max(worst_doc_delta, max_doc)
            if agg_delta > self.max_delta_nll_aggregate:
                reasons.append(f"{mode}_agg_delta_nll({agg_delta:.4f}>{self.max_delta_nll_aggregate})")
            if max_dom > self.max_delta_nll_per_domain:
                reasons.append(f"{mode}_domain_delta_nll({max_dom:.4f}>{self.max_delta_nll_per_domain})")
            if max_doc > self.max_delta_nll_per_doc:
                reasons.append(f"{mode}_doc_delta_nll({max_doc:.4f}>{self.max_delta_nll_per_doc})")
            mode_deltas[mode] = {
                "aggregate_delta_nll": round(agg_delta, 6),
                "per_domain_delta_nll": per_dom_delta,
                "max_per_doc_delta_nll": round(max_doc, 6),
                "bootstrap_ci": paired_bootstrap_ci(weighted_pairs),
                "tokens": tot_den,
            }

        # Prefill vs cached S=1 decode parity check (relative to frozen baseline parity floor!)
        ref_parity = ref_report.get("prefill_decode_parity") or {}
        ref_p_agg = float(ref_parity.get("aggregate_abs_diff", 0.0))
        ref_p_doc = float(ref_parity.get("max_per_doc_abs_diff", 0.0))
        parity = cand_report.get("prefill_decode_parity") or {}
        p_agg = float(parity.get("aggregate_abs_diff", float("inf")))
        p_doc = float(parity.get("max_per_doc_abs_diff", float("inf")))
        p_agg_lim = ref_p_agg + self.max_prefill_decode_parity_agg
        p_doc_lim = ref_p_doc + self.max_prefill_decode_parity_doc
        if int(parity.get("tokens_compared", 0)) <= 0:
            reasons.append("missing_prefill_decode_parity")
        else:
            if p_agg > p_agg_lim:
                reasons.append(
                    f"parity_agg({p_agg:.4f}>{p_agg_lim:.4f} [base {ref_p_agg:.4f}+{self.max_prefill_decode_parity_agg}])"
                )
            if p_doc > p_doc_lim:
                reasons.append(
                    f"parity_doc({p_doc:.4f}>{p_doc_lim:.4f} [base {ref_p_doc:.4f}+{self.max_prefill_decode_parity_doc}])"
                )

        # Cached-state sensitivity check
        ss = cand_report.get("state_sensitivity") or {}
        if self.require_state_sensitivity:
            if not ss.get("checked"):
                reasons.append("missing_state_sensitivity")
            else:
                if float(ss.get("wrong_prefix_delta", -1.0)) < self.min_wrong_prefix_nll_increase:
                    reasons.append(
                        f"wrong_prefix_delta({ss.get('wrong_prefix_delta')}<{self.min_wrong_prefix_nll_increase})"
                    )
                if float(ss.get("zero_state_delta", -1.0)) < self.min_zero_state_nll_shift:
                    reasons.append(f"zero_state_delta({ss.get('zero_state_delta')}<{self.min_zero_state_nll_shift})")

        ok = len(reasons) == 0
        limits = {
            **self._limits(),
            "parity_agg_baseline": round(ref_p_agg, 6),
            "parity_agg_limit": round(p_agg_lim, 6),
            "parity_max_doc_baseline": round(ref_p_doc, 6),
            "parity_max_doc_limit": round(p_doc_lim, 6),
        }
        return Verdict(
            ok,
            {
                "finite": True,
                "full_vocab_exact": True,
                "non_finite_logit_count": 0,
                "prefill_delta_nll": mode_deltas["prefill"]["aggregate_delta_nll"],
                "decode_delta_nll": mode_deltas["cached_decode"]["aggregate_delta_nll"],
                "worst_domain_delta_nll": round(worst_dom_delta, 6),
                "max_doc_delta_nll": round(worst_doc_delta, 6),
                "parity_agg_abs_diff": round(p_agg, 6),
                "parity_agg_baseline": round(ref_p_agg, 6),
                "parity_agg_limit": round(p_agg_lim, 6),
                "parity_max_doc_abs_diff": round(p_doc, 6),
                "parity_max_doc_baseline": round(ref_p_doc, 6),
                "parity_max_doc_limit": round(p_doc_lim, 6),
                "prefill": mode_deltas["prefill"],
                "cached_decode": mode_deltas["cached_decode"],
                "state_sensitivity": ss,
                "failure_reasons": reasons,
                "limits": limits,
            },
        )

    def check(self, ref, cand, *, scale=None, ref_quality=None, cand_quality=None) -> Verdict:
        """Fallback hook when called through Engine's generic tensor check signature."""
        return self.check_report(ref_quality, cand_quality)


class DistributionVerifier:
    """Legacy conditional top-K support verifier over teacher-forced argmax trajectories.

    IMPORTANT (honest scope):
      - `cond_topk_kl_nats` (aliased as `mean_kl_nats`) re-normalizes over the K=5 captured reference top-K IDs;
        it is CONDITIONAL top-K KL, NOT full-vocabulary KL, and is blind to probability mass leaking outside top-K.
      - `ref_top1_cond_delta_nll` (aliased as `mean_delta_nll`) measures conditional loss on the reference's top-1
        prediction, NOT ground-truth corpus NLL.
      - Use `CorpusNLLVerifier` (`verifier: "corpus_nll"`) for genuine full-vocab ground-truth corpus NLL gating.
    """

    name = "tolerant"

    def budget(self, metrics: dict) -> dict:
        return _budget(
            metrics,
            {
                "mean_kl_nats": "max_kl_nats",
                "mean_delta_nll": "max_delta_nll",
                "mean_regret": "max_mean_regret",
            },
        )

    def __init__(
        self,
        max_kl_nats: float = 0.05,
        max_delta_nll: float = 0.05,
        max_mean_regret: float = 0.05,
    ):
        self.max_kl_nats = max_kl_nats
        self.max_delta_nll = max_delta_nll
        self.max_mean_regret = max_mean_regret

    def check(self, ref, cand, *, scale=None, ref_quality=None, cand_quality=None) -> Verdict:
        import torch

        r_arg, r_val, r_ids = ref
        c_arg, c_val = cand[0], cand[1]
        finite = bool(torch.isfinite(c_val).all())
        if not finite:
            return Verdict(
                False,
                {
                    "finite": False,
                    "cond_topk_kl_nats": float("inf"),
                    "mean_kl_nats": float("inf"),
                    "ref_top1_cond_delta_nll": float("inf"),
                    "mean_delta_nll": float("inf"),
                    "mean_regret": float("inf"),
                    "max_regret": float("inf"),
                    "top1_agree": 0.0,
                    "decisions": int(c_arg.numel()),
                    "limits": {
                        "max_kl_nats": self.max_kl_nats,
                        "max_delta_nll": self.max_delta_nll,
                        "max_mean_regret": self.max_mean_regret,
                    },
                },
            )

        rf = r_val.float()
        cf = c_val.float()
        # Conditional top-K support re-normalization (NOTE: NOT full-vocab KL!)
        r_lse = torch.logsumexp(rf, dim=-1, keepdim=True)
        c_lse = torch.logsumexp(cf, dim=-1, keepdim=True)
        r_logp = rf - r_lse
        c_logp = cf - c_lse
        r_p = r_logp.exp()
        kl_per_pos = (r_p * (r_logp - c_logp)).sum(dim=-1).clamp_min(0.0)
        mean_kl = float(kl_per_pos.mean())
        max_pos_kl = float(kl_per_pos.max())

        delta_nll_per_pos = r_logp[..., 0] - c_logp[..., 0]
        mean_delta_nll = float(delta_nll_per_pos.mean())

        mism = c_arg != r_arg
        if bool(mism.any()):
            match = r_ids == c_arg.unsqueeze(-1)
            chosen = torch.where(match.any(-1), (rf * match).sum(-1), rf[..., -1])
            regret_t = torch.where(mism, (rf[..., 0] - chosen).clamp_min(0.0), rf.new_zeros(mism.shape))
            mean_regret = float(regret_t.mean())
            max_regret = float(regret_t.max())
        else:
            mean_regret = 0.0
            max_regret = 0.0

        decisions = int(c_arg.numel())
        mismatches = int(mism.sum())
        top1_agree = 1.0 - (mismatches / max(1, decisions))
        max_top5_diff = float((cf - rf).abs().max())

        ok = (
            finite
            and mean_kl <= self.max_kl_nats
            and mean_delta_nll <= self.max_delta_nll
            and mean_regret <= self.max_mean_regret
        )
        return Verdict(
            bool(ok),
            {
                "finite": finite,
                "cond_topk_kl_nats": round(mean_kl, 6),
                "mean_kl_nats": round(mean_kl, 6),
                "max_pos_kl_nats": round(max_pos_kl, 6),
                "ref_top1_cond_delta_nll": round(mean_delta_nll, 6),
                "mean_delta_nll": round(mean_delta_nll, 6),
                "mean_regret": round(mean_regret, 6),
                "max_regret": round(max_regret, 6),
                "max_top5_logit_diff": round(max_top5_diff, 6),
                "top1_agree": round(top1_agree, 6),
                "token_mismatches": mismatches,
                "decisions": decisions,
                "limits": {
                    "max_kl_nats": self.max_kl_nats,
                    "max_delta_nll": self.max_delta_nll,
                    "max_mean_regret": self.max_mean_regret,
                },
            },
        )


class LogitRegretVerifier:
    """Strict-tail tolerant verifier for autoregressive decode under teacher forcing (legacy/tight mode)."""

    name = "tolerant"

    def budget(self, metrics: dict) -> dict:
        return _budget(metrics, {"max_regret": "max_regret", "max_top5_logit_diff": "max_top5_logit_diff"})

    def __init__(self, max_regret: float = 0.25, max_top5_logit_diff: float = 1.0):
        self.max_regret = max_regret
        self.max_top5_logit_diff = max_top5_logit_diff

    def check(self, ref, cand, *, scale=None, ref_quality=None, cand_quality=None) -> Verdict:
        import torch

        r_arg, r_log, r_ids = ref
        c_arg, c_log = cand[0], cand[1]
        finite = bool(torch.isfinite(c_log).all())
        diff = float((c_log.float() - r_log.float()).abs().max())
        mism = c_arg != r_arg
        regret = 0.0
        if bool(mism.any()):
            match = r_ids == c_arg.unsqueeze(-1)
            chosen = torch.where(match.any(-1), (r_log * match).sum(-1), r_log[..., -1])
            regret = float((r_log[..., 0] - chosen)[mism].max().clamp_min(0))
        ok = finite and regret <= self.max_regret and diff <= self.max_top5_logit_diff
        return Verdict(
            bool(ok),
            {
                "finite": finite,
                "max_regret": regret,
                "max_top5_logit_diff": diff,
                "token_mismatches": int(mism.sum()),
                "decisions": int(c_arg.numel()),
                "limits": {"max_regret": self.max_regret, "max_top5_logit_diff": self.max_top5_logit_diff},
            },
        )
