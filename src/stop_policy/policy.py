"""The decision policy and the control policies, run through the starter Replay.

Our policy, for every region of the held-out specimen:
    1. request bse_low  -> fraction A from the BSE ensemble
    2. request se_low   -> fraction B from the SE ensemble
    3. answer = (A + B) / 2 ; disagreement = |A - B| in pp
    4. ACCEPT if disagreement <= T, else ABSTAIN
High-dwell views are never requested. Labels are read only after all
decisions, for scoring.

Controls: training_mean, always_low, always_high, random_upgrade_s{seed}.
The row format matches what reliable_sem.benchmark.summarize expects.
"""

import numpy as np

from . import config as C


# ---------------- pure decision rule (no torch, easy to test) ----------------
def combine(frac_bse, frac_se):
    """(answer fraction, disagreement in pp) from two fractions in 0..1."""
    return (frac_bse + frac_se) / 2, abs(frac_bse - frac_se) * 100


def decide(disagreement_pp, threshold):
    """True = accept. threshold None means accept everything."""
    return threshold is None or disagreement_pp <= threshold


def policy_name(threshold):
    return "ours_accept_all" if threshold is None else f"ours_T{threshold}"


def make_row(policy, region, pred, truth, accepted, cost, requested):
    return dict(policy=policy, specimen=region["specimen"], roi=region["roi"], prediction_fraction=pred,
                reference_fraction=truth, error_pp=abs(pred - truth) * 100, iou=None,
                accepted=bool(accepted), cost_proxy=float(cost), requested=";".join(requested))


def random_upgrade_sets(n_regions, n_seeds=C.N_SEEDS, fraction=C.UPGRADE_FRACTION):
    """Indices that get bse_high, one set per seed (same generator as the reported run)."""
    k = int(n_regions * fraction)          # = n_regions // 2 for the default 0.5
    return [set(np.random.default_rng(s).choice(n_regions, k, replace=False)) for s in range(n_seeds)]


# ---------------- full run over the three folds ----------------
def run_policies(dataset, ensembles, device, t_list=C.T_LIST, t_headline=C.T_HEADLINE, n_seeds=C.N_SEEDS):
    """Return (rows for summarize, decision trace for the headline threshold).

    ensembles: {(modality, held_out): [models]} from train.fold_ensembles.
    """
    from reliable_sem.core import Replay

    from .predict import fraction

    rows, trace = [], []
    for held_out, train, test in dataset.folds():
        bse = ensembles[("BSE", held_out)]
        se = ensembles[("SE", held_out)]
        tmean = float(np.mean([dataset.label(r["roi"]).mean() for r in train]))
        f_low, f_high, c_low, c_high = [], [], [], []

        for r in test:
            # ----- our policy: sequential requests through Replay, no labels -----
            rp = Replay(r, dataset.image)
            o1 = rp.request(C.FIRST_VIEW)
            fb = fraction(bse, o1.image, device)
            cost_after_low = rp.cost
            o2 = rp.request(C.SECOND_VIEW)
            fs = fraction(se, o2.image, device)
            answer, dis = combine(fb, fs)

            truth = float(dataset.label(r["roi"]).mean())   # evaluator only, after decisions
            for t in t_list:
                rows.append(make_row(policy_name(t), r, answer, truth, decide(dis, t), rp.cost, rp.requested))
            trace.append(dict(test_metal=held_out, roi=r["roi"], bse_low_pct=fb * 100, se_low_pct=fs * 100,
                              disagree_pp=dis, answer_pct=answer * 100,
                              decision="ACCEPT" if decide(dis, t_headline) else "ABSTAIN",
                              cost=rp.cost, true_pct=truth * 100, error_pp=abs(answer - truth) * 100))

            # ----- controls -----
            rows.append(make_row("training_mean", r, tmean, truth, True, cost_after_low, ["bse_low"]))
            rows.append(make_row("always_low", r, fb, truth, True, cost_after_low, ["bse_low"]))
            rh = Replay(r, dataset.image)
            rh.request("bse_low")
            oh = rh.request("bse_high")
            fh = fraction(bse, oh.image, device)
            rows.append(make_row("always_high", r, fh, truth, True, rh.cost, rh.requested))
            f_low.append(fb); f_high.append(fh); c_low.append(cost_after_low); c_high.append(rh.cost)

        # ----- random upgrade: half of the regions get bse_high, n_seeds seeds -----
        for seed, up in enumerate(random_upgrade_sets(len(test), n_seeds)):
            for i, r in enumerate(test):
                truth = float(dataset.label(r["roi"]).mean())
                rows.append(make_row(f"random_upgrade_s{seed}", r, f_high[i] if i in up else f_low[i], truth, True,
                                     c_high[i] if i in up else c_low[i],
                                     ["bse_low", "bse_high"] if i in up else ["bse_low"]))
    return rows, trace
